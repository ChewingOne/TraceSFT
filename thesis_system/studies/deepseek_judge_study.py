"""Compare a DeepSeek API judge with the archived local judge on the original E1 answers."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from thesis_system import deepseek_judge, evaluation
from thesis_system.contracts import digest, parse_dataset
from thesis_system.deepseek_judge import DeepSeekAPIError, DeepSeekJudge, ENDPOINT, PROTOCOL_VERSION
from thesis_system.evaluation import JUDGE_PROMPT_VERSION, judge_messages, merge_judge, parse_judge
from thesis_system.store import atomic_write
from thesis_system.studies.evaluation_study import _json_bytes, _latency_stats, _metrics
from thesis_system.tatqa import SCORER_VERSION, score_predictions


E1 = Path(".thesis/formal/evaluation")
DEFAULT_OUTPUT = Path(".thesis/deepseek-judge-e1")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_bytes())


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def indexed(rows):
    mapping = {row["sample_id"]: row for row in rows}
    if len(mapping) != len(rows):
        raise ValueError("归档存在重复样本 ID。")
    return mapping


def prepare(e1, output, model):
    source_file = e1 / "protocol.json"
    source = read_json(source_file)
    rule_file, hybrid_file = e1 / "rules-run.json", e1 / "hybrid-run.json"
    runtime = e1 / "runtime/eval.jsonl"
    if source["study"] != "E1" or file_hash(runtime) != source["runtime_file_sha256"]:
        raise ValueError("E1 运行输入与冻结协议不符。")
    samples = indexed(parse_dataset(runtime.read_bytes(), "eval_input"))
    rules, local = read_json(rule_file), read_json(hybrid_file)
    for report in (rules, local):
        run = report["run"]
        if run["dataset_id"] != source["dataset_id"] or run["config"]["prediction_run_id"] != source["source_run_id"]:
            raise ValueError("评测归档的原答来源或数据版本不符。")
    if local["run"]["config"]["judge_prompt_version"] != JUDGE_PROMPT_VERSION:
        raise ValueError("当前裁判提示版本与 E1 不符。")
    base, hybrid = indexed(rules["items"]), indexed(local["items"])
    if not samples or samples.keys() != base.keys() or samples.keys() != hybrid.keys():
        raise ValueError("E1 运行输入和两份原始判定的样本集合不一致。")
    cases, bindings = [], []
    for key, sample in sorted(samples.items()):
        left, right = base[key], hybrid[key]
        rule_result, local_result = left["result"], right["result"]
        response = rule_result["response"]
        input_hash = digest(sample)
        if (left["status"] != "completed" or right["status"] not in {"completed", "failed"}
                or left["input_hash"] != input_hash or right["input_hash"] != input_hash
                or not isinstance(response, str) or not response.strip() or local_result["response"] != response):
            raise ValueError(f"E1 逐题身份、终态或原答不匹配：{key}")
        rule = rule_result["verdict"]
        gate = rule["status"] == "unresolved" and rule_result["provider_metrics"]["finish_reason"] != "length"
        if gate != ("judge_raw" in local_result):
            raise ValueError(f"原裁判调用与冻结的规则门控不符：{key}")
        messages = judge_messages(sample, response) if gate else None
        binding = {
            "sample_id": key, "input_hash": input_hash, "response_hash": sha256(response.encode()).hexdigest(),
            "judge_required": gate, "messages_hash": digest(messages) if gate else None,
        }
        bindings.append(binding)
        cases.append({
            "binding": binding, "sample": sample, "response": response, "rule": rule,
            "local": "technical_error" if right["status"] == "failed" else local_result["verdict"]["status"],
            "messages": messages,
        })
    protocol = {
        "study": "E7", "source_study": "E1", "design": "retrospective paired judge substitution",
        "source_run_id": source["source_run_id"], "rules_run_id": rules["run"]["run_id"],
        "local_judge_run_id": local["run"]["run_id"], "local_config": local["run"]["config"],
        "source_hashes": {p.name: file_hash(p) for p in (source_file, runtime, rule_file, hybrid_file)},
        "expected_gold_sha256": source["gold_file_sha256"], "scorer_version": SCORER_VERSION,
        "remote": {"model": model, "endpoint": ENDPOINT, "protocol": PROTOCOL_VERSION, "temperature": 0,
                   "thinking": "disabled", "max_tokens": local["run"]["config"]["judge_max_tokens"],
                   "prompt_version": JUDGE_PROMPT_VERSION},
        "implementation": {p.name: file_hash(p) for p in
                           (Path(__file__), Path(evaluation.__file__), Path(deepseek_judge.__file__))},
        "cases": bindings, "metrics": "E1 numeric scoring; coverage on all answers; paired transitions by gold",
        "failure_policy": "Parsed business outcomes and malformed or truncated replies are final. "
                          "Transport/API failures interrupt collection, are retained for audit, and may be retried.",
    }
    if source["scorer_version"] != SCORER_VERSION:
        raise ValueError("数值评分器协议与 E1 不符。")
    path = output / "protocol.json"
    if path.exists():
        stored = read_json(path)
        if {k: v for k, v in stored.items() if k != "frozen_at_utc"} != protocol:
            raise ValueError("实验目录已冻结了不同协议，请选用新目录。")
        protocol = stored
    else:
        protocol["frozen_at_utc"] = utc_now()
        atomic_write(path, _json_bytes(protocol))
    return protocol, cases, rules


def observed(case, reply):
    raw = reply["response"]
    row = {"raw": raw, "api": {k: v for k, v in reply.items() if k != "response"}}
    try:
        if reply["finish_reason"] != "stop":
            raise ValueError("API 裁判返回非正常结束原因。")
        verdict = merge_judge(case["rule"], parse_judge(case["sample"], raw))
    except ValueError as exc:
        return {**row, "state": "technical_error", "error": str(exc)}
    return {**row, "state": verdict["status"], "verdict": verdict}


def checkpoint_path(output, case):
    return output / "checkpoints" / (case["binding"]["sample_id"] + ".json")


def load_checkpoint(output, case, protocol_hash):
    path = checkpoint_path(output, case)
    if not path.exists():
        return None
    row = read_json(path)
    identity = {**case["binding"], "protocol_hash": protocol_hash}
    if row["binding"] != identity or digest(row["observation"]) != row["observation_hash"]:
        raise ValueError(f"已有逐题记录与冻结协议或内容散列不匹配：{path.name}")
    return row["observation"]


def collect(output, protocol, cases, workers, make_client):
    protocol_hash = digest(protocol)
    pending = [c for c in cases if load_checkpoint(output, c, protocol_hash) is None]
    client = None
    if any(c["binding"]["judge_required"] for c in pending):
        client = make_client(protocol["remote"]["model"])

    def process(case):
        if case["binding"]["judge_required"]:
            started = utc_now()
            try:
                reply = client.generate_messages(case["messages"], max_tokens=protocol["remote"]["max_tokens"])
            except DeepSeekAPIError as exc:
                # Keep HTTP/transport failures recoverable and never archive headers or arbitrary response bodies.
                attempt = {"sample_id": case["binding"]["sample_id"], "protocol_hash": protocol_hash,
                           "started_utc": started, "finished_utc": utc_now(), "status_code": exc.status_code,
                           "type": type(exc).__name__}
                atomic_write(output / "failed-attempts" / f"{uuid4().hex}.json", _json_bytes(attempt))
                raise
            observation = observed(case, reply)
        else:
            observation = {"state": case["rule"]["status"], "verdict": case["rule"]}
        row = {"binding": {**case["binding"], "protocol_hash": protocol_hash}, "observation": observation,
               "observation_hash": digest(observation)}
        atomic_write(checkpoint_path(output, case), _json_bytes(row))

    remote = []
    for case in pending:
        if case["binding"]["judge_required"]:
            remote.append(case)
        else:
            process(case)
    if remote:
        process(remote[0])  # Validate account, model and transport before issuing a concurrent batch.
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = [pool.submit(process, case) for case in remote[1:]]
            try:
                for task in as_completed(tasks):
                    task.result()
            except BaseException:
                for task in tasks:
                    task.cancel()
                raise


def summarize(e1, output, protocol, cases, rules):
    protocol_hash = digest(protocol)
    rows = []
    for case in cases:
        obs = load_checkpoint(output, case, protocol_hash)
        if obs is None:
            raise ValueError("尚有未归档的裁判结果，无法独立计分。")
        rows.append({**case["binding"], "question": case["sample"]["question"], "response": case["response"],
                     "local": case["local"], "deepseek": obs["state"], "remote_observation": obs})
    # Only import gold after confirming every frozen answer has its new business/technical outcome.
    gold = e1 / "private_oracle/numeric_gold.jsonl"
    if file_hash(gold) != protocol["expected_gold_sha256"]:
        raise ValueError("独立金标与 E1 冻结指纹不符。")
    numeric = score_predictions(rules, [json.loads(line) for line in gold.read_bytes().splitlines()])
    labels = indexed(numeric["items"])
    for row in rows:
        label = labels[row["sample_id"]]
        row.update(numeric_status=label["status"], answer_type=label["answer_type"])
    calls = [row["remote_observation"]["api"] for row in rows if row["judge_required"]]
    transitions = Counter((r["local"], r["deepseek"]) for r in rows)
    preserved = [r for r in rows if r["numeric_status"] == "fail" and r["local"] == "pass"]
    new_false = [r for r in rows if r["numeric_status"] == "fail" and r["local"] != "pass" and r["deepseek"] == "pass"]
    summary = {
        "study": "E7", "source": "E1", "protocol_hash": protocol_hash, "sample_count": len(rows),
        "frozen_at_utc": protocol["frozen_at_utc"], "remote": protocol["remote"], "numeric": numeric["metrics"],
        "metrics": {name: _metrics(rows, name) for name in ("local", "deepseek")},
        "by_answer_type": {kind: {name: _metrics([r for r in rows if r["answer_type"] == kind], name)
                                  for name in ("local", "deepseek")} for kind in ("arithmetic", "count")},
        "transitions": {f"{a}->{b}": n for (a, b), n in sorted(transitions.items())},
        "previous_false_passes": {"total": len(preserved), "now": dict(Counter(r["deepseek"] for r in preserved))},
        "new_false_passes": len(new_false),
        "cost": {"new_answer_calls": 0, "returned_judge_responses": len(calls),
                 "failed_api_attempts": len(list((output / "failed-attempts").glob("*.json"))),
                 "prompt_tokens": sum(r["prompt_tokens"] for r in calls),
                 "completion_tokens": sum(r["generation_tokens"] for r in calls),
                 "latency": _latency_stats(r["latency_ms"] for r in calls),
                 "reported_models": dict(Counter(r["reported_model"] for r in calls))},
    }
    atomic_write(output / "paired.json", _json_bytes(rows))
    atomic_write(output / "summary.json", _json_bytes(summary))
    return summary


def run_study(e1, output, model, *, phase="all", workers=4, make_client=DeepSeekJudge):
    if phase not in {"prepare", "judge", "score", "all"} or workers < 1:
        raise ValueError("无效阶段或并发数。")
    output.mkdir(exist_ok=True, parents=True)
    with (output / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol, cases, rules = prepare(e1, output, model)
        if phase in {"judge", "all"}:
            collect(output, protocol, cases, workers, make_client)
        if phase in {"score", "all"}:
            return summarize(e1, output, protocol, cases, rules)
        return {"study": "E7", "phase": phase, "total": len(cases),
                "judge_required": sum(c["binding"]["judge_required"] for c in cases),
                "completed": sum(checkpoint_path(output, c).is_file() for c in cases)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1", type=Path, default=E1)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", required=True, help="Exact DeepSeek API model identifier.")
    parser.add_argument("--phase", choices=["prepare", "judge", "score", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run_study(args.e1, args.out, args.model, phase=args.phase, workers=args.workers),
                     ensure_ascii=False, indent=2))
