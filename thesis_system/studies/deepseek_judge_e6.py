"""Repeat the E7 judge substitution on E6's separate 40 frozen responses."""

import argparse
from collections import Counter
import fcntl
from hashlib import sha256
import json
from pathlib import Path

from thesis_system import deepseek_judge, evaluation
from thesis_system.contracts import digest, parse_dataset
from thesis_system.deepseek_judge import DEFAULT_MODEL, DeepSeekJudge, ENDPOINT, PROTOCOL_VERSION
from thesis_system.evaluation import JUDGE_PROMPT_VERSION, judge_messages
from thesis_system.store import atomic_write
from thesis_system.studies import deepseek_judge_study as e7
from thesis_system.studies.evaluation_study import _json_bytes, _metrics, _latency_stats
from thesis_system.tatqa import SCORER_VERSION, score_predictions


SOURCE = Path(".thesis/holdout-40-run")
DATA = Path(".thesis/holdout-40")
OUTPUT = Path(".thesis/deepseek-judge-e6")


def prepare(source, data, output, model):
    source_file = source / "protocol.json"
    source_protocol = e7.read_json(source_file)
    runtime = data / "runtime/eval.jsonl"
    rules_file, hybrid_file = source / "rules-run.json", source / "hybrid-run.json"
    rules, local = e7.read_json(rules_file), e7.read_json(hybrid_file)
    origin = source_protocol["source_run_id"]
    if (source_protocol["study"] != "E6" or source_protocol["scorer_version"] != SCORER_VERSION
            or e7.file_hash(runtime) != source_protocol["runtime_sha256"]
            or rules["run"]["run_id"] != origin or local["run"]["config"]["prediction_run_id"] != origin
            or local["run"]["config"]["judge_prompt_version"] != JUDGE_PROMPT_VERSION
            or any(r["run"]["dataset_id"] != source_protocol["dataset_id"] for r in (rules, local))):
        raise ValueError("E6 运行输入、原答来源或冻结配置不符。")
    samples = e7.indexed(parse_dataset(runtime.read_bytes(), "eval_input"))
    left, right = e7.indexed(rules["items"]), e7.indexed(local["items"])
    if len(samples) != source_protocol["sample_count"] or samples.keys() != left.keys() or samples.keys() != right.keys():
        raise ValueError("E6 样本集合与两个归档评测不一致。")
    cases = []
    for key, sample in sorted(samples.items()):
        base, hybrid = left[key], right[key]
        result, old = base["result"], hybrid["result"]
        response, rule = result["response"], result["verdict"]
        input_hash = digest(sample)
        if (base["status"] != "completed" or hybrid["status"] not in {"completed", "failed"}
                or base["input_hash"] != input_hash or hybrid["input_hash"] != input_hash
                or not isinstance(response, str) or not response.strip() or old["response"] != response):
            raise ValueError(f"E6 归档身份或原答不匹配：{key}")
        gate = rule["status"] == "unresolved" and result["provider_metrics"]["finish_reason"] != "length"
        if gate != ("judge_raw" in old):
            raise ValueError(f"E6 原裁判调用与门控不符：{key}")
        messages = judge_messages(sample, response) if gate else None
        binding = {"sample_id": key, "input_hash": input_hash, "response_hash": sha256(response.encode()).hexdigest(),
                   "judge_required": gate, "messages_hash": digest(messages) if gate else None}
        cases.append({"binding": binding, "sample": sample, "response": response, "rule": rule, "messages": messages,
                      "local": "technical_error" if hybrid["status"] == "failed" else old["verdict"]["status"]})
    protocol = {
        "study": "E7", "source_study": "E6", "design": "retrospective paired replication without monetary overlay",
        "source_run_id": origin, "local_judge_run_id": local["run"]["run_id"], "local_config": local["run"]["config"],
        "source_hashes": {p.name: e7.file_hash(p) for p in (source_file, runtime, rules_file, hybrid_file)},
        "expected_gold_sha256": source_protocol["gold_sha256"], "scorer_version": SCORER_VERSION,
        "remote": {"model": model, "endpoint": ENDPOINT, "protocol": PROTOCOL_VERSION, "temperature": 0,
                   "thinking": "disabled", "max_tokens": local["run"]["config"]["judge_max_tokens"],
                   "prompt_version": JUDGE_PROMPT_VERSION},
        "implementation": {p.name: e7.file_hash(p) for p in
                           map(Path, (__file__, e7.__file__, deepseek_judge.__file__, evaluation.__file__))},
        "cases": [c["binding"] for c in cases], "metrics": "E1 numeric scoring and E7 judge protocol; E6 only",
        "failure_policy": "API failures halt collection for later retry; malformed/truncated replies count as technical.",
    }
    path = output / "protocol.json"
    if path.exists():
        previous = e7.read_json(path)
        if {k: v for k, v in previous.items() if k != "frozen_at_utc"} != protocol:
            raise ValueError("已有 E6 对照目录的冻结条件不同。")
        protocol = previous
    else:
        protocol["frozen_at_utc"] = e7.utc_now()
        atomic_write(path, _json_bytes(protocol))
    return protocol, cases, rules


def score(data, output, protocol, cases, rules):
    protocol_hash = digest(protocol)
    paired = []
    for c in cases:
        obs = e7.load_checkpoint(output, c, protocol_hash)
        if obs is None:
            raise ValueError("E6 仍有待执行的远程评测，无法计分。")
        paired.append({**c["binding"], "question": c["sample"]["question"], "response": c["response"],
                       "local": c["local"], "deepseek": obs["state"], "remote_observation": obs})
    gold = data / "private_oracle/numeric_gold.jsonl"
    if e7.file_hash(gold) != protocol["expected_gold_sha256"]:
        raise ValueError("E6 独立评分文件与冻结指纹不符。")
    numeric = score_predictions(rules, [json.loads(line) for line in gold.read_bytes().splitlines()])
    labels = e7.indexed(numeric["items"])
    for row in paired:
        label = labels[row["sample_id"]]
        row.update(numeric_status=label["status"], answer_type=label["answer_type"])
    calls = [r["remote_observation"]["api"] for r in paired if r["judge_required"]]
    changed = Counter((r["local"], r["deepseek"]) for r in paired)
    prior = [r for r in paired if r["numeric_status"] == "fail" and r["local"] == "pass"]
    summary = {
        "study": "E7", "source": "E6", "monetary_overlay_applied": False, "sample_count": len(paired),
        "protocol_hash": protocol_hash, "remote": protocol["remote"], "numeric": numeric["metrics"],
        "frozen_at_utc": protocol["frozen_at_utc"],
        "metrics": {m: _metrics(paired, m) for m in ("local", "deepseek")},
        "by_answer_type": {kind: {m: _metrics([r for r in paired if r["answer_type"] == kind], m)
                                  for m in ("local", "deepseek")} for kind in ("arithmetic", "count")},
        "transitions": {f"{a}->{b}": n for (a, b), n in sorted(changed.items())},
        "previous_false_passes": {"total": len(prior), "now": dict(Counter(r["deepseek"] for r in prior))},
        "new_false_passes": sum(r["numeric_status"] == "fail" and r["local"] != "pass" and r["deepseek"] == "pass"
                                for r in paired),
        "cost": {"new_answer_calls": 0, "returned_judge_responses": len(calls),
                 "failed_api_attempts": len(list((output / "failed-attempts").glob("*.json"))),
                 "prompt_tokens": sum(r["prompt_tokens"] for r in calls),
                 "completion_tokens": sum(r["generation_tokens"] for r in calls),
                 "latency": _latency_stats(r["latency_ms"] for r in calls),
                 "reported_models": dict(Counter(r["reported_model"] for r in calls))},
    }
    atomic_write(output / "paired.json", _json_bytes(paired))
    atomic_write(output / "summary.json", _json_bytes(summary))
    return summary


def run_study(source, data, output, model, *, phase="all", workers=4, make_client=DeepSeekJudge):
    if phase not in {"prepare", "judge", "score", "all"} or workers < 1:
        raise ValueError("无效阶段或并发数。")
    output.mkdir(exist_ok=True, parents=True)
    with (output / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol, cases, rules = prepare(source, data, output, model)
        if phase in {"judge", "all"}:
            e7.collect(output, protocol, cases, workers, make_client)
        if phase in {"score", "all"}:
            return score(data, output, protocol, cases, rules)
        return {"study": "E7", "source": "E6", "total": len(cases),
                "judge_required": sum(c["binding"]["judge_required"] for c in cases),
                "completed": sum(e7.checkpoint_path(output, c).is_file() for c in cases)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--phase", choices=["prepare", "judge", "score", "all"], default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run_study(args.source, args.data, args.out, args.model, phase=args.phase, workers=args.workers),
                     ensure_ascii=False, indent=2))
