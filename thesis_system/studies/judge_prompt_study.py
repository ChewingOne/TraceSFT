"""Compare the filled Judge example with a keys-only prompt on archived E1 answers."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from thesis_system.contracts import digest
from thesis_system.evaluation import JUDGE_PROMPT_VERSION, judge_messages, merge_judge, parse_judge
from thesis_system.execution import lock_config
from thesis_system.inference import MLXProvider
from thesis_system.store import atomic_write


E1 = Path(".thesis/formal/evaluation")
EXAMPLE = '{"accuracy":"pass","grounding":"pass","line":"L4","reason":"Matches the stated number."}'
WITH_EXAMPLE = "Example: " + EXAMPLE + ". "
KEYS_ONLY = "Use exactly four top-level keys: accuracy, grounding, line, and reason. "


def _write(path, payload):
    atomic_write(path, (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode())


def _freeze(path, protocol):
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise ValueError("现有提示词实验目录的冻结协议不同，请指定新目录。")
    else:
        _write(path, protocol)


def _variant(messages):
    system = messages[0]["content"]
    if system.count(WITH_EXAMPLE) != 1:
        raise ValueError("归档裁判提示词的示例与实验协议不一致。")
    return [{**messages[0], "content": system.replace(WITH_EXAMPLE, KEYS_ONLY)}, *messages[1:]]


def _judge(provider, sample, rule, messages, max_tokens):
    judgement = provider.generate_messages(messages, max_tokens=max_tokens)
    raw = judgement.pop("response")
    try:
        if judgement["finish_reason"] == "length":
            raise ValueError("Judge 响应达到生成长度上限。")
        verdict = merge_judge(rule, parse_judge(sample, raw))
    except ValueError as exc:
        return {"state": "technical_error", "error": str(exc), "raw": raw, "usage": judgement}
    return {"state": verdict["status"], "verdict": verdict, "raw": raw, "usage": judgement}


def _exact_example(raw):
    lines = raw.strip().splitlines()
    if lines and lines[0].lower() in {"```json", "```"} and lines[-1] == "```":
        raw = "\n".join(lines[1:-1])
    try:
        return json.loads(raw) == json.loads(EXAMPLE)
    except ValueError:
        return False


def _metrics(rows, method):
    states = Counter(row[method]["state"] for row in rows)
    cross = Counter((row["numeric_status"], row[method]["state"]) for row in rows)
    known_errors = sum(row["numeric_status"] == "fail" for row in rows)
    known_correct = sum(row["numeric_status"] == "pass" for row in rows)
    emitted = [row[method] for row in rows if "raw" in row[method]]
    return {
        "states": dict(states), "clear_decisions": states["pass"] + states["fail"],
        "total": len(rows), "false_accepts": cross["fail", "pass"], "known_errors": known_errors,
        "false_rejects": cross["pass", "fail"], "known_correct": known_correct,
        "known_correct_abstentions": cross["pass", "unresolved"],
        "exact_example": sum(_exact_example(row["raw"]) for row in emitted),
        "output_tokens": sum(row["usage"]["generation_tokens"] for row in emitted),
        "judge_calls": len(emitted),
    }


def run_study(e1, output):
    runtime, rules, hybrid, gold = (
        e1 / name for name in ("runtime/eval.jsonl", "rules-run.json", "hybrid-run.json", "numeric-score.json")
    )
    samples = {row["sample_id"]: row for line in runtime.read_text().splitlines() if (row := json.loads(line))}
    baseline = json.loads(hybrid.read_text())
    config = baseline["run"]["config"]
    current = lock_config({
        "provider": config["provider"], "split": config["split"],
        "judge_mode": "hybrid", "max_tokens": config["max_tokens"],
    }, list(samples.values()))
    if any(config.get(key) != val for key, val in current.items()):
        raise ValueError("当前运行配置与 E1 归档混合评测不一致。")
    archived = {row["sample_id"]: row for row in baseline["items"]}
    rules_items = json.loads(rules.read_text())["items"]
    if len(samples) != len(rules_items) or samples.keys() != archived.keys():
        raise ValueError("归档评测未完整覆盖冻结 E1 输入。")
    protocol = {
        "study": "E1 development-only prompt comparison",
        "inputs": {str(path): sha256(path.read_bytes()).hexdigest() for path in (runtime, rules, hybrid, gold)},
        "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "sample_count": len(samples), "base_prompt_version": JUDGE_PROMPT_VERSION,
        "change": {"before": WITH_EXAMPLE, "after": KEYS_ONLY},
        "config": current, "sample_policy": "reuse archived rule-evaluation responses; judge the same cases in both arms",
        "output_policy": "leave E1 and supplementary E6 protocols and archives unchanged",
    }
    _freeze(output / "protocol.json", protocol)
    observations = output / "observations.json"
    if observations.exists():
        rows = json.loads(observations.read_text())
    else:
        provider = MLXProvider(config["model_id"], config["model_revision"], config["max_tokens"])
        rows = []
        for i, item in enumerate(rules_items):
            key = item["sample_id"]
            sample, old = samples[key], archived[key]
            if not item["result"] or not old["result"]:
                raise ValueError(f"归档原回答缺失：{key}")
            response = item["result"]["response"]
            if item["input_hash"] != old["input_hash"] or item["input_hash"] != digest(sample) or response != old["result"]["response"]:
                raise ValueError(f"归档输入或原回答不一致：{key}")
            rule = item["result"]["verdict"]
            row = {"sample_id": key, "input_hash": item["input_hash"], "response_sha256": sha256(response.encode()).hexdigest()}
            if "judge_raw" in old["result"]:
                messages = judge_messages(sample, response)
                arms = [("filled_example", messages), ("keys_only", _variant(messages))]
                if i % 2:
                    arms.reverse()
                for method, prompt in arms:
                    row[method] = _judge(provider, sample, rule, prompt, config["judge_max_tokens"])
                row["replayed_archived_judge_exactly"] = row["filled_example"]["raw"] == old["result"]["judge_raw"]
            else:
                row["filled_example"] = row["keys_only"] = {"state": rule["status"]}
            rows.append(row)
        _write(observations, rows)
    labels = {row["sample_id"]: row["status"] for row in json.loads(gold.read_text())["items"]}
    rows = [{**row, "numeric_status": labels[row["sample_id"]]} for row in rows]
    transitions = Counter((row["filled_example"]["state"], row["keys_only"]["state"]) for row in rows)
    summary = {
        "study": "E1 development-only prompt comparison",
        "archived_baseline_raw_exact": sum(row.get("replayed_archived_judge_exactly", False) for row in rows),
        "metrics": {method: _metrics(rows, method) for method in ("filled_example", "keys_only")},
        "transitions": {f"{before}->{after}": count for (before, after), count in sorted(transitions.items())},
    }
    _write(output / "paired.json", rows)
    _write(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1", type=Path, default=E1)
    parser.add_argument("--out", type=Path, default=Path(".thesis/judge-prompt-study"))
    args = parser.parse_args()
    print(json.dumps(run_study(args.e1, args.out), ensure_ascii=False, indent=2))
