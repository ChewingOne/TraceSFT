"""Run a frozen public numeric evaluation on two evaluations of identical answers."""

import argparse
import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from thesis_system.contracts import digest, require_disjoint
from thesis_system.execution import run_worker, summarize
from thesis_system.experiments import compare_pairs
from thesis_system.store import Store, atomic_write, jsonl
from thesis_system.tatqa import SCORER_VERSION, build_fixture, build_held_out_fixture, fetch_source, score_predictions


DECIDED = {"pass", "fail"}
STATES = ("pass", "fail", "unresolved", "technical_error", "incomplete")
SOURCE_PATH = Path(".thesis/public/private_oracle/upstream.json")


def _json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _freeze(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"冻结产物已存在且内容不同：{path}，请使用新的实验目录。")
    else:
        atomic_write(path, content)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _metrics(cases, method):
    matrix = Counter((row["numeric_status"], row[method]) for row in cases)
    known_pass = sum(matrix["pass", state] for state in STATES)
    known_fail = sum(matrix["fail", state] for state in STATES)
    state_counts = Counter(row[method] for row in cases)
    hits, false_blocks = matrix["fail", "fail"], matrix["pass", "fail"]
    false_passes = matrix["fail", "pass"]
    joint = sum(matrix[label, state] for label in DECIDED for state in DECIDED)
    return {
        "total": len(cases), "numeric_known_correct": known_pass, "numeric_known_incorrect": known_fail,
        "states": {state: state_counts[state] for state in STATES},
        "decision_coverage": _ratio(state_counts["pass"] + state_counts["fail"], len(cases)),
        "joint_decided": joint, "agreement_joint": _ratio(hits + matrix["pass", "pass"], joint),
        "error_true_positive": hits, "numeric_false_pass": false_passes, "numeric_false_fail": false_blocks,
        "error_precision": _ratio(hits, hits + false_blocks), "error_recall": _ratio(hits, known_fail),
        "error_f1": _ratio(2 * hits, hits + false_blocks + known_fail),
        "false_pass_rate_among_numeric_errors": _ratio(false_passes, known_fail),
        "false_fail_rate_among_numeric_correct": _ratio(false_blocks, known_pass),
        "matrix": {gold: {state: matrix[gold, state] for state in STATES} for gold in ("pass", "fail", "unresolved")},
    }


def _latency_stats(items):
    values = sorted(value for value in items if value is not None)
    return {
        "recorded": len(values),
        "p50_ms": values[math.ceil(.50 * len(values)) - 1] if values else None,
        "p95_ms": values[math.ceil(.95 * len(values)) - 1] if values else None,
    }


def _work(store, run_id):
    run = store.get_run(run_id)
    if run["status"] == "running":
        run = store.resume_run(run_id)
    if run["status"] == "queued":
        run_worker(store)
    return summarize(store, run_id)


def _blind_items(report, samples):
    rows = []
    for item in report["items"]:
        response = (item["result"] or {}).get("response")
        if not response:
            continue
        sample_id = item["sample_id"]
        sample = samples[sample_id]
        rows.append({
            "sample_id": sample_id, "run_id": report["run"]["run_id"], "input_hash": item["input_hash"],
            "response_hash": sha256(response.encode("utf-8")).hexdigest(),
            "question": sample["question"], "context": sample["context"], "answer_to_review": response,
        })
    return rows


def run_study(output, *, data, arithmetic=60, count=20):
    output = Path(output)
    batch = build_held_out_fixture(data, arithmetic=arithmetic, count=count)
    smoke = build_fixture(data)
    require_disjoint(batch["eval"], smoke["eval"] + smoke["reference"])
    runtime = jsonl(batch["eval"])
    gold = jsonl(batch["oracle"])
    _freeze(output / "runtime" / "eval.jsonl", runtime)
    _freeze(output / "private_oracle" / "numeric_gold.jsonl", gold)

    store = Store(output / "state")
    dataset = store.register_bytes(runtime, "eval_input")
    source = store.create_run(dataset["dataset_id"], {
        "provider": "mlx-smoke", "split": "model_test", "judge_mode": "rules", "max_tokens": 384,
    })
    protocol = {
        "study": "E1", "selection": batch["selection"], "scorer_version": SCORER_VERSION,
        "dataset_id": dataset["dataset_id"], "snapshot_hash": dataset["snapshot_hash"],
        "runtime_file_sha256": sha256(runtime).hexdigest(), "gold_file_sha256": sha256(gold).hexdigest(),
        "run_config": source["config"], "source_run_id": source["run_id"],
        "methods": ["rules", "hybrid"], "prediction_policy": "generate once then replay byte-identical responses",
        "reference_label": "pinned public numeric gold and independent normalizer",
        "coverage_denominator": "all selected questions", "positive_class": "numeric error",
    }
    _freeze(output / "protocol.json", _json_bytes(protocol))
    print(f"Frozen E1 dataset {dataset['dataset_id']} with {len(batch['eval'])} questions.", flush=True)

    started = perf_counter()
    source_report = _work(store, source["run_id"])
    if source_report["metrics"]["archived_responses"] != len(batch["eval"]):
        raise ValueError("冻结批次存在未生成的原回答；请查阅运行状态并恢复源运行。")
    print(f"Archived {len(batch['eval'])} original answers; pairing evaluations.", flush=True)
    reports = {}
    for mode in protocol["methods"]:
        run = store.create_replay(source["run_id"], mode)
        reports[mode] = _work(store, run["run_id"])
        atomic_write(output / f"{mode}-run.json", _json_bytes(reports[mode]))
    pair = compare_pairs(store, reports["rules"]["run"]["run_id"], reports["hybrid"]["run"]["run_id"])
    if not pair["alignment"]["same_implementation"] or pair["alignment"]["common_prediction_source"] != source["run_id"]:
        raise ValueError("对照任务需要同一实现版本及同一归档回答来源。")
    numeric = score_predictions(source_report, batch["oracle"])
    labels = {row["sample_id"]: row for row in numeric["items"]}
    cases = []
    risks = []
    for row in pair["items"]:
        label = labels[row["sample_id"]]
        case = {
            "sample_id": row["sample_id"], "answer_type": label["answer_type"], "numeric_status": label["status"],
            "rules": row["base"]["state"], "hybrid": row["candidate"]["state"],
        }
        cases.append(case)
        if (case["numeric_status"] == "fail" and case["hybrid"] == "pass") or case["hybrid"] == "technical_error":
            risks.append({**case, "question": row["question"], "response": row["response"], "numeric_reference": label,
                          "judge_reason": row["candidate"]["reason"], "evidence_ids": row["candidate"]["evidence_ids"]})
    summary = {
        "study": "E1", "source_run_id": source["run_id"], "run_ids": {mode: report["run"]["run_id"] for mode, report in reports.items()},
        "alignment": pair["alignment"], "score": numeric["metrics"],
        "by_method": {mode: _metrics(cases, mode) for mode in protocol["methods"]},
        "by_answer_type": {answer_type: {mode: _metrics([case for case in cases if case["answer_type"] == answer_type], mode)
                                        for mode in protocol["methods"]} for answer_type in ("arithmetic", "count")},
        "transitions": pair["transitions"], "human_review_coverage": pair["metrics"]["review"]["coverage"],
        "cost": {
            "generation_tokens_archived": pair["metrics"]["base_cost"]["generation_tokens"],
            "new_generation_tokens_each_replay": 0,
            "generation_latency": _latency_stats(row["base"]["generation_latency_ms"] for row in pair["items"]),
            "judge_output_tokens_archived": pair["metrics"]["candidate_cost"]["judge_output_tokens"],
            "judge_latency": _latency_stats(row["candidate"]["judge_latency_ms"] for row in pair["items"]),
            "study_wall_seconds_this_invocation": round(perf_counter() - started, 3),
        },
        "scope": "numeric correctness on the selected public arithmetic/count questions; not a semantic or human benchmark",
    }
    for name, value in (("paired.json", pair), ("numeric-score.json", numeric), ("summary.json", summary), ("risk-cases.json", risks)):
        atomic_write(output / name, _json_bytes(value))
    atomic_write(output / "blind_review" / "queue.jsonl", jsonl(_blind_items(source_report, {row["sample_id"]: row for row in batch["eval"]})))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(".thesis/formal/evaluation"))
    parser.add_argument("--source", type=Path, default=SOURCE_PATH)
    args = parser.parse_args()
    data = args.source.read_bytes() if args.source.exists() else fetch_source()
    summary = run_study(args.out, data=data)
    print(json.dumps({"score": summary["score"], "transitions": summary["transitions"], "cost": summary["cost"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
