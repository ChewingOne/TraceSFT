"""Freeze and run the supplementary paired TAT-QA monetary difference study."""

import argparse
import io
import json
import os
import unittest
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from thesis_system import monetary_difference, tatqa
from thesis_system.contracts import digest, parse_dataset, require_disjoint
from thesis_system.execution import lock_config, run_worker, summarize
from thesis_system.experiments import compare_pairs
from thesis_system.monetary_difference import TOLERANCE, VERIFIER_VERSION, overlay_difference
from thesis_system.store import Store
from thesis_system.studies.evaluation_study import _freeze, _json_bytes, _latency_stats, _metrics
from thesis_system.studies.public_gold_audit import checked_bytes


HOLDOUT = Path(".thesis/holdout-40")
OUTPUT = Path(".thesis/holdout-40-run")
DEVELOPMENT = Path(".thesis/formal/evaluation")
CONTROL_TEST = Path("tests/test_monetary_difference.py")
METHODS = ("rules", "hybrid", "hybrid_difference")
RUN_SPEC = {"split": "model_test", "provider": "mlx-smoke", "max_tokens": 384}


def _sha(data):
    return sha256(data).hexdigest()


def _index(items):
    return {item["sample_id"]: item for item in items}


def _load_inputs(holdout):
    selection_bytes = (holdout / "selection.json").read_bytes()
    selection = json.loads(selection_bytes)
    if selection["scorer_version"] != tatqa.SCORER_VERSION:
        raise ValueError("数值评分器版本与补充批次不一致。")
    checked_bytes(Path(tatqa.__file__), selection["tatqa_module_sha256_at_freeze"])
    runtime = checked_bytes(holdout / selection["runtime_file"], selection["runtime_file_sha256"])
    records = parse_dataset(runtime, "eval_input")
    contexts = {row["product_id"] for row in records}
    if (len(records) != selection["sample_count"] or len(contexts) != selection["distinct_context_count"]
            or {row["split"] for row in records} != {RUN_SPEC["split"]}):
        raise ValueError("补充批次的记录数、上下文数或切分与冻结清单不一致。")
    excluded = []
    for name, saved in selection["excluded_inputs"].items():
        path = Path(name)
        role = "reference_qa" if path.name == "reference.jsonl" else "eval_input"
        earlier = parse_dataset(checked_bytes(path, saved["sha256"]), role)
        if len(earlier) != saved["records"]:
            raise ValueError(f"被排除记录数与冻结清单不一致：{path}")
        excluded.extend(earlier)
    require_disjoint(records, excluded)
    return selection, _sha(selection_bytes), runtime, records


def _overlay_items(pairs, samples):
    rows = []
    elapsed = []
    for pair in pairs:
        sample = samples[pair["sample_id"]]
        if digest(sample) != pair["input_hash"] or _sha(pair["response"].encode("utf-8")) != pair["response_hash"]:
            raise ValueError(f"复算输入或原答指纹不匹配：{pair['sample_id']}")
        started = perf_counter()
        verification = overlay_difference(sample, pair["response"], pair["candidate"]["state"])
        elapsed.append((perf_counter() - started) * 1000)
        rows.append({**pair, "rules": pair["base"]["state"], "hybrid": pair["candidate"]["state"],
                     "hybrid_difference": verification["state"], "verification": verification})
    return rows, elapsed


def _analysis(rows, score):
    labels = _index(score["items"])
    if len(rows) != len(labels) or set(_index(rows)) != labels.keys():
        raise ValueError("独立数值金标和三组配对案例不一致。")
    cases = [{**row, "numeric_status": labels[row["sample_id"]]["status"],
              "answer_type": labels[row["sample_id"]]["answer_type"]} for row in rows]
    scopes = {"all": cases, "applicable": [row for row in cases if row["verification"]["applicable"]],
              "triggered": [row for row in cases if row["verification"]["triggered"]],
              **{kind: [row for row in cases if row["answer_type"] == kind] for kind in tatqa.ANSWER_TYPES}}
    transitions = Counter((row["hybrid"], row["hybrid_difference"], row["numeric_status"]) for row in cases)
    return {
        "score": score["metrics"],
        "comparisons": {scope: {method: _metrics(subset, method) for method in METHODS} for scope, subset in scopes.items()},
        "verification": {
            "question_pattern_matched": sum(row["verification"]["question_matched"] for row in cases),
            "applicable": len(scopes["applicable"]), "hybrid_pass": sum(row["hybrid"] == "pass" for row in cases),
            "triggered": len(scopes["triggered"]),
            "triggered_outcomes": {state: sum(row["hybrid_difference"] == state for row in scopes["triggered"])
                                   for state in ("pass", "fail", "unresolved")},
            "triggered_reasons": dict(Counter(row["verification"]["reason"] for row in scopes["triggered"])),
        },
        "hybrid_to_overlay_transitions": [{"hybrid": before, "hybrid_difference": after, "numeric_status": label, "count": number}
                                          for (before, after, label), number in sorted(transitions.items())],
        "count_cases": [{"sample_id": row["sample_id"], "numeric_status": row["numeric_status"],
                         **{method: row[method] for method in METHODS}} for row in scopes["count"]],
    }, cases


def _freeze_development(output):
    suite = unittest.defaultTestLoader.discover(str(CONTROL_TEST.parent), pattern=CONTROL_TEST.name)
    log = io.StringIO()
    test_result = unittest.TextTestRunner(stream=log).run(suite)
    if not test_result.wasSuccessful() or test_result.testsRun == 0:
        raise ValueError(f"差额核验的开发回归未通过：\n{log.getvalue()}")
    dev_protocol = json.loads((DEVELOPMENT / "protocol.json").read_bytes())
    raw = checked_bytes(DEVELOPMENT / "runtime/eval.jsonl", dev_protocol["runtime_file_sha256"])
    samples = _index(parse_dataset(raw, "eval_input"))
    paired = (DEVELOPMENT / "paired.json").read_bytes()
    numeric = (DEVELOPMENT / "numeric-score.json").read_bytes()
    rows, _ = _overlay_items(json.loads(paired)["items"], samples)
    metrics, cases = _analysis(rows, json.loads(numeric))
    report = {
        "scope": "E1 archived answers used for development; controlled unit tests use separate constructed answers",
        "controlled_test_methods": test_result.testsRun, "controlled_test_success": True,
        "archived_files_sha256": {"paired": _sha(paired), "numeric_score": _sha(numeric), "runtime": _sha(raw)},
        "verification": metrics["verification"], "transitions": metrics["hybrid_to_overlay_transitions"],
        "pattern_cases": [{"sample_id": row["sample_id"], "question": row["question"], "response": row["response"],
                           "hybrid": row["hybrid"], "numeric_status": row["numeric_status"],
                           "verification": row["verification"]} for row in cases if row["verification"]["question_matched"]],
    }
    report_bytes = _json_bytes(report)
    _freeze(output / "development.json", report_bytes)
    return _sha(report_bytes)


def _protocol(output, selection, manifest_sha, dataset, records, source):
    path = output / "protocol.json"
    existing = json.loads(path.read_bytes()) if path.exists() else {}
    sources = (Path(monetary_difference.__file__), Path(__file__), CONTROL_TEST)
    source_hashes = {}
    for code in sources:
        data = code.read_bytes()
        source_hashes[code.name] = _sha(data)
        _freeze(output / "frozen_source" / code.name, data)
    if existing:
        development_sha = _sha(checked_bytes(output / "development.json", existing["development_report_sha256"]))
    else:
        development_sha = _freeze_development(output)
    hybrid_config = lock_config({**RUN_SPEC, "judge_mode": "hybrid"}, records)
    protocol = {
        "study": "E6", "frozen_at_utc": existing.get("frozen_at_utc") or datetime.now(timezone.utc).isoformat(),
        "selection_sha256": manifest_sha, "runtime_sha256": selection["runtime_file_sha256"],
        "gold_sha256": selection["gold_file_sha256"], "scorer_version": tatqa.SCORER_VERSION,
        "dataset_id": dataset["dataset_id"], "snapshot_hash": dataset["snapshot_hash"],
        "sample_count": selection["sample_count"], "counts_by_type": selection["selection"]["counts_by_type"],
        "source_run_id": source["run_id"], "rules_config": source["config"], "hybrid_config": hybrid_config,
        "methods": METHODS, "verifier_version": VERIFIER_VERSION, "code_sha256": source_hashes,
        "development_report_sha256": development_sha, "offline_model_weights": True,
        "comparison_policy": "generate once in rules run; replay the identical response in hybrid; reuse exact hybrid verdict in overlay",
        "activation_policy": {
            "candidate": "TAT-QA exact English question form with the same metric in two distinct calendar years; excludes rates, shares, averages and multi-period questions",
            "applicability": "candidate with a monetary metric or identifiable monetary cited row; explicit non-monetary rows excluded",
            "change": "second minus first; between orders years chronologically; difference uses magnitude; decrease reverses subtraction",
            "pass_only": "ambiguous evidence or final amount abstains; deterministic mismatch fails; all other hybrid results retained",
            "evidence": "reuse cited TSV, unique exact metric or matched group and row, unique year columns; scales from TSV or cited table introduction",
            "tolerance_in_table_units": str(TOLERANCE),
        },
        "metric_denominators": {
            "coverage": "all cases of reported slice",
            "false_pass": "all oracle-known numerical errors in slice",
            "false_fail": "all oracle-known numerical correct in slice",
            "gold_unresolved": "score separately; omitted from numerical false-pass and false-fail denominators",
        },
        "score_policy": "separate locked public numeric scorer; oracle opened only after freezing the unscored overlay verdicts",
    }
    _freeze(path, _json_bytes(protocol))
    return protocol


def _finish_source(store, run):
    if run["status"] in {"running", "failed"} and run["completed"] < run["total"]:
        run = store.resume_run(run["run_id"])
    if run["status"] == "queued":
        run_worker(store)
    report = summarize(store, run["run_id"])
    if report["metrics"]["archived_responses"] != report["metrics"]["total"]:
        raise ValueError(f"原答未全部归档，检查源运行后可续跑：{report['run']['run_id']} {report['run']['error']}")
    return report


def run_study(output=OUTPUT, holdout=HOLDOUT, *, prepare_only=False):
    output, holdout = Path(output), Path(holdout)
    os.environ["HF_HUB_OFFLINE"] = "1"
    selection, manifest_sha, runtime, samples = _load_inputs(holdout)
    store = Store(output / "state")
    dataset = store.register_bytes(runtime, "eval_input")
    source = store.create_run(dataset["dataset_id"], {**RUN_SPEC, "judge_mode": "rules"})
    protocol = _protocol(output, selection, manifest_sha, dataset, samples, source)
    if prepare_only:
        return {"protocol": str(output / "protocol.json"), "source_run_id": source["run_id"], "status": source["status"]}

    started = perf_counter()
    print(f"E6 frozen for {len(samples)} questions; processing original answers.", flush=True)
    rules = _finish_source(store, source)
    hybrid_run = store.create_replay(source["run_id"], "hybrid")
    hybrid_config = hybrid_run["config"]
    if any(hybrid_config.get(key) != value for key, value in protocol["hybrid_config"].items()):
        raise ValueError("混合复评配置与推理前冻结的协议不一致。")
    print("Original answers archived; replaying existing hybrid evaluator.", flush=True)
    if hybrid_run["status"] == "running" or (
        hybrid_run["status"] == "failed" and hybrid_run["completed"] + hybrid_run["failed"] < hybrid_run["total"]
    ):
        hybrid_run = store.resume_run(hybrid_run["run_id"])
    if hybrid_run["status"] == "queued":
        run_worker(store)
    hybrid = summarize(store, hybrid_run["run_id"])
    if hybrid["metrics"]["pending_or_in_progress"]:
        raise ValueError(f"混合复评未处理完全部样本：{hybrid['run']['error']}")
    pair = compare_pairs(store, source["run_id"], hybrid_run["run_id"])
    alignment = pair["alignment"]
    if not (alignment["same_dataset_version"] and alignment["same_implementation"] and alignment["candidate_replays_base"]
            and alignment["common_prediction_source"] == source["run_id"] and alignment["paired_samples"] == len(samples)):
        raise ValueError("补充实验必须共享数据版本、实现及逐题原回答。")
    rows, timings = _overlay_items(pair["items"], _index(samples))
    overlay_sha = digest([(row["sample_id"], row["input_hash"], row["response_hash"], row["hybrid"], row["verification"])
                          for row in rows])
    _freeze(output / "overlay-verdicts.json", _json_bytes({"hybrid_run_id": hybrid_run["run_id"], "overlay_sha256": overlay_sha,
                                                           "items": rows}))
    for name, artifact in (("rules-run", rules), ("hybrid-run", hybrid), ("paired", pair)):
        _freeze(output / f"{name}.json", _json_bytes(artifact))

    gold = [json.loads(line) for line in checked_bytes(holdout / selection["gold_file"], selection["gold_file_sha256"]).splitlines()]
    expected_counts = selection["selection"]["counts_by_type"]
    if Counter(label["answer_type"] for label in gold) != expected_counts:
        raise ValueError("独立评分标签的题型分布与冻结清单不一致。")
    numeric = tatqa.score_predictions(rules, gold)
    metrics, cases = _analysis(rows, numeric)
    _freeze(output / "numeric-score.json", _json_bytes(numeric))
    _freeze(output / "cases.json", _json_bytes(cases))
    summary = {
        "study": "E6", "protocol_sha256": _sha((output / "protocol.json").read_bytes()),
        "run_ids": {"rules": source["run_id"], "hybrid": hybrid_run["run_id"], "hybrid_difference": f"overlay_{overlay_sha}"},
        "alignment": {**alignment, "overlay_uses_existing_hybrid_verdict": True}, **metrics,
        "cost": {
            "generation_tokens_archived": pair["metrics"]["base_cost"]["generation_tokens"],
            "generation_latency": _latency_stats(row["base"]["generation_latency_ms"] for row in rows),
            "hybrid_judge_outputs_archived": pair["metrics"]["candidate_cost"]["judge_outputs_archived"],
            "hybrid_judge_output_tokens_archived": pair["metrics"]["candidate_cost"]["judge_output_tokens"],
            "hybrid_judge_latency": _latency_stats(row["candidate"]["judge_latency_ms"] for row in rows),
            "new_generation_calls_in_each_comparison": 0, "new_judge_calls_in_overlay": 0,
            "overlay_cpu_wall_ms": round(sum(timings), 4), "overlay_per_sample_ms": _latency_stats(timings),
            "study_wall_seconds": round(perf_counter() - started, 3),
        },
        "scope": "numeric correctness on one small disjoint TAT-QA batch; overlay is a narrow verifier for an existing hybrid pass",
    }
    summary_path = output / "summary.json"
    if not summary_path.exists():
        _freeze(summary_path, _json_bytes(summary))
    else:
        archive = json.loads(summary_path.read_bytes())
        if {**summary, "cost": archive["cost"]} != archive:
            raise ValueError("复算结果与已归档汇总不一致。")
        summary = archive
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--holdout", type=Path, default=HOLDOUT)
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args()
    summary = run_study(options.out, options.holdout, prepare_only=options.prepare_only)
    if options.prepare_only:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({key: summary[key] for key in ("study", "run_ids", "score", "verification", "cost")},
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
