"""Measure durability and local batch cost with an instrumented inference backend."""

import argparse
import csv
import io
import json
import os
import platform
import re
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from thesis_system import execution
from thesis_system.contracts import canonical_json, digest
from thesis_system.finance import FIXTURE_SOURCE
from thesis_system.store import Store, atomic_write, jsonl


VERSION = "worker-reliability/1"
CONFIG = {"provider": "mlx-smoke", "judge_mode": "hybrid", "split": "feedback"}
BACKEND_VERSIONS = {"instrumented-backend": VERSION}
FAULT_POINTS = ("before_prediction_commit", "after_prediction_commit", "before_verdict_commit")
ABRUPT_EXIT = 72
TARGET = "recovery-0004"
LOAD_SIZES = (10, 100, 500)


def _samples(size):
    records = []
    for index in range(1, size + 1):
        sample_id = f"recovery-{index:04d}"
        records.append({
            "sample_id": sample_id,
            "product_id": f"controlled-product-{index:04d}",
            "split": "feedback",
            "question": f"工作负载样本 {sample_id} 的申购费率是多少？",
            "context": [{"evidence_id": f"controlled-doc-{index:04d}", "text": "资料范围：该产品尚未披露具体费用。"}],
            "source": dict(FIXTURE_SOURCE),
            "task": "insufficient_info",
        })
    return records


class _Journal:
    def __init__(self, path=None):
        self.path = path
        self.memory = []

    def record(self, phase, stage, sample_id):
        event = {"phase": phase, "stage": stage, "sample_id": sample_id}
        if self.path is None:
            self.memory.append(event)
            return
        with self.path.open("ab") as journal:
            journal.write((canonical_json(event) + "\n").encode("utf-8"))
            journal.flush()
            os.fsync(journal.fileno())

    def events(self):
        if self.path is None:
            return self.memory
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]


class _ControlledBackend:
    def __init__(self, journal, phase, malformed_sample=None):
        self.journal = journal
        self.phase = phase
        self.malformed_sample = malformed_sample

    def prepare(self):
        return None

    def __call__(self, sample):
        self.journal.record(self.phase, "generation", sample["sample_id"])
        answer = "材料未列出具体费用，需要补充产品文件。"
        if "核验附注" in sample["context"][0]["text"]:
            answer += "已读取修订附注。"
        return {"response": answer, "finish_reason": "stop"}

    def generate_messages(self, messages, *, max_tokens):
        sample = re.search(r"\brecovery-\d{4}\b", messages[1]["content"])
        if sample is None:
            raise RuntimeError("Recoverability fixture lost its sample identity in the Judge prompt.")
        sample_id = sample[0]
        self.journal.record(self.phase, "judge", sample_id)
        reply = canonical_json({"accuracy": "pass", "grounding": "pass", "line": "L1", "reason": "题内材料说明具体费用未披露。"})
        if sample_id == self.malformed_sample:
            reply = "{malformed"
        return {"response": reply, "finish_reason": "stop"}


def _prepare(store, records):
    dataset = store.register_bytes(jsonl(records), "eval_input")
    with patch.object(execution, "_versions", return_value=BACKEND_VERSIONS):
        run = store.create_run(dataset["dataset_id"], CONFIG)
    return dataset, run


def _execute(store, journal, phase, *, fault=None, malformed_sample=None):
    backend = _ControlledBackend(journal, phase, malformed_sample)
    with ExitStack() as stack:
        stack.enter_context(patch.object(execution, "_versions", return_value=BACKEND_VERSIONS))
        stack.enter_context(patch.object(execution.inference, "MLXProvider", return_value=backend))
        if fault == "before_verdict_commit":
            commit_verdict = store.finish_item

            def finish(run_id, sample_id, **fields):
                if sample_id == TARGET and fields.get("error") is None:
                    os._exit(ABRUPT_EXIT)
                return commit_verdict(run_id, sample_id, **fields)

            stack.enter_context(patch.object(store, "finish_item", new=finish))
        elif fault in {"before_prediction_commit", "after_prediction_commit"}:
            commit_prediction = store.save_prediction

            def save(run_id, sample_id, prediction):
                if sample_id == TARGET and fault == "before_prediction_commit":
                    os._exit(ABRUPT_EXIT)
                commit_prediction(run_id, sample_id, prediction)
                if sample_id == TARGET:
                    os._exit(ABRUPT_EXIT)

            stack.enter_context(patch.object(store, "save_prediction", new=save))
        return execution.run_worker(store)


def _final_rows(report):
    return [
        {key: item[key] for key in ("sample_id", "input_hash", "status", "result", "error")}
        for item in report["items"]
    ]


def _check(condition, explanation):
    if not condition:
        raise RuntimeError(explanation)


def _call_metrics(events):
    per_stage = {"generation": Counter(), "judge": Counter()}
    for event in events:
        per_stage[event["stage"]][event["sample_id"]] += 1
    return {
        stage: {
            "total": sum(counts.values()),
            "duplicate": sum(count - 1 for count in counts.values()),
            "duplicate_samples": sorted(sample_id for sample_id, count in counts.items() if count > 1),
        }
        for stage, counts in per_stage.items()
    }


def _compare_run(store, run_id, baseline):
    report = execution.summarize(store, run_id)
    final = _final_rows(report)
    target = {row["sample_id"]: row for row in baseline}
    actual = {row["sample_id"]: row for row in final}
    missing = sum(row["status"] != "completed" for row in final) + len(target.keys() - actual.keys())
    alignment = len(target.keys() ^ actual.keys()) + sum(
        target[key]["input_hash"] != actual[key]["input_hash"] for key in target.keys() & actual.keys()
    )
    mismatches = sum(target[key] != actual[key] for key in target.keys() & actual.keys())
    _check(report["run"]["status"] == "completed" and missing == alignment == mismatches == 0,
           f"Recovered run diverged from the clean baseline: {run_id}")
    return report, {
        "missing_items": missing, "alignment_errors": alignment, "result_mismatches": mismatches,
        "matching_result_digest": digest(final),
    }


def _baseline(folder, records):
    store, journal = Store(folder), _Journal()
    version, run = _prepare(store, records)
    started = perf_counter()
    _execute(store, journal, "clean")
    elapsed_ms = (perf_counter() - started) * 1000
    report = execution.summarize(store, run["run_id"])
    _check(report["run"]["status"] == "completed" and report["metrics"]["pass"] == len(records), "Clean run did not finish.")
    final = _final_rows(report)
    return final, {
        "dataset_id": version["dataset_id"], "implementation_hash": run["config"]["implementation_hash"],
        "run_id": run["run_id"], "elapsed_ms": elapsed_ms, "result_digest": digest(final),
        "calls": _call_metrics(journal.events()),
    }


def _abrupt_exit(folder, records, baseline, fault):
    store = Store(folder)
    _, run = _prepare(store, records)
    run_id = run["run_id"]
    trace = folder / "trace.jsonl"
    started = perf_counter()
    child = subprocess.run(
        [sys.executable, "-m", "thesis_system.studies.recovery_study", "--child", str(folder), str(trace), fault],
        check=False, timeout=30,
    )
    child_ms = (perf_counter() - started) * 1000
    _check(child.returncode == ABRUPT_EXIT and store.get_run(run_id)["status"] == "running", "Child did not exit at the designated checkpoint.")
    before = store.list_items(run_id)
    preserved = {item["sample_id"]: item for item in before if item["status"] == "completed"}
    _check(len(preserved) == 3 and sum(item["status"] == "running" for item in before) == 1,
           "Unexpected number of checkpoints at abrupt exit.")
    prediction_saved = store.read_prediction(run_id, TARGET) is not None
    journal = _Journal(trace)
    started = perf_counter()
    store.resume_run(run_id)
    _execute(store, journal, "resume")
    resume_ms = (perf_counter() - started) * 1000
    report, validation = _compare_run(store, run_id, baseline)
    after = {item["sample_id"]: item for item in report["items"]}
    unchanged = sum(after[key] == item for key, item in preserved.items())
    events = journal.events()
    calls = _call_metrics(events)
    expected_duplicate = {
        "before_prediction_commit": (1, 0), "after_prediction_commit": (0, 0), "before_verdict_commit": (0, 1),
    }[fault]
    _check((calls["generation"]["duplicate"], calls["judge"]["duplicate"]) == expected_duplicate,
           "Unexpected duplicate calls after restart.")
    _check(unchanged == len(preserved) and after[TARGET]["attempts"] == 2, "Unexpected checkpoint reuse.")
    _check(prediction_saved == (fault != "before_prediction_commit"), "Unexpected prediction state after child exit.")
    return {
        "fault": fault, "child_exit_code": child.returncode, "run_id": run_id, "target": TARGET,
        "child_wall_ms_including_startup": child_ms, "resume_wall_ms": resume_ms,
        "initial_state": dict(Counter(row["status"] for row in before)), "target_prediction_saved": prediction_saved,
        "preserved_successes": unchanged, "preserved_successes_denominator": len(preserved),
        "checkpoint_reuse": unchanged / len(preserved), "target_attempts": after[TARGET]["attempts"],
        "calls": calls, **validation, "events": events,
        "rows": {"before_resume": before, "after_resume": report["items"]},
    }


def _invalid_judge(folder, records, baseline):
    store, journal = Store(folder), _Journal()
    _, run = _prepare(store, records)
    run_id = run["run_id"]
    _execute(store, journal, "malformed", malformed_sample=TARGET)
    initial = execution.summarize(store, run_id)
    target = next(item for item in initial["items"] if item["sample_id"] == TARGET)
    _check(initial["run"]["status"] == "failed" and initial["metrics"]["technical_errors"] == 1
           and target["result"]["judge_raw"] == "{malformed" and store.read_prediction(run_id, TARGET) is not None,
           "Malformed Judge was not isolated as a technical error.")
    started = perf_counter()
    store.resume_run(run_id)
    _execute(store, journal, "resume")
    resume_ms = (perf_counter() - started) * 1000
    report, validation = _compare_run(store, run_id, baseline)
    previous = {item["sample_id"]: item for item in initial["items"] if item["status"] == "completed"}
    unchanged = sum(item == previous.get(item["sample_id"]) for item in report["items"])
    calls = _call_metrics(journal.events())
    _check(calls["generation"]["duplicate"] == 0 and calls["judge"]["duplicate"] == 1 and unchanged == len(previous),
           "Malformed Judge retry did not preserve successfully stored results and generation.")
    return {
        "fault": "malformed_judge", "run_id": run_id, "target": TARGET,
        "technical_errors_before_resume": initial["metrics"]["technical_errors"],
        "initial_error": target["error"], "initial_judge_output": target["result"]["judge_raw"],
        "resume_wall_ms": resume_ms, "preserved_successes": unchanged, "preserved_successes_denominator": len(previous),
        "checkpoint_reuse": unchanged / len(previous), "calls": calls, **validation, "events": journal.events(),
        "rows": {"before_resume": initial["items"], "after_resume": report["items"]},
    }


def _content_change(folder, records):
    store = Store(folder)
    original, first = _prepare(store, records)
    _, duplicate = _prepare(store, list(reversed(records)))
    _check(duplicate["run_id"] == first["run_id"], "Reordered registration did not deduplicate the same submission.")
    _execute(store, _Journal(), "original")
    before = execution.summarize(store, first["run_id"])
    revised_records = [
        {**row, "context": [{**row["context"][0], "text": row["context"][0]["text"] + "核验附注。"}]}
        if row["sample_id"] == TARGET else row for row in records
    ]
    revised, second = _prepare(store, revised_records)
    with patch.object(execution, "_versions", return_value=BACKEND_VERSIONS):
        try:
            store.create_run(revised["dataset_id"], CONFIG, prediction_source=first)
        except ValueError as exc:
            replay_error = str(exc)
        else:
            raise RuntimeError("Cross-version replay accepted a mismatched input hash.")
    _check(len(store.list_runs()) == 2, "An unsuccessful replay left a partial run in SQLite.")
    journal = _Journal()
    _execute(store, journal, "revised")
    after = execution.summarize(store, second["run_id"])
    _check([item["sample_id"] for item in before["items"]] == [item["sample_id"] for item in after["items"]],
           "Same-ID edit unexpectedly changed sample identity.")
    changed = [new["sample_id"] for old, new in zip(before["items"], after["items"], strict=True) if old["input_hash"] != new["input_hash"]]
    revised_responses = [new["sample_id"] for old, new in zip(before["items"], after["items"], strict=True)
                         if old["result"]["response"] != new["result"]["response"]]
    _check(changed == revised_responses == [TARGET]
           and original["dataset_id"] != revised["dataset_id"] and first["fingerprint"] != second["fingerprint"]
           and original["snapshot_hash"] == store.get_dataset(original["dataset_id"])["snapshot_hash"]
           and store.read_records(original["dataset_id"]) == records,
           "Same-ID content edit failed to isolate, bind, or preserve input and output versions.")
    return {
        "target": TARGET, "duplicate_submission_reused": True, "same_sample_ids": True,
        "changed_input_hash_samples": changed, "changed_response_samples": revised_responses,
        "new_dataset_id": revised["dataset_id"], "original_dataset_id": original["dataset_id"],
        "new_run_fingerprint": second["fingerprint"], "original_run_fingerprint": first["fingerprint"],
        "original_snapshot_unchanged": True, "stale_replay_rejected": True, "stale_replay_error": replay_error,
        "stale_replay_rolled_back": True, "new_run_calls": _call_metrics(journal.events()),
    }


def _load(folder, repetitions):
    trials = []
    groups = []
    for size in LOAD_SIZES:
        records = _samples(size)
        measured = []
        for attempt in range(1, repetitions + 1):
            started = perf_counter()
            store = Store(folder / f"{size}-{attempt}")
            _, run = _prepare(store, records)
            prepare_ms = (perf_counter() - started) * 1000
            journal = _Journal()
            started = perf_counter()
            _execute(store, journal, "load")
            elapsed_ms = (perf_counter() - started) * 1000
            report = execution.summarize(store, run["run_id"])
            metrics = report["metrics"]
            calls = _call_metrics(journal.events())
            _check(metrics["execution_completed"] == size and metrics["pass"] == size and metrics["technical_errors"] == 0
                   and all(row["total"] == size and row["duplicate"] == 0 for row in calls.values()), f"Load trial failed for {size} samples.")
            measured.append(elapsed_ms)
            trials.append({"samples": size, "repetition": attempt, "prepare_ms": prepare_ms, "worker_ms": elapsed_ms,
                           "samples_per_second": size * 1000 / elapsed_ms, "completed": metrics["execution_completed"],
                           "technical_errors": metrics["technical_errors"], "generation_calls": calls["generation"]["total"],
                           "judge_calls": calls["judge"]["total"], "result_digest": digest(_final_rows(report))})
        digests = {row["result_digest"] for row in trials if row["samples"] == size}
        _check(len(digests) == 1, f"Repeated load trials disagreed for {size} samples.")
        groups.append({"samples": size, "repetitions": repetitions, "worker_ms_median": median(measured),
                       "worker_ms_min": min(measured), "worker_ms_max": max(measured),
                       "samples_per_second_at_median": size * 1000 / median(measured), "result_digest": digests.pop()})
    return groups, trials


def _markdown(summary):
    lines = [
        "# 恢复、版本隔离与受控负载复验", "",
        "使用实际 SQLite 快照、任务队列、worker、规则核验、Judge 结构化解析和复评绑定。供应端替换为确定性受控响应。",
        "硬退出由独立子进程执行，调用事件在退出前持久化。负载组使用内存计数，耗时包含 worker 调度与落盘。", "",
        "| 注入点 | 先前成功项复用 | 重复生成 | 重复 Judge | 恢复耗时（毫秒） | 缺失／对齐错误／结果差异 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    labels = ("预测落库前硬退出", "预测落库后硬退出", "判定落库前硬退出", "Judge 返回无效 JSON")
    for label, case in zip(labels, summary["faults"], strict=True):
        calls = case["calls"]
        lines.append(f"| {label} | {case['preserved_successes']}/{case['preserved_successes_denominator']} | "
                     f"{calls['generation']['duplicate']} | {calls['judge']['duplicate']} | {case['resume_wall_ms']:.2f} | "
                     f"{case['missing_items']}／{case['alignment_errors']}／{case['result_mismatches']} |")
    lines.extend(["", "同 ID 的资料修订创建新快照和运行指纹，跨版本复评复制被拒绝，原快照仍可读取。",
                  "重复提交等价输入复用同一运行。", "",
                  "| 批次样本 | 重复 | worker 耗时中位数（毫秒） | 最短–最长（毫秒） | 样本／秒 |",
                  "| --- | --- | --- | --- | --- |"])
    for row in summary["load"]:
        lines.append(f"| {row['samples']} | {row['repetitions']} | {row['worker_ms_median']:.2f} | "
                     f"{row['worker_ms_min']:.2f}–{row['worker_ms_max']:.2f} | {row['samples_per_second_at_median']:.2f} |")
    lines.extend(["", "耗时仅描述本机受控工作负载。生成与 Judge 计数表示模拟供应端调用次数。",
                  "异常均在预设边界注入，恢复耗时从重新入队到 worker 处理完成。",
                  "逐次负载见 [load_trials.csv](load_trials.csv)，输入指纹、逐次调用和原始异常见 [summary.json](summary.json)。",
                  "恢复前后原始记录见 [case_rows.json](case_rows.json)，故障组冻结输入见 [fault_inputs.jsonl](fault_inputs.jsonl)。"])
    return "\n".join(lines) + "\n"


def run_study(output, repetitions=3):
    if repetitions < 1:
        raise ValueError("重复次数至少为 1。")
    output = Path(output)
    records = _samples(10)
    with TemporaryDirectory(prefix="grounded-qa-recovery-") as working:
        work = Path(working)
        original, baseline = _baseline(work / "baseline", records)
        faults = [_abrupt_exit(work / fault, records, original, fault) for fault in FAULT_POINTS]
        faults.append(_invalid_judge(work / "malformed-judge", records, original))
        revision = _content_change(work / "revision", records)
        loads, trials = _load(work / "load", repetitions)

    evidence = {"clean_baseline": original, "faults": {case["fault"]: case.pop("rows") for case in faults}}
    summary = {
        "protocol_version": VERSION, "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {"platform": platform.platform(), "architecture": platform.machine(),
                        "python": platform.python_version(), "sqlite": sqlite3.sqlite_version, "journal_mode": "WAL"},
        "scope": "controlled_backend_instrumentation",
        "protocol": {"config": CONFIG, "backend": BACKEND_VERSIONS, "load_sizes": list(LOAD_SIZES), "load_repetitions": repetitions,
                     "fault_points": list(FAULT_POINTS), "fault_repetitions": 1, "fault_target": TARGET,
                     "fault_input_fingerprint": digest(records)},
        "baseline": baseline, "faults": faults, "content_change": revision, "load": loads,
    }
    trial_csv = io.StringIO(newline="")
    writer = csv.DictWriter(trial_csv, fieldnames=list(trials[0]))
    writer.writeheader()
    writer.writerows(trials)
    atomic_write(output / "fault_inputs.jsonl", jsonl(records))
    atomic_write(output / "case_rows.json", (json.dumps(evidence, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    atomic_write(output / "summary.json", (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    atomic_write(output / "load_trials.csv", trial_csv.getvalue().encode("utf-8"))
    atomic_write(output / "report.md", _markdown(summary).encode("utf-8"))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(".thesis/formal/recovery"))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--child", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        folder, trace, fault = args.child
        _execute(Store(folder), _Journal(Path(trace)), "before_exit", fault=fault)
        raise RuntimeError("Fault injection point was not reached.")
    summary = run_study(args.out, args.repetitions)
    print(json.dumps({"summary": str(args.out / "summary.json"), "faults": len(summary["faults"]),
                      "load_trials": len(summary["load"]) * args.repetitions}, ensure_ascii=False))


if __name__ == "__main__":
    main()
