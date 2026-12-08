"""Replay the thesis demonstration from a new, isolated workbench directory."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

from thesis_system.contracts import require_disjoint
from thesis_system.diagnosis import make_reference_fixture
from thesis_system.execution import run_worker, summarize
from thesis_system.experiments import compare_pairs
from thesis_system.finance import generate_demo
from thesis_system.review import ReviewService
from thesis_system.store import Store, atomic_write, jsonl
from thesis_system.tatqa import build_fixture, fetch_source, score_predictions
from thesis_system.workflow import Workflow


SOURCE = Path(".thesis/public/private_oracle/upstream.json")


def _exercise_web(state, run_id):
    from streamlit.testing.v1 import AppTest

    path = Path(__file__).resolve().parents[1] / "web.py"
    pages = ("总览", "数据与版本", "任务与运行", "评测结果", "诊断证据", "修复与对比", "人工复核")
    with patch.object(sys, "argv", ["web.py", "--state-dir", str(state)]):
        app = AppTest.from_file(str(path), default_timeout=15).run()
        for title in pages:
            app.sidebar.radio[0].set_value(title).run()
            if app.exception:
                raise RuntimeError(f"复现页面出错：{title}")
        app.selectbox(key="manual_run").set_value(run_id).run()
        next(widget for widget in app.radio if widget.label == "人工判定").set_value("fail")
        next(widget for widget in app.text_input if widget.label == "复核者").set_value("demo-rehearsal")
        app.text_area[0].set_value("这是在隔离态录入的演示复核，用于检验提交、持久化和导出。")
        next(button for button in app.button if button.label == "保存复核").click()
        app.run()
        if app.exception:
            raise RuntimeError("复现工作台未成功保存演示复核。")
    return list(pages)


def run_rehearsal(output, data):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("干净工作区复现需要一个新的输出目录。")
    public = build_fixture(data)
    controlled = generate_demo()["eval"]
    references = make_reference_fixture()
    require_disjoint(public["eval"], public["reference"])
    require_disjoint(controlled, references)
    store = Store(output / "state")
    public_id = store.register_bytes(jsonl(public["eval"]), "eval_input")["dataset_id"]
    public_ref = store.register_bytes(jsonl(public["reference"]), "reference_qa")["dataset_id"]
    ctrl_id = store.register_bytes(jsonl(controlled), "eval_input")["dataset_id"]
    ctrl_ref = store.register_bytes(jsonl(references), "reference_qa")["dataset_id"]
    original = store.create_run(public_id, {"provider": "mlx-smoke", "split": "transfer", "judge_mode": "rules", "max_tokens": 384})
    bad = store.create_run(ctrl_id, {"provider": "fixture-defect", "split": "tune"})
    run_worker(store)
    public_report = summarize(store, original["run_id"])
    if public_report["metrics"]["archived_responses"] != 10:
        raise ValueError("公开问答复现未归档完整回答。")
    rules = store.create_replay(original["run_id"], "rules")
    hybrid = store.create_replay(original["run_id"], "hybrid")
    run_worker(store)
    paired = compare_pairs(store, rules["run_id"], hybrid["run_id"])
    if not paired["alignment"]["same_implementation"] or paired["metrics"]["total"] != 10:
        raise ValueError("复现时未对齐同一实现和原回答。")
    pages = _exercise_web(store.root, original["run_id"])
    saved = ReviewService(Store(store.root)).list_reviews(original["run_id"])
    if len(saved) != 1 or saved[0]["reviewer"] != "demo-rehearsal":
        raise ValueError("未回查到隔离工作区的演示复核。")
    paired_after_review = compare_pairs(store, rules["run_id"], hybrid["run_id"])
    if paired_after_review["metrics"]["review"]["covered"] != 1:
        raise ValueError("复现的配对报告未关联共同来源上的复核。")

    workflow = Workflow(store)
    public_diag = workflow.create_diagnosis(original["run_id"], public_ref, top_k=5)
    diagnosis = workflow.create_diagnosis(bad["run_id"], ctrl_ref, top_k=5)
    parent = store.get_dataset(ctrl_ref)["snapshot_hash"]
    plan = workflow.create_repair(diagnosis["diagnosis_id"], "diagnosis", 5)
    repair = workflow.commit_repair(plan["repair_id"])
    child = store.get_dataset(repair["child_dataset_id"])
    if child["parents"] != [ctrl_ref] or store.get_dataset(ctrl_ref)["snapshot_hash"] != parent:
        raise ValueError("复现修复的父子谱系不一致。")
    summary = {
        "started_from_empty_workspace": True, "runtime_roles": ["eval_input", "reference_qa"],
        "public_attribution": public["attribution"], "public_run_id": original["run_id"],
        "public_numeric_metrics": score_predictions(public_report, public["oracle"])["metrics"],
        "paired_answers": paired["metrics"]["total"], "same_implementation": paired["alignment"]["same_implementation"],
        "web_pages_tested": pages, "review_rehearsal_count": len(saved), "review_kind": "simulation_in_isolated_workspace",
        "public_diagnosis": public_diag["metrics"], "controlled_diagnosis": diagnosis["metrics"],
        "repair": repair["metrics"], "parent_version": ctrl_ref, "child_version": child["dataset_id"],
        "parent_snapshot_unchanged": True, "model_training": "paused",
    }
    atomic_write(output / "summary.json", (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(".thesis/formal/reproduction"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    raw = args.source.read_bytes() if args.source.exists() else fetch_source()
    print(json.dumps(run_rehearsal(args.out, raw), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
