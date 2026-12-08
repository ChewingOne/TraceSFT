"""Paired evaluation comparisons and export controls."""

import sqlite3

import streamlit as st

from thesis_system.engine.experiments import compare_pairs
from thesis_system.workbench.components import download_csv, download_json, status_badge
from thesis_system.workbench.design import (
    render_empty_state,
    render_kpi_cards,
    render_panel_heading,
    render_text_card,
)


STATES = {"pass": "通过", "fail": "未通过", "unresolved": "待核验", "technical_error": "技术失败", "incomplete": "未完成"}
HUMAN = {**STATES, None: "无标注"}
ERRORS = (ValueError, OSError, sqlite3.Error)


def _transition_chart(report):
    counts = {(row["base_state"], row["candidate_state"]): row["count"] for row in report["transitions"]}
    values = [
        {"基线": STATES[before], "对照": STATES[after], "样本": counts.get((before, after), 0)}
        for before in STATES for after in STATES
    ]
    order = list(STATES.values())
    white_threshold = max(1, max(counts.values(), default=1) / 2)
    spec = {
        "height": 236,
        "background": "#ffffff",
        "config": {
            "view": {"stroke": None},
            "axis": {"labelFontSize": 11, "labelColor": "#43537c", "titleColor": "#1e2f4d", "grid": False, "domain": False, "ticks": False},
        },
        "encoding": {
            "x": {"field": "对照", "type": "ordinal", "sort": order, "title": "对照判定", "axis": {"labelAngle": 0}},
            "y": {"field": "基线", "type": "ordinal", "sort": order, "title": "基线判定"},
        },
        "layer": [
            {
                "mark": {"type": "rect", "cornerRadius": 6, "stroke": "white", "strokeWidth": 2.5},
                "encoding": {
                    "color": {"field": "样本", "type": "quantitative", "scale": {"range": ["#eef2fc", "#2546d0"]}, "legend": None},
                    "tooltip": [{"field": field} for field in ("基线", "对照", "样本")],
                },
            },
            {
                "transform": [{"filter": "datum['样本'] > 0"}],
                "mark": {"type": "text", "fontWeight": 680, "fontSize": 13},
                "encoding": {
                    "text": {"field": "样本", "type": "quantitative"},
                    "color": {
                        "condition": {"test": f"datum['样本'] >= {white_threshold}", "value": "#ffffff"},
                        "value": "#334770",
                    },
                },
            },
        ],
    }
    st.vega_lite_chart(values, spec, width="stretch", theme=None)
    with st.expander("查看状态迁移明细"):
        non_zero = [row for row in values if row["样本"]]
        st.dataframe(non_zero, hide_index=True, width="stretch")


def _review_comparison(metrics):
    coverage = metrics["review"]
    st.caption(f"已复核 {coverage['covered']} / {metrics['total']} 条 · 标签冲突 {coverage['conflicts']} 条")
    if coverage["covered"] == 0:
        render_empty_state("保存人工复核记录后，可在此对比基线与对照评测方式的误放、误拦和一致率。")
        return
    rows = []
    for lane, label in (("base", "基线"), ("candidate", "对照")):
        scores = coverage[lane]
        agree = scores["agreement"]
        rows.append({
            "方式": label, "均有明确判定": scores["jointly_decided"],
            "一致率": "—" if agree is None else f"{agree:.1%}",
            "误放": scores["false_pass"], "误拦": scores["false_fail"],
            "人工已判、机器待定": scores["machine_undecided_on_reviewed"],
        })
    st.dataframe(rows, hide_index=True, width="stretch")


def _show_examples(report):
    examples = {row["sample_id"]: row for row in report["disagreement_examples"]}
    if not examples:
        return
    with st.container(border=True):
        render_panel_heading("差异样本逐题核查", f"共 {len(examples)} 道样本在基线与对照之间发生判定变化。")
        sample_id = st.selectbox("选择差异样本", examples, format_func=lambda key: f"{examples[key]['question'][:55]} · {key}")
        row = examples[sample_id]
        render_text_card("问题", row["question"])
        render_text_card("共同归档回答", row["response"], answer=True)
        base, candidate = st.columns(2, gap="medium")
        for box, lane, label in ((base, "base", "基线判定"), (candidate, "candidate", "对照判定")):
            with box, st.container(border=True):
                st.caption(label)
                state = row[lane]["state"]
                tone = "positive" if state == "pass" else "negative" if state in {"fail", "technical_error"} else "warning"
                status_badge(STATES[state], tone)
                render_text_card("判定理由", row[lane]["reason"] or "—")
                if verification := row[lane].get("verification"):
                    st.caption(f"来源判定 {STATES[verification['base_state']]} · {verification['stage_id']}")
                    if verification["trace"]:
                        st.json(verification["trace"], expanded=False)
        if row["review"]["conflict"]:
            st.warning("该样本的人工标注存在冲突。")
        elif row["review"]["status"] is not None:
            st.caption(f"人工复核结论：{HUMAN[row['review']['status']]}")


def _exports(report):
    left, right, _ = st.columns([1.2, 1.2, 3])
    with left:
        download_json("下载配对报告", report, "paired-evaluation.json")
    with right:
        rows = [{
            "sample_id": row["sample_id"], "input_hash": row["input_hash"], "response_hash": row["response_hash"],
            "question": row["question"], "response": row["response"], "baseline": row["base"]["state"],
            "candidate": row["candidate"]["state"], "human": row["review"]["status"], "review_conflict": row["review"]["conflict"],
        } for row in report["items"]]
        download_csv("下载逐题 CSV", rows, "paired-evaluation.csv")


def show_paired_experiment(store, run_label):
    runs = {run["run_id"]: run for run in reversed(store.list_runs()) if run["status"] in {"completed", "failed"}}
    if len(runs) < 2:
        render_empty_state("对已完成运行的归档回答提交复评后，即可在此建立同答配对实验。")
        return
    options = list(runs)
    default_base, default_candidate = _default_pair(runs, options)

    def format_run(key):
        return run_label(runs[key])

    col_base, col_candidate = st.columns(2, gap="medium")
    base = col_base.selectbox("基线运行", options, index=options.index(default_base), format_func=format_run, key="pair_base")
    alternatives = [key for key in options if key != base]
    index = alternatives.index(default_candidate) if default_candidate in alternatives else 0
    candidate = col_candidate.selectbox("对照运行", alternatives, index=index, format_func=format_run, key="pair_candidate")
    try:
        report = compare_pairs(store, base, candidate)
    except ERRORS as exc:
        st.warning(str(exc))
        return
    metrics = report["metrics"]
    change_ratio = f"{metrics['changed'] / metrics['total']:.1%}" if metrics["total"] else "—"
    render_kpi_cards(
        (
            ("配对样本", metrics["total"], "样本与原答逐条指纹对齐", "blue"),
            ("状态改变", metrics["changed"], f"变动比例 {change_ratio}", "amber"),
            ("有人工标注", metrics["review"]["covered"], f"冲突 {metrics['review']['conflicts']} 条", "green"),
            ("实现一致性", "相同" if report["alignment"]["same_implementation"] else "存在差异", "含归档差额核验" if report.get("verification_runs") else "基础评测实现", "violet"),
        ),
        compact=True,
        aria_label="配对实验统计",
    )
    with st.container(border=True):
        render_panel_heading("判定迁移矩阵", "纵轴为基线判定，横轴为对照判定，直观呈现同答迁移路径。")
        _transition_chart(report)
    with st.container(border=True):
        render_panel_heading("人工标注对照", "结合共同原答上的人工盲审记录，比较不同裁判的误放与误拦。")
        _review_comparison(metrics)
    _show_examples(report)
    with st.expander("用量与统计口径"):
        usage_rows = [{
            "方式": name,
            "归档生成 token": metrics[key]["generation_tokens"]["sum"],
            "有归档 Judge 输出的样本": metrics[key]["judge_outputs_archived"],
            "归档 Judge token": metrics[key]["judge_output_tokens"]["sum"],
            "复用归档回答": "是" if metrics[key]["generation_replayed"] else "否",
            **({"新增裁判调用": metrics[key].get("new_judge_calls")}
               if any("new_judge_calls" in metrics[lane] for lane in ("base_cost", "candidate_cost")) else {}),
        } for name, key in (("基线", "base_cost"), ("对照", "candidate_cost"))]
        st.dataframe(usage_rows, hide_index=True, width="stretch")
        for note in report["scope_notes"]:
            st.caption(note)
    _exports(report)


def _default_pair(runs, options):
    for candidate in runs.values():
        archive = candidate["config"].get("judge_archive", {})
        if not candidate["config"].get("verification") and archive.get("local_judge_run_id") in runs:
            return archive["local_judge_run_id"], candidate["run_id"]
    for candidate in runs.values():
        config = candidate["config"]
        verification_source = config.get("evaluation_source_run_id")
        if verification_source in runs:
            return verification_source, candidate["run_id"]
        source = config.get("prediction_run_id")
        if config.get("judge_mode") != "hybrid" or source not in runs:
            continue
        base = next((run["run_id"] for run in runs.values()
                     if run["config"].get("prediction_run_id") == source
                     and run["config"].get("judge_mode") == "rules"
                     and run["config"]["implementation_hash"] == config["implementation_hash"]), source)
        return base, candidate["run_id"]
    return options[1], options[0]
