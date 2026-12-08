"""Blinded review workspace and audited agreement reports."""

import sqlite3

import streamlit as st

from thesis_system.engine.review import ReviewService
from thesis_system.workbench.components import download_csv, download_json, evidence_cards, status_badge
from thesis_system.workbench.design import (
    format_timestamp,
    render_empty_state,
    render_kpi_cards,
    render_panel_heading,
    render_text_card,
)


LABELS = {"pass": "通过", "fail": "未通过", "unresolved": "资料不足"}
MACHINE = {**LABELS, "technical_error": "技术失败", None: "无判定"}
OUTCOMES = {
    "agreement": "判定一致", "false_pass": "机器误放", "false_fail": "机器误拦",
    "not_jointly_decided": "至少一方未判定", "unreviewed": "待复核", "ineligible": "无已保存回答",
}
ERRORS = (ValueError, OSError, sqlite3.Error)


def _summary(metrics):
    eligible = metrics["eligible_responses"]
    reviewed = metrics["reviewed_samples"]
    pending = eligible - reviewed
    ratio = f"{reviewed / eligible:.0%}" if eligible else "—"
    render_kpi_cards(
        (
            ("可复核回答", eligible, "已归档回答均绑定输入指纹", "blue"),
            ("已复核", reviewed, f"完成进度 {ratio}", "green"),
            ("待复核", pending, "盲审区默认隐藏机器判定", "amber"),
            ("双方明确判定", metrics["joint_decided"], "一致性统计有效分母", "violet"),
        ),
        compact=True,
        aria_label="人工复核统计",
    )


def _annotation(store, service, run, data):
    eligible = [row for row in data["items"] if row["eligible"]]
    if not eligible:
        render_empty_state("此运行没有已保存的模型回答可供复核。")
        return
    names = {"pending": "待复核", "reviewed": "已复核", "all": "全部"}
    queue, selection = st.columns([1.2, 2.4])
    mode = queue.radio("复核队列", names, horizontal=True, format_func=names.__getitem__, key="manual_queue")
    visible = {
        row["sample_id"]: row for row in eligible
        if mode == "all" or (row["review"] is None) == (mode == "pending")
    }
    if not visible:
        render_empty_state("当前队列没有待显示样本，可切换至「已复核」或「全部」。")
        return
    try:
        records = {record["sample_id"]: record for record in store.read_records(run["dataset_id"])}
        predictions = {item["sample_id"]: item for item in store.list_items(run["run_id"])}
    except ERRORS as exc:
        st.error(str(exc))
        return
    sample_id = selection.selectbox(
        "选择样本", visible, key=f"manual_sample_{run['run_id']}",
        format_func=lambda key: f"{records[key]['question'][:56]} · {key}",
    )
    sample, latest = records[sample_id], visible[sample_id]["review"]
    response_hash = visible[sample_id]["response_hash"]
    result = predictions[sample_id]["result"]
    answer, material = st.columns([1, 1], gap="medium")
    with answer, st.container(border=True):
        render_panel_heading("问题与待复核回答", f"样本 ID · {sample_id}")
        render_text_card("问题", sample["question"])
        render_text_card("待复核回答", result["response"], answer=True)
        if result.get("provider_metrics", {}).get("finish_reason") == "length":
            status_badge("生成达到长度上限", "warning")
        if latest is not None:
            st.caption(f"最近复核结论：{LABELS[latest['status']]} · 复核者 {latest['reviewer']}")
    with material, st.container(height=580, border=True):
        render_panel_heading("原始资料依据", "对照原始表格与段落核验回答准确性与引文支持。")
        evidence_cards(sample["context"])

    with answer, st.form(f"manual_review_{run['run_id']}_{sample_id}_{response_hash[:12]}"):
        render_panel_heading("填写独立盲审结论", "结论与来源指纹一起持久化保存，支持多次修订留痕。")
        decision, operator = st.columns([2, 1])
        status = decision.radio("人工判定", LABELS, index=None, horizontal=True, format_func=LABELS.__getitem__)
        reviewer = operator.text_input("复核者", value="local", max_chars=80)
        reason = st.text_area("理由与证据", placeholder="说明结论，并写明支持该结论的资料或判断限制。", max_chars=3000)
        if st.form_submit_button("保存复核", type="primary"):
            try:
                service.save_review(run["run_id"], sample_id, status, reason, reviewer, expected_response_hash=response_hash)
            except ERRORS as exc:
                st.error(str(exc))
            else:
                st.toast("复核已保存。", icon=":material/check:")
                st.rerun()
    if latest:
        with st.expander("查看复核修订历史"):
            for record in reversed(service.history(run["run_id"], sample_id)):
                st.caption(f"{format_timestamp(record['created_at'])} UTC · {record['reviewer']} · {LABELS[record['status']]}")
                render_text_card(None, record["reason"])


def _agreement(data):
    metrics = data["metrics"]
    agreement = metrics["agreement_rate"]
    render_kpi_cards(
        (
            ("双方均已判定", metrics["joint_decided"], "一致率计算分母", "blue"),
            ("人机一致率", "—" if agreement is None else f"{agreement:.1%}", "仅统计明确通过/未通过样本", "green"),
            ("机器误放", metrics["false_pass"], "人工判未通过、机器放行", "red"),
            ("机器误拦", metrics["false_fail"], "人工判通过、机器拦截", "amber"),
        ),
        compact=True,
        aria_label="人机一致性统计",
    )
    st.caption("一致率以机器和人工都给出通过或未通过的样本为分母。技术失败与资料不足单列。")
    reviewed = [row for row in data["items"] if row["review"]]
    table = [{
        "样本": row["sample_id"], "机器": MACHINE[row["machine_status"]], "人工": LABELS[row["human_status"]],
        "对照": OUTCOMES[row["outcome"]], "理由": row["review"]["reason"], "复核者": row["review"]["reviewer"],
    } for row in reviewed]
    if table:
        st.dataframe(table, hide_index=True, width="stretch")
    else:
        render_empty_state("保存人工复核记录后，这里将展示逐条人机判定对照表。")
    json_column, csv_column, _ = st.columns([1.2, 1.2, 3])
    with json_column:
        download_json("下载复核报告", data, f"{data['run_id']}-review.json")
    with csv_column:
        download_csv("下载标注 CSV", [{
            "run_id": row["review"]["run_id"], "sample_id": row["sample_id"], "input_hash": row["input_hash"],
            "response_hash": row["response_hash"], "human_status": row["human_status"],
            "machine_status": row["machine_status"], "reason": row["review"]["reason"],
            "reviewer": row["review"]["reviewer"], "created_at": row["review"]["created_at"],
        } for row in reviewed], f"{data['run_id']}-review.csv")


def show_manual_review(store, run_label):
    runs = {run["run_id"]: run for run in reversed(store.list_runs()) if run["status"] in {"completed", "failed"}}
    if not runs:
        render_empty_state("评测运行结束后，可在此开展盲审人工复核。")
        return
    run_id = st.selectbox("评测运行", runs, format_func=lambda key: run_label(runs[key]), key="manual_run")
    try:
        service = ReviewService(store)
        data = service.compare(run_id)
    except ERRORS as exc:
        st.error(str(exc))
        return
    _summary(data["metrics"])
    annotation, agreement = st.tabs(["盲审标注", "一致性与导出"])
    with annotation:
        st.caption("标注区只显示问题、资料和原回答。机器判定见「一致性与导出」页签。")
        _annotation(store, service, runs[run_id], data)
    with agreement:
        _agreement(data)
