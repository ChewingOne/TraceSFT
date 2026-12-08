"""Evaluation reports, individual verdicts and attempt histories."""

import streamlit as st

from thesis_system.engine.execution import summarize
from thesis_system.engine.verification import create_verification, eligible_verification_source, is_verification
from thesis_system.storage.store import Store

from .components import download_json, evidence_cards as show_evidence, status_badge
from .design import render_empty_state, render_kpi_cards, render_panel_heading, render_text_card
from .labels import SERVICE_ERRORS, STATUS_NAMES, VERDICT_NAMES, run_label

DIMENSION_NAMES = {"accuracy": "答案准确性", "grounding": "资料支持性"}


def result_status(item: dict) -> str:
    if item["status"] != "completed" or item["result"] is None:
        return STATUS_NAMES[item["status"]]
    status = item["result"]["verdict"]["status"]
    return VERDICT_NAMES.get(status, status)


def show_results(store: Store) -> None:
    runs = {run["run_id"]: run for run in reversed(store.list_runs())}
    if not runs:
        render_empty_state("创建并执行评测任务后，可在这里查看逐样本结果与证据引用。")
        return

    with st.container(border=True):
        render_panel_heading("选择评测任务与汇总指标", "查看单次运行的判定分布、技术失败数并导出完整 JSON 报告。")
        picker_col, btn_col = st.columns([4, 1])
        run_id = picker_col.selectbox("评测任务", list(runs), format_func=lambda key: run_label(runs[key]), key="result_run")
        with btn_col:
            st.write("")
            st.button("刷新结果", icon=":material/refresh:", width="stretch")
        run = runs[run_id]
        provider = run["config"]["provider"]
        if provider in {"rules", "fixture-defect"}:
            st.caption("回答来源为系统联调用的受控基线。")
        else:
            st.caption(f"回答来自 `{run['config']['model_id']}`，切分为 `{run['config']['split']}`。")
        if (archive := run["config"].get("judge_archive")) and not is_verification(run["config"]):
            st.caption(
                f"E7 {archive['source_study']} · 实验当时的 API 回包 {archive['archived_judge_responses']} 条。"
                "用量与时延来自历史请求。本次导入新增生成和裁判调用均为 0。"
            )
        if eligible_verification_source(run):
            if st.button("提交差额核验", icon=":material/calculate:"):
                try:
                    verification = create_verification(store, run_id)
                    state = STATUS_NAMES[verification["status"]]
                    st.success(f"差额核验 {verification['run_id']} · {state}。排队任务可在「任务与运行」启动。")
                except SERVICE_ERRORS as exc:
                    st.error(str(exc))
        elif is_verification(run["config"]):
            stage = run["config"]["verification"]["stage_id"]
            source = run["config"]["evaluation_source_run_id"]
            st.caption(f"核验器 `{stage}` · 来源裁判 `{source}` · 本次新增生成和裁判调用均为 0")
        try:
            report = summarize(store, run_id)
        except SERVICE_ERRORS as exc:
            st.error(str(exc))
            return
        metrics = report["metrics"]
        render_kpi_cards(
            (
                ("总样本数", metrics["total"], f"通过 {metrics['pass']} 条", "blue"),
                ("未通过", metrics["fail"], "已识别的问题回答", "red"),
                ("待核验", metrics["unresolved"], "需进一步核查或弃判", "amber"),
                ("技术失败", metrics["technical_errors"], "生成或解析异常单独计入", "violet"),
            ),
            compact=True,
            aria_label="评测结果汇总",
        )
        download_json("下载评测报告", report, f"{run_id}.json")

    items = report["items"]
    if not items:
        render_empty_state("该任务暂时没有样本记录。")
        return
    statuses = list(dict.fromkeys(map(result_status, items)))
    state_filter, sample_picker = st.columns([1, 3])
    selection = state_filter.selectbox("结果状态", ["全部", *statuses])
    visible = {
        item["sample_id"]: item for item in items if selection in ("全部", result_status(item))
    }
    sample_id = sample_picker.selectbox(
        "评测样本", list(visible), format_func=lambda key: f"{key} · {result_status(visible[key])}", key="result_sample"
    )
    item = visible[sample_id]
    try:
        records = store.read_records(run["dataset_id"])
    except SERVICE_ERRORS as exc:
        st.error(str(exc))
        return
    sample = next(record for record in records if record["sample_id"] == sample_id)
    prompt, response = st.columns(2, gap="medium")
    with prompt, st.container(border=True):
        render_panel_heading("问题与原始资料", f"样本 ID · {sample_id}")
        render_text_card("问题", sample["question"])
        show_evidence(sample["context"])
    with response, st.container(border=True):
        render_panel_heading("模型回答与机器判定", "包含证据核验、差额复算详情及尝试历史。")
        _show_result(item)
        try:
            _show_attempts(store.list_attempts(run_id, sample_id))
        except SERVICE_ERRORS as exc:
            st.error(str(exc))


def _show_result(item):
    label = result_status(item)
    label_tone = {"通过": "positive", "未通过": "negative", "执行失败": "negative", "待核验": "warning"}
    status_badge(label, label_tone.get(label, "neutral"))
    if item["error"]:
        st.error(item["error"])
    result = item["result"]
    if result is None:
        return
    render_text_card("模型回答", result["response"], answer=True)
    verdict = result["verdict"]
    render_text_card("判定说明", verdict["reason"])
    verification = result.get("verification")
    if verification:
        _show_verification(verification)
    base_verdict = result.get("base_verdict") if verification else verdict
    for dimension, assessment in (base_verdict or {}).get("dimensions", {}).items():
        dim_label = DIMENSION_NAMES.get(dimension, dimension)
        if verification:
            dim_label = f"来源裁判 · {dim_label}"
        with st.expander(f"{dim_label} · {VERDICT_NAMES[assessment['status']]}"):
            st.write(assessment["reason"])
            show_evidence(assessment["evidence"])
    with st.expander("判定字段与运行指标"):
        st.json(verdict)
        st.write(f"执行次数 {item['attempts']}")
        st.json(result["provider_metrics"])
    if "judge_raw" in result:
        with st.expander("来源 Judge 原始输出" if verification else "Judge 原始输出"):
            st.code(result["judge_raw"], language=None)
            st.json(result["judge_metrics"])


def _show_verification(verification):
    with st.expander("差额核验证据", expanded=True):
        states = {**VERDICT_NAMES, "technical_error": "技术失败"}
        before = verification["base_state"]
        after = verification["state"]
        st.write(f"原判 **{states[before]}** → 核验后 **{states[after]}**")
        if not verification["triggered"]:
            st.caption("本题未触发差额复算。")
        trace = verification.get("trace") or {}
        if trace.get("evidence_id"):
            st.caption(f"引用 `{trace['evidence_id']}` · 表格第 {trace['tsv_row']} 行 · {trace['row_label']}")
            st.dataframe([
                {"年份": operand["year"], "列": operand["column"], "单元格原文": operand["cell"]}
                for operand in (trace["before"], trace["after"])
            ], hide_index=True, width="stretch")
        if "difference" in trace:
            scale = {"thousand": "千", "million": "百万", "billion": "十亿"}.get(trace["scale"], trace["scale"])
            st.info(f"复算差额：{trace['difference']} {scale}")
        with st.popover("核验字段与指纹"):
            st.json(verification)


def _show_attempts(report):
    with st.expander("执行尝试历史"):
        if report["legacy_attempts"]:
            st.caption(f"旧工作区有 {report['legacy_attempts']} 次执行未保存明细。")
        if not report["attempts"]:
            st.caption("尚无可查看的执行尝试。")
            return
        states = {**STATUS_NAMES, "interrupted": "已中断"}
        statuses = {"recorded": "已记录", "reused": "已有归档原答", "unknown": "未知",
                    "not_invoked": "未调用", "not_applicable": "不适用"}
        for attempt in report["attempts"]:
            st.markdown(f"**第 {attempt['attempt']} 次** · {states[attempt['status']]}")
            for key, label in (("generation", "生成"), ("judge", "裁判")):
                usage = attempt[key]
                calls = usage["known_calls"]
                st.caption(f"{label} · {statuses.get(usage['status'], usage['status'])} · 调用次数 {calls if calls is not None else '未知'}")
            if attempt["error"]:
                st.error(attempt["error"])
            st.json(attempt, expanded=False)
