"""Diagnosis evidence, repair plans and run comparisons."""

import streamlit as st

from thesis_system.engine.workflow import Workflow
from thesis_system.storage.store import Store

from .components import download_json, evidence_cards as show_evidence, status_badge
from .design import render_empty_state, render_kpi_cards, render_panel_heading, render_text_card
from .labels import SERVICE_ERRORS, dataset_label, run_label

STRATEGY_NAMES = {"diagnosis": "诊断证据优先", "general_quality": "常规质量扫描"}

DIAGNOSIS_NAMES = {"supported": "找到匹配证据", "insufficient_evidence": "证据不足"}

CANDIDATE_NAMES = {
    "matching_defect": "匹配的缺陷",
    "verified_other_defect": "其他已核验缺陷",
    "similar_correct": "相似且回答正确",
    "unsupported": "缺乏支持",
}


def show_diagnosis(store: Store, workflow: Workflow) -> None:
    runs = {
        row["run_id"]: row for row in store.list_runs()
        if workflow.can_diagnose(row)
    }
    references = {
        row["dataset_id"]: row for row in store.list_datasets() if row["role"] == "reference_qa"
    }
    with st.container(border=True):
        render_panel_heading("生成参考库诊断", "从已结束的非留出评测运行与参考问答库中检索并核验潜在缺陷线索。")
        if runs and references:
            with st.form("create_diagnosis", border=False):
                c1, c2, c3 = st.columns([2, 2, 1])
                run_id = c1.selectbox("评测运行", list(runs), format_func=lambda key: run_label(runs[key]))
                reference_id = c2.selectbox(
                    "参考问答库", list(references), format_func=lambda key: dataset_label(references[key])
                )
                top_k = c3.number_input("每题检索上限", min_value=1, max_value=100, value=8)
                st.caption("已结束的失败批次只使用已完成项，技术失败和未完成项另计。")
                if st.form_submit_button("生成诊断", type="primary"):
                    try:
                        created = workflow.create_diagnosis(run_id, reference_id, top_k=top_k)
                        st.session_state["diagnosis_picker"] = created["diagnosis_id"]
                        st.success(f"诊断 {created['diagnosis_id']} 已保存。")
                    except SERVICE_ERRORS as exc:
                        st.error(str(exc))
        else:
            render_empty_state("完成一次评测并登记参考问答库后，即可生成诊断记录。")

    try:
        diagnoses = {result["diagnosis_id"]: result for result in workflow.list_diagnoses()}
        if not diagnoses:
            return
        diagnosis_id = st.selectbox("已保存诊断", list(diagnoses), key="diagnosis_picker")
        diagnosis = workflow.get_diagnosis(diagnosis_id)
    except SERVICE_ERRORS as exc:
        st.error(str(exc))
        return

    with st.container(border=True):
        render_panel_heading("诊断报告与证据核验", f"评测 `{diagnosis['run_id']}` · 参考库 `{diagnosis['reference_id']}`")
        if diagnosis.get("scope_note"):
            st.info(diagnosis["scope_note"])
        if snapshot := diagnosis.get("input_snapshot"):
            metrics = diagnosis["metrics"]
            render_kpi_cards(
                (
                    ("纳入已完成项", f"{metrics['completed_items']}/{metrics['total_items']}", "实际参与诊断的样本", "blue"),
                    ("待分析发现", len(diagnosis["findings"]), "未通过或待核验条目", "amber"),
                    ("排除技术失败", metrics["excluded_technical_errors"], "不进入候选检索", "red"),
                    ("排除未完成", metrics["excluded_unfinished_items"], "等待恢复后再诊断", "violet"),
                ),
                compact=True,
                aria_label="诊断范围统计",
            )
            with st.expander("诊断输入指纹与排除样本"):
                st.json(snapshot)
        download_json("下载诊断报告", diagnosis, f"{diagnosis_id}.json")
        with st.expander("诊断统计明细"):
            st.json(diagnosis["metrics"])

        findings = diagnosis["findings"]
        if not findings:
            render_empty_state("本次诊断没有待分析的失败或待核验回答。")
            return
        labels = [
            f"{finding['evaluated_sample_id']} · {DIAGNOSIS_NAMES.get(finding['status'], finding['status'])}"
            for finding in findings
        ]
        index = st.selectbox("诊断样本", range(len(findings)), format_func=labels.__getitem__)
        finding = findings[index]
        tone = "positive" if finding["status"] == "supported" else "warning"
        status_badge(DIAGNOSIS_NAMES.get(finding["status"], finding["status"]), tone)
        st.caption(finding["limitation"])
        issue = finding.get("issue", {})
        if issue.get("reason"):
            render_text_card("原评测问题说明", issue["reason"])
        if issue.get("quote"):
            render_text_card("问题引用片段", issue["quote"])
        if issue.get("evidence"):
            with st.expander("评测问题的资料片段"):
                show_evidence(issue["evidence"])
        if not finding["candidates"]:
            render_empty_state("未检出可查看的参考问答候选。")
        for candidate in finding["candidates"]:
            status = CANDIDATE_NAMES.get(candidate["status"], candidate["status"])
            with st.expander(f"{status} · {candidate['sample_id']} · 检索分 {candidate['score']:.3f}"):
                render_text_card("参考问题", candidate["question"])
                render_text_card("参考回答", candidate["answer"], answer=True)
                with st.expander("候选核验判定 JSON"):
                    st.json(candidate["verdict"])
                if candidate.get("evidence"):
                    show_evidence(candidate["evidence"])


def show_repair(workflow: Workflow) -> None:
    with st.container(border=True):
        render_panel_heading("生成同预算修复方案", "基于同一诊断记录按不同排序策略分配审核预算。")
        try:
            diagnoses = workflow.list_diagnoses()
            if diagnoses:
                with st.form("create_repair", border=False):
                    c1, c2, c3 = st.columns([2, 1.5, 1])
                    diagnosis_id = c1.selectbox("诊断", [row["diagnosis_id"] for row in diagnoses])
                    strategy = c2.selectbox("选样策略", list(STRATEGY_NAMES), format_func=STRATEGY_NAMES.__getitem__)
                    budget = c3.number_input("复核预算（条）", min_value=1, max_value=5000, value=5)
                    if st.form_submit_button("生成修复方案", type="primary"):
                        result = workflow.create_repair(diagnosis_id, strategy, budget)
                        st.session_state["repair_picker"] = result["repair_id"]
                        st.success(f"修复方案 {result['repair_id']} 已保存。")
            else:
                render_empty_state("生成诊断记录后即可创建修复方案。")
        except SERVICE_ERRORS as exc:
            st.error(str(exc))

    try:
        repairs = {row["repair_id"]: row for row in workflow.list_repairs()}
        if not repairs:
            return
        repair_id = st.selectbox("已保存修复方案", list(repairs), key="repair_picker")
        repair = workflow.get_repair(repair_id)
    except SERVICE_ERRORS as exc:
        st.error(str(exc))
        return

    with st.container(border=True):
        render_panel_heading("修复建议与版本发布", f"来源版本 `{repair['parent_dataset_id']}` · {STRATEGY_NAMES[repair['strategy']]}")
        metrics = repair["metrics"]
        render_kpi_cards(
            (
                ("请求预算", metrics["requested_budget"], "计划审核上限", "blue"),
                ("共同有效预算", metrics["effective_budget"], "跨策略同预算基线", "violet"),
                ("实际审核", metrics["used_budget"], "消耗审核名额", "amber"),
                ("通过核验补丁", len(repair["patches"]), "可原子发布至子版本", "green"),
            ),
            compact=True,
            aria_label="修复预算统计",
        )
        if repair["status"] == "planned" and repair["patches"]:
            if st.button("提交参考库新版本", type="primary", key=f"commit_{repair_id}", icon=":material/publish:"):
                try:
                    repair = workflow.commit_repair(repair_id)
                except SERVICE_ERRORS as exc:
                    st.error(str(exc))
        if repair.get("child_dataset_id"):
            st.success(f"已原子提交子版本 `{repair['child_dataset_id']}`。")
        download_json("下载修复记录", repair, f"{repair_id}.json")
        with st.expander("预算与核验统计"):
            st.json(metrics)
        if not repair["patches"]:
            render_empty_state("所选记录没有通过核验的修复建议。")
        for patch in repair["patches"]:
            with st.expander(f"补丁建议 · {patch['sample_id']}"):
                before, after = st.columns(2, gap="medium")
                with before:
                    render_text_card("原回答", patch["before"])
                with after:
                    render_text_card("建议回答", patch["after"], answer=True)
                if patch.get("evidence"):
                    show_evidence(patch["evidence"])


def show_comparison(store: Store, workflow: Workflow) -> None:
    runs = {row["run_id"]: row for row in store.list_runs() if row["status"] in {"completed", "failed"}}
    with st.container(border=True):
        render_panel_heading("多运行汇总对照", "并列比较多次评测的覆盖率、技术失败及三类判定计数。")
        if len(runs) < 2:
            render_empty_state("完成至少两次评测运行后，可在此对比不同配置的结果覆盖。")
            return
        selected = st.multiselect("评测运行", list(runs), format_func=lambda key: run_label(runs[key]))
        if len(selected) < 2:
            st.caption("请至少选择两项评测运行。")
            return
        try:
            comparison = workflow.compare(selected)
        except SERVICE_ERRORS as exc:
            st.error(str(exc))
            return
        if comparison["matched_inputs"]:
            st.caption(comparison["note"])
        else:
            st.warning(comparison["note"])
        st.dataframe([
            {
                "运行": run_label(summary["run"]),
                "样本": summary["metrics"]["total"],
                "完成": summary["metrics"]["execution_completed"],
                "技术失败": summary["metrics"]["technical_errors"],
                "通过": summary["metrics"]["pass"],
                "未通过": summary["metrics"]["fail"],
                "待核验": summary["metrics"]["unresolved"],
            }
            for summary in comparison["runs"]
        ], hide_index=True, width="stretch")
        download_json("下载对比报告", comparison, "run-comparison.json")
