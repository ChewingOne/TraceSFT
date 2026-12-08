"""Experiment submission, monitoring, and assistant controls for the SFT workbench."""

from html import escape
import json
import os
import sqlite3
import subprocess
import sys
from shlex import join

import streamlit as st

from thesis_system import PROJECT_ROOT
from thesis_system.sft import assistant as sft_assistant
from thesis_system.sft import data as sft_data
from thesis_system.sft.experiments import ExperimentService
from thesis_system.workbench.components import download_json, status_badge
from thesis_system.workbench.design import (
    format_timestamp,
    render_empty_state,
    render_kpi_cards,
    render_panel_heading,
    status_chip,
)
from thesis_system.workbench.i18n import is_en, t, translate_scenario


ERRORS = (ValueError, OSError, RuntimeError, sqlite3.Error)
GROUP_NAMES = {"base": "基座", "original": "原始 SFT", "general_quality": "常规修复", "diagnosis": "诊断优先"}
GROUP_NAMES_EN = {"base": "Base", "original": "Original SFT", "general_quality": "Static Repair", "diagnosis": "Diagnosis Repair"}
SPLIT_NAMES = {"feedback": "开发集", "model_test": "最终测试集", "dev": "开发集", "test": "最终测试集"}
SPLIT_NAMES_EN = {"feedback": "Dev (feedback)", "model_test": "Holdout (model_test)", "dev": "Dev", "test": "Holdout"}
ACTION_NAMES = {
    "autodl": "AutoDL 运行", "score": "评测评分", "diagnose": "训练数据诊断", "plan_repair": "修复计划",
    "publish_repair": "发布修复", "select": "锁定模型", "compare": "模型对照", "bundle": "导出训练包",
    "assistant_review": "自动 AI 摘要",
}
ACTION_NAMES_EN = {
    "autodl": "Cloud GPU Run", "score": "Score Archive", "diagnose": "Diagnose Training",
    "plan_repair": "Plan Repair", "publish_repair": "Publish Snapshot", "select": "Lock Models",
    "compare": "Paired Comparison", "bundle": "Export Bundle", "assistant_review": "Auto AI Summary",
}
ARTIFACT_NAMES = {
    "bundle": "冻结训练包", "archive": "运行归档", "first_step": "首步回执", "score": "评分报告",
    "diagnosis": "诊断报告", "repair_plan": "修复计划", "publication": "修复发布", "selection": "模型锁定记录",
    "comparison": "模型对照报告",
}
ARTIFACT_NAMES_EN = {
    "bundle": "Frozen Bundle", "archive": "Run Archive", "first_step": "First-Step Receipt",
    "score": "Score Report", "diagnosis": "Diagnosis Report", "repair_plan": "Repair Plan",
    "publication": "Child Publication", "selection": "Model Lock", "comparison": "Comparison Report",
}
PHASE_NAMES = {
    "prepared": "配置核验", "creating": "实例创建", "powering_on": "开机", "booting": "开机检查",
    "verified": "硬件核验", "bootstrapping": "配置依赖", "training": "训练或生成", "collecting": "下载产物",
    "archived": "归档完成", "shutting_down": "确认关机", "first_step_stopped": "首步完成并关机",
    "completed": "完成", "scoring": "评测评分", "bundle": "导出训练包", "score": "评测评分",
    "diagnose": "训练数据诊断", "plan_repair": "修复计划", "publish_repair": "发布修复",
    "select": "锁定模型", "compare": "模型对照",
}
PHASE_NAMES_EN = {
    "prepared": "Config Verified", "creating": "Creating Instance", "powering_on": "Powering On",
    "booting": "Boot Check", "verified": "Hardware Verified", "bootstrapping": "Bootstrapping",
    "training": "Training / Inference", "collecting": "Collecting Artifacts", "archived": "Archived",
    "shutting_down": "Shutdown Check", "first_step_stopped": "First-Step Stopped",
    "completed": "Completed", "scoring": "Scoring", "bundle": "Export Bundle", "score": "Scoring",
    "diagnose": "Diagnosis", "plan_repair": "Repair Plan", "publish_repair": "Publish Snapshot",
    "select": "Model Lock", "compare": "Paired Compare",
}
ALERT_NAMES = {
    "budget_near_limit": "开机预算接近上限",
    "telemetry_unavailable": "远端遥测暂不可用",
    "no_recent_optimizer_step": "长时间未观测到新优化器步",
    "awaiting_first_optimizer_step": "尚未观测到首个优化器步",
    "shutdown_unconfirmed": "关机状态待确认",
}
ALERT_NAMES_EN = {
    "budget_near_limit": "Runtime budget near limit",
    "telemetry_unavailable": "Remote telemetry temporarily unavailable",
    "no_recent_optimizer_step": "No recent optimizer step observed",
    "awaiting_first_optimizer_step": "Awaiting first optimizer step",
    "shutdown_unconfirmed": "Instance shutdown unconfirmed",
}
LOCAL_ACTIONS = ("bundle", "score", "diagnose", "plan_repair", "publish_repair", "select", "compare")
STATUS_NAMES = {
    "queued": ("排队中", "warning"), "running": ("运行中", "active"), "completed": ("已完成", "positive"),
    "failed": ("失败", "negative"), "draft": ("草案", "neutral"), "ready": ("协议已绑定", "active"),
}
STATUS_NAMES_EN = {
    "queued": ("Queued", "warning"), "running": ("Running", "active"), "completed": ("Completed", "positive"),
    "failed": ("Failed", "negative"), "draft": ("Draft", "neutral"), "ready": ("Protocol Bound", "active"),
}
STATUS_CHIP_KINDS = {
    "queued": "waiting", "running": "active", "completed": "good", "failed": "bad",
    "draft": "neutral", "ready": "active",
}
ASSISTANT_MODES = {
    "auto": "自动判断", "plan": "规划实验", "status": "检查运行", "results": "解释评测",
    "diagnosis": "分析错误", "repair": "建议修复",
}
ASSISTANT_MODES_EN = {
    "auto": "Auto Detect", "plan": "Plan Experiment", "status": "Inspect Status",
    "results": "Explain Results", "diagnosis": "Diagnose Errors", "repair": "Suggest Repairs",
}
EVENT_NAMES = {
    "created": ("实验创建", "active"),
    "protocol_bound": ("协议绑定", "good"),
    "assistant_setting": ("助手设置更新", "neutral"),
    "job_queued": ("任务提交", "waiting"),
    "job_requeued": ("任务重试", "waiting"),
    "job_started": ("任务开始", "active"),
    "job_resumed": ("任务接回", "active"),
    "job_completed": ("任务完成", "good"),
    "job_failed": ("任务失败", "bad"),
    "job_progress": ("进度更新", "neutral"),
    "assistant_response": ("助手回答", "active"),
}
EVENT_NAMES_EN = {
    "created": ("Experiment Created", "active"),
    "protocol_bound": ("Protocol Bound", "good"),
    "assistant_setting": ("Assistant Setting", "neutral"),
    "job_queued": ("Job Queued", "waiting"),
    "job_requeued": ("Job Requeued", "waiting"),
    "job_started": ("Job Started", "active"),
    "job_resumed": ("Job Resumed", "active"),
    "job_completed": ("Job Completed", "good"),
    "job_failed": ("Job Failed", "bad"),
    "job_progress": ("Progress Update", "neutral"),
    "assistant_response": ("Assistant Reply", "active"),
}
_KNOWN_TITLES_EN = {
    "TAT-QA 受控缺陷注入正式四组对照实验": "TAT-QA Controlled Defect Injection 4-Arm SFT Study",
}
_KNOWN_OBJECTIVES_EN = {
    "在 256/80/100 严格上下文隔离切分与 20.31% 盲化材料驱动缺陷下，比较 base、original、general_quality 与 diagnosis 四组在 Qwen3-4B 48 步 QLoRA 与同预算 B=32 审核下的开发及留出表现。": (
        "Compare Base, Original SFT, Static Repair (general_quality), and Diagnosis Repair on Qwen3-4B "
        "(48-step QLoRA) under a 256/80/100 isolated TAT-QA split with 20.31% blind material-grounded defects "
        "and a fixed B=32 audit budget."
    ),
}
PICKER_KEY = "sft_experiment_picker"
PENDING_PICKER_KEY = "sft_experiment_pending_picker"
NOTICES_KEY = "sft_experiment_submitted"


def _group_names():
    return GROUP_NAMES_EN if is_en() else GROUP_NAMES


def _split_names():
    return SPLIT_NAMES_EN if is_en() else SPLIT_NAMES


def _action_names():
    return ACTION_NAMES_EN if is_en() else ACTION_NAMES


def _artifact_names():
    return ARTIFACT_NAMES_EN if is_en() else ARTIFACT_NAMES


def _phase_names():
    return PHASE_NAMES_EN if is_en() else PHASE_NAMES


def _alert_names():
    return ALERT_NAMES_EN if is_en() else ALERT_NAMES


def _status_names():
    return STATUS_NAMES_EN if is_en() else STATUS_NAMES


def _assistant_modes():
    return ASSISTANT_MODES_EN if is_en() else ASSISTANT_MODES


def _event_names():
    return EVENT_NAMES_EN if is_en() else EVENT_NAMES


def _display_title(title):
    return _KNOWN_TITLES_EN.get(title, title) if is_en() else title


def _display_objective(objective):
    return _KNOWN_OBJECTIVES_EN.get(objective, objective) if is_en() else objective


def _render_experiment_settings(service, experiment, protocols):
    with st.expander(t("实验设置与协议绑定", "Experiment Settings & Protocol Binding"), icon=":material/tune:"):
        left, right = st.columns(2, gap="medium")
        with left:
            st.caption(t("完整实验 ID", "Full Experiment ID"))
            st.code(experiment["experiment_id"], language=None)
            _show_protocol_binding(service, experiment, protocols)
        with right:
            _show_assistant_settings(service, experiment)


def _build_stage_stepper(experiment):
    artifacts = experiment["artifacts"]
    kinds = {item["kind"] for item in artifacts}
    bundles = [item for item in artifacts if item["kind"] == "bundle"]
    dev_scores = [item for item in artifacts if item["kind"] == "score" and item.get("split") == "feedback"]
    publications = [item for item in artifacts if item["kind"] == "publication"]
    test_comparisons = [item for item in artifacts if item["kind"] == "comparison" and item.get("split") == "model_test"]
    has_protocol = bool(experiment.get("protocol_id"))

    steps = [
        (
            t("协议冻结", "Protocol Freeze"),
            has_protocol,
            t("已绑定冻结协议" if has_protocol else "等待绑定协议",
              "Frozen protocol bound" if has_protocol else "Awaiting protocol"),
        ),
        (
            t("训练包导出", "Bundle Export"),
            bool(bundles),
            t(f"已导出 {len(bundles)} 份" if bundles else "未导出训练包",
              f"{len(bundles)} bundles exported" if bundles else "No bundles yet"),
        ),
        (
            t("训练与开发评测", "Train & Dev Eval"),
            bool({"archive", "first_step"} & kinds) or bool(dev_scores),
            t(
                f"开发评分 {len(dev_scores)} 份" if dev_scores else ("已有训练归档" if {"archive", "first_step"} & kinds else "待运行/评分"),
                f"{len(dev_scores)} dev reports" if dev_scores else ("Training archived" if {"archive", "first_step"} & kinds else "Pending run/eval"),
            ),
        ),
        (
            t("诊断与修复", "Diagnose & Repair"),
            bool(publications) or "diagnosis" in kinds,
            t(
                f"已发布 {len(publications)} 份子版本" if publications else ("已完成诊断" if "diagnosis" in kinds else "待诊断修订"),
                f"{len(publications)} child snapshots" if publications else ("Diagnosis ready" if "diagnosis" in kinds else "Pending repair"),
            ),
        ),
        (
            t("开发集锁模", "Dev Model Lock"),
            "selection" in kinds,
            t("四组身份已锁定" if "selection" in kinds else "待锁定模型",
              "4-arm lock verified" if "selection" in kinds else "Pending lock"),
        ),
        (
            t("留出对照", "Holdout Compare"),
            bool(test_comparisons),
            t("已完成四组配对" if test_comparisons else "待最终留出评测",
              "Paired holdout done" if test_comparisons else "Pending holdout"),
        ),
    ]

    first_pending = next((idx for idx, (_, done, _) in enumerate(steps) if not done), None)
    items = []
    for idx, (label, done, detail) in enumerate(steps, start=1):
        if done:
            cls, badge_text = "wb-step wb-step--done", t("已完成", "Done")
            marker = "✓"
        elif first_pending == idx - 1:
            cls, badge_text = "wb-step wb-step--active", t("当前阶段", "Active")
            marker = str(idx)
        else:
            cls, badge_text = "wb-step", t("待推进", "Pending")
            marker = str(idx)
        items.append(
            f'<div class="{cls}">'
            f'<div class="wb-step-head"><span class="wb-step-num">{marker}</span>'
            f'<span class="wb-step-state">{escape(badge_text)}</span></div>'
            f'<div class="wb-step-label">{escape(label)}</div>'
            f'<div class="wb-step-detail">{escape(detail)}</div>'
            '</div>'
        )
    return f'<div class="wb-stepper" aria-label="{escape(t("实验阶段进度", "Experiment Stage Progress"))}">{"".join(items)}</div>'


def _show_experiment_overview_and_settings(service, experiment, protocols):
    exp_id = experiment["experiment_id"]
    state = experiment.get("status") or "draft"
    label, _ = _status_names().get(state, (state, "neutral"))
    chip_label = t(f"最近任务{label}", f"Latest Job {label}") if state in {"completed", "failed"} else label
    chip_kind = STATUS_CHIP_KINDS.get(state, "neutral")
    protocol_id = experiment.get("protocol_id")
    protocol_info = protocols.get(protocol_id) if protocol_id else None
    protocol_desc = (
        f"{translate_scenario(protocol_info['scenario'])} ({protocol_id[:14]}…)" if protocol_info
        else f"{protocol_id[:16]}…" if protocol_id
        else t("尚未绑定协议", "No protocol bound")
    )
    auto_text = (
        t("自动 AI 摘要：开启", "Auto AI Summary: On")
        if experiment.get("auto_assistant")
        else t("自动 AI 摘要：关闭", "Auto AI Summary: Off")
    )

    stepper_html = _build_stage_stepper(experiment)
    st.html(
        '<div class="wb-exp-card">'
        '<div class="wb-exp-top">'
        f'<h2 class="wb-exp-title">{escape(_display_title(experiment["title"]))}</h2>'
        f'{status_chip(chip_label, chip_kind)}'
        '</div>'
        f'<p class="wb-exp-objective">{escape(_display_objective(experiment["objective"]))}</p>'
        '<div class="wb-exp-meta">'
        f'<span class="wb-exp-meta-item">{escape(t("实验 ID", "Experiment ID"))} <code>{escape(exp_id[:20])}</code></span>'
        f'<span class="wb-exp-meta-item">{escape(t("冻结协议", "Frozen Protocol"))} <code>{escape(protocol_desc)}</code></span>'
        f'<span class="wb-exp-meta-item">{escape(t("创建于", "Created"))} {escape(format_timestamp(experiment.get("created_at")))} UTC</span>'
        f'<span class="wb-exp-meta-item">{escape(auto_text)}</span>'
        '</div>'
        f'{stepper_html}'
        '</div>'
    )

    jobs = experiment["jobs"]
    op_jobs = [job for job in jobs if job["action"] != "assistant_review"]
    completed_jobs = sum(1 for job in op_jobs if job["status"] == "completed")
    running_jobs = sum(1 for job in op_jobs if job["status"] in {"running", "queued"})
    failed_jobs = sum(1 for job in op_jobs if job["status"] == "failed")
    artifacts = experiment["artifacts"]
    messages = experiment["assistant_messages"]
    render_kpi_cards(
        (
            (
                t("业务作业", "Workflow Jobs"),
                len(op_jobs),
                t(f"{completed_jobs} 已完成 · {running_jobs} 进行/排队 · {failed_jobs} 失败",
                  f"{completed_jobs} done · {running_jobs} active/queued · {failed_jobs} failed"),
                "blue",
            ),
            (
                t("归档产物", "Verified Artifacts"),
                len(artifacts),
                t(f"覆盖 {len({item['kind'] for item in artifacts})} 类阶段证据",
                  f"{len({item['kind'] for item in artifacts})} provenance artifact types"),
                "green",
            ),
            (
                t("活动事件", "Audit Events"),
                len(experiment["events"]),
                t("全生命周期持久化记录", "Immutable lifecycle event log"),
                "violet",
            ),
            (
                t("助手交流", "Assistant Audits"),
                len(messages),
                t("引用当前实验结构化证据", "Evidence-cited read-only advice"),
                "amber",
            ),
        ),
        compact=True,
        aria_label=t("当前实验统计", "Experiment Summary Metrics"),
    )
    _render_experiment_settings(service, experiment, protocols)


def show_experiment_workbench(store):
    service = ExperimentService(store)
    try:
        experiments = {entry["experiment_id"]: entry for entry in service.list_experiments()}
        protocols = {entry["protocol_id"]: entry for entry in sft_data.list_protocols(store)}
    except ERRORS as exc:
        st.error(str(exc))
        return

    if pending := st.session_state.pop(PENDING_PICKER_KEY, None):
        if pending in experiments:
            st.session_state[PICKER_KEY] = pending

    if experiments:
        picker_col, stat_col = st.columns([3.2, 1.2], gap="medium")
        with picker_col:
            selected = st.selectbox(
                t("选择实验", "Select Experiment"), experiments, key=PICKER_KEY,
                format_func=lambda item: f"{_display_title(experiments[item]['title'])} · {item[:18]}",
            )
        with stat_col:
            st.caption(t("本地实验库", "Local Lineage Store"))
            st.caption(t(
                f"共 {len(experiments)} 项实验 · {len(protocols)} 份冻结协议",
                f"{len(experiments)} experiments · {len(protocols)} frozen protocols",
            ))

    with st.expander(t("新建实验", "New Experiment"), expanded=not experiments, icon=":material/add_circle:"):
        _show_create(service, protocols)
    if not experiments:
        return

    try:
        experiment = service.get_experiment(selected)
    except ERRORS as exc:
        st.error(str(exc))
        return

    _show_experiment_overview_and_settings(service, experiment, protocols)

    work, assistant, history = st.tabs([
        t("运行与产物", "Runs & Artifacts"),
        t("AI 实验助手", "AI Assistant"),
        t("活动记录", "Activity Log"),
    ])
    with work:
        if notice := st.session_state.pop(NOTICES_KEY, None):
            st.success(notice)
        _show_actions(service, experiment)
        _show_worker(store, experiment["jobs"])
        _show_run_progress(service, selected)
    with assistant:
        _show_assistant(service, experiment)
    with history:
        _show_events(experiment["events"])


def _protocol_label(protocols, protocol_id):
    if protocol_id is None:
        return t("稍后绑定冻结协议", "Bind frozen protocol later")
    return f"{translate_scenario(protocols[protocol_id]['scenario'])} · {protocol_id[:16]}"


def _show_create(service, protocols):
    with st.form("sft_experiment_create", border=False):
        title = st.text_input(
            t("实验名称", "Experiment Title"), max_chars=120,
            placeholder=t("财报金额与百分比错误修复", "Financial Unit & Year-Column SFT Repair Study"),
        )
        objective = st.text_area(
            t("实验目标", "Experiment Objective"), max_chars=5000,
            placeholder=t(
                "比较常规修复与诊断优先修复在开发集上的效果，保留训练消费和评测证据。",
                "Compare static quality repair vs. feedback-guided repair under a shared audit budget with full optimizer-step provenance.",
            ),
        )
        col_proto, col_auto = st.columns([2, 1])
        protocol = col_proto.selectbox(
            t("评测协议", "Frozen Protocol"), [None, *protocols], format_func=lambda item: _protocol_label(protocols, item)
        )
        auto_assistant = col_auto.checkbox(
            t("任务结束时生成 AI 摘要", "Auto AI summary on job completion"),
            help=t("每项任务完成或失败时发起一次助手调用。", "Queue an evidence-cited assistant summary whenever a job finishes or alerts."),
        )
        if not st.form_submit_button(t("创建实验", "Create Experiment"), type="primary"):
            return
    try:
        experiment = service.create_experiment(
            title.strip(), objective.strip(), protocol_id=protocol, auto_assistant=auto_assistant,
        )
    except ERRORS as exc:
        st.error(str(exc))
        return
    st.session_state[PENDING_PICKER_KEY] = experiment["experiment_id"]
    st.rerun()


def _show_protocol_binding(service, experiment, protocols):
    if protocol := experiment.get("protocol_id"):
        st.caption(t("已绑定冻结协议", "Bound Frozen Protocol"))
        st.code(protocol, language=None)
        return
    if not protocols:
        st.info(t(
            "可先让助手规划实验，在「数据与协议」冻结协议后再绑定。",
            "Freeze a protocol in Data & Protocol first, then bind it here.",
        ))
        return
    experiment_id = experiment["experiment_id"]
    with st.form(f"sft_experiment_bind_{experiment_id}", border=False):
        protocol = st.selectbox(
            t("选择要绑定的冻结协议", "Select Frozen Protocol"), protocols,
            format_func=lambda item: _protocol_label(protocols, item),
        )
        submitted = st.form_submit_button(t("绑定评测协议", "Bind Protocol"), type="primary")
    if submitted:
        try:
            service.bind_protocol(experiment_id, protocol)
        except ERRORS as exc:
            st.error(str(exc))
            return
        st.rerun()


def _show_assistant_settings(service, experiment):
    experiment_id = experiment["experiment_id"]
    with st.form(f"sft_experiment_assistant_settings_{experiment_id}", border=False):
        enabled = st.checkbox(
            t("任务结束时生成 AI 摘要", "Auto AI summary on job completion"), value=experiment["auto_assistant"],
            help=t("任务完成或失败时调用助手，答复归入本实验。", "Trigger an async read-only assistant summary when a job ends."),
        )
        submitted = st.form_submit_button(t("保存助手设置", "Save Settings"))
    if submitted:
        try:
            service.set_auto_assistant(experiment_id, enabled)
        except ERRORS as exc:
            st.error(str(exc))
        else:
            st.success(t("助手设置已保存。", "Assistant settings saved."))


def _show_actions(service, experiment):
    if not experiment.get("protocol_id"):
        render_empty_state(t(
            "当前实验尚未绑定冻结协议。请在上方「实验设置与协议绑定」选择协议后再提交训练或评测任务。",
            "Bind a frozen protocol in Experiment Settings above before queueing training or evaluation jobs.",
        ))
        return
    experiment_id = experiment["experiment_id"]
    col_cloud, col_local = st.columns(2, gap="medium")
    with col_cloud, st.expander(t("提交 AutoDL 云端运行", "Queue Cloud GPU Run"), expanded=not experiment["jobs"], icon=":material/cloud_upload:"):
        opt_file = t("现有配置文件", "Existing Config File")
        opt_bundle = t("使用实验中的训练包", "Use Experiment Bundle")
        source = st.radio(
            t("任务配置来源", "Job Config Source"), (opt_file, opt_bundle), horizontal=True,
            key=f"sft_experiment_autodl_source_{experiment_id}",
        )
        with st.form(f"sft_experiment_autodl_{experiment_id}", clear_on_submit=True, border=False):
            group = st.selectbox(t("模型组", "Model Arm"), GROUP_NAMES, index=1, format_func=lambda k: _group_names().get(k, k))
            if source == opt_file:
                config_path = st.text_input(
                    t("任务配置本地路径", "Local Task Config Path"), placeholder=".thesis/sft-pilot/task.json",
                    help=t("填写现有任务 JSON 的路径。卡型、镜像、时长及费用上限由该配置确定。",
                           "Path to task JSON specifying GPU whitelist, image, time cap, and cost limit."),
                )
            else:
                split = st.selectbox(t("数据切分", "Data Split"), ("feedback", "model_test"), format_func=lambda k: _split_names().get(k, k))
                config = st.text_area(
                    t("AutoDL 配置 JSON", "Cloud Task Config JSON"), height=210, placeholder=_autodl_template(),
                    help=t("训练包、评测输入及已锁定适配器从该实验的归档选择。",
                           "Bundles, eval inputs, and locked adapters are resolved from this experiment's verified archives."),
                )
            auto_score = st.checkbox(t("完整运行归档后自动评分", "Auto-score after archive verification"), value=True)
            st.caption(t(
                "后台执行器从环境读取 AUTODL_TOKEN。开机和训练按任务配置计费。",
                "Background worker reads AUTODL_TOKEN from environment and enforces strict hourly/total budget caps.",
            ))
            submitted = st.form_submit_button(t("提交 AutoDL 任务", "Queue Cloud GPU Job"), type="primary")
        if submitted:
            try:
                if source == opt_file:
                    job = service.queue_autodl(experiment_id, group, config_path.strip(), auto_score=auto_score)
                else:
                    job = service.queue_autodl_config(
                        experiment_id, group, split, _json_options(config), auto_score=auto_score,
                    )
            except ERRORS as exc:
                st.error(str(exc))
            else:
                _queued(job)
    with col_local:
        _show_local_actions(service, experiment_id)


def _autodl_template():
    return json.dumps({
        "task_id": "qwen3-4b-original-01", "region": "auto", "gpu_specs": ["4090D"],
        "image_uuid": "base-image-...", "min_cuda_version": 126, "remote_python": "/opt/sft-venv/bin/python",
        "max_hourly_cny": 2, "max_open_minutes": 45, "max_total_cny": 1.5,
    }, ensure_ascii=False, indent=2)


def _json_options(data):
    try:
        value = json.loads(data)
    except ValueError as exc:
        raise ValueError(t("请输入有效的配置 JSON 对象。", "Please enter a valid JSON object.")) from exc
    if not isinstance(value, dict):
        raise ValueError(t("配置须为 JSON 对象。", "Configuration must be a JSON object."))
    return value


def _show_local_actions(service, experiment_id):
    with st.expander(t("提交评测、诊断与修复任务", "Queue Local Eval, Diagnosis & Repair Job"), icon=":material/playlist_add:"):
        action = st.selectbox(
            t("任务操作", "Workflow Action"), LOCAL_ACTIONS, format_func=lambda k: _action_names().get(k, k),
            key=f"sft_experiment_action_{experiment_id}",
        )
        with st.form(f"sft_experiment_stage_{experiment_id}_{action}", border=False):
            group = None
            split = "feedback"
            options = {}
            if action in {"bundle", "score", "compare"}:
                split = st.selectbox(t("数据切分", "Data Split"), ("feedback", "model_test"), format_func=lambda k: _split_names().get(k, k))
            if action in {"bundle", "score"}:
                group = st.selectbox(t("模型组", "Model Arm"), GROUP_NAMES, index=1, format_func=lambda k: _group_names().get(k, k))
            if action == "bundle":
                overrides = st.text_area(
                    t("训练参数覆盖 JSON", "Training Overrides JSON"), placeholder='{"max_steps": 2}',
                    help=t("可选。训练包采用冻结协议中的模型和切分，修复组使用已发布的数据版本。",
                           "Optional hyperparameter overrides; repair arms automatically bind their published child snapshot."),
                )
            if action == "score":
                options["bundle_path"] = st.text_input(t("训练包目录", "Bundle Directory"), placeholder=".thesis/sft-pilot/original-dev").strip()
                options["archive_path"] = st.text_input(t("运行归档目录", "Run Archive Directory"), placeholder=".thesis/sft-pilot/run/archive").strip()
            if action == "diagnose":
                options["top_k"] = st.number_input(t("每条错误的候选训练样本数", "Top-K Consumed Candidates per Dev Error"), min_value=1, max_value=100, value=8, step=1)
                st.caption(t("使用已评分的原始 SFT 开发集记录和实际训练消费归档。",
                             "Constrains retrieval strictly to optimizer-consumed samples verified from Original SFT archive."))
            if action in {"plan_repair", "publish_repair"}:
                options["strategy"] = st.selectbox(
                    t("修复策略", "Repair Strategy"), ("general_quality", "diagnosis"), format_func=lambda k: _group_names().get(k, k),
                )
                if action == "plan_repair":
                    options["budget"] = st.number_input(t("训练样本审核预算", "Audit Budget B"), min_value=1, max_value=5000, value=5, step=1)
                else:
                    review = st.text_input(t("人工复核 JSON 路径", "Human Review Patch JSON Path"), help=t("可选，使用已保存的人工复核记录。", "Optional verified human review JSON.")).strip()
                    if review:
                        options["review_path"] = review
            if action == "select":
                st.caption(t("在四组开发集评分完成后锁定各组模型。", "Lock all 4 model identities on dev split using exact rational arithmetic."))
            if action == "compare":
                st.caption(t("使用同一切分的四组评分逐题对照。", "Run 6-layer fairness verification and per-question paired transition comparison."))
            submitted = st.form_submit_button(t("提交任务", "Queue Job"), type="primary")
        if submitted:
            try:
                if action == "bundle" and overrides.strip():
                    options["overrides"] = _json_options(overrides)
                job = service.queue_stage(experiment_id, action, group=group, split=split, options=options)
            except ERRORS as exc:
                st.error(str(exc))
            else:
                _queued(job)


def _queued(job):
    st.session_state[NOTICES_KEY] = t(f"任务 {job['job_id']} 已入队。", f"Job {job['job_id']} queued.")
    st.rerun()


def _show_worker(store, jobs):
    command = [sys.executable, "-m", "thesis_system", "--state-dir", str(store.root), "sft", "experiment-worker"]
    has_pending = any(job["status"] in {"queued", "running"} for job in jobs)
    with st.expander(t("后台执行器", "Background Worker"), expanded=has_pending, icon=":material/terminal:"):
        st.caption(t(
            "在常驻机器运行下列命令可持续处理队列，或在本地直接拉起单实例执行器。",
            "Run this CLI worker on a persistent host to process queued jobs, or launch a local single-instance worker.",
        ))
        st.code(join(command), language="bash")
        if st.button(
            t("在本机启动后台执行器", "Start Local Worker"), disabled=not has_pending, key="sft_experiment_start_worker",
            icon=":material/play_arrow:",
        ):
            try:
                with (store.root / "sft-experiment-worker.log").open("ab") as log:
                    subprocess.Popen(
                        command, cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    )
            except OSError as exc:
                st.error(str(exc))
            else:
                st.success(t("已请求启动本机执行器，运行状态将自动刷新。", "Local background worker launched; status will refresh automatically."))


def _label(mapping, value):
    return mapping.get(value, value) if value else "—"


def _render_jobs_table(jobs):
    actions = _action_names()
    groups = _group_names()
    splits = _split_names()
    statuses = _status_names()
    rows = []
    for job in jobs:
        job_id = job["job_id"]
        action = _label(actions, job["action"])
        group = _label(groups, job.get("group"))
        split = _label(splits, job.get("split"))
        status_label, _ = statuses.get(job["status"], (job["status"], "neutral"))
        chip_kind = STATUS_CHIP_KINDS.get(job["status"], "neutral")
        updated = format_timestamp(job.get("updated_at") or job.get("created_at"))
        attempt = job.get("attempt", 0)
        attempt_text = f"#{attempt}" if is_en() else f"第 {attempt} 次"
        rows.append(
            f'<tr>'
            f'<td><span class="wb-run-name">{escape(action)}</span>'
            f'<span class="wb-run-id" title="{escape(job_id)}">{escape(job_id[:16])}</span></td>'
            f'<td>{escape(group)}</td>'
            f'<td>{escape(split)}</td>'
            f'<td class="wb-run-count">{escape(attempt_text)}</td>'
            f'<td class="wb-mono-cell">{escape(updated)}</td>'
            f'<td>{status_chip(status_label, chip_kind)}</td>'
            f'</tr>'
        )
    st.html(
        '<div class="wb-table-wrap"><table class="wb-run-table">'
        f'<thead><tr><th scope="col">{t("作业与标识", "Job & ID")}</th>'
        f'<th scope="col">{t("模型组", "Model Arm")}</th>'
        f'<th scope="col">{t("切分", "Split")}</th>'
        f'<th scope="col">{t("尝试", "Attempt")}</th>'
        f'<th scope="col">{t("更新时间 (UTC)", "Updated (UTC)")}</th>'
        f'<th scope="col">{t("状态", "Status")}</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


@st.fragment(run_every=15)
def _show_run_progress(service, experiment_id):
    try:
        experiment = service.get_experiment(experiment_id)
    except ERRORS as exc:
        st.error(str(exc))
        return
    jobs = experiment["jobs"]
    if not jobs:
        render_empty_state(t(
            "暂无已提交任务。绑定冻结协议后，可从上方提交导出训练包、AutoDL 运行或评测诊断任务。",
            "No jobs queued yet. Bind a frozen protocol and submit bundle, GPU training, or diagnosis jobs above.",
        ))
        return

    actions = _action_names()
    groups = _group_names()
    statuses = _status_names()
    artifact_names = _artifact_names()

    with st.container(border=True):
        render_panel_heading(
            t("作业队列与执行进度", "Idempotent Job Queue & Execution Status"),
            t("每 15 秒自动同步队列状态、远端遥测与归档产物。",
              "Auto-syncs SQLite job status, remote GPU telemetry, and verified archives every 15s."),
        )
        ordered = sorted(
            jobs,
            key=lambda item: (item["status"] == "running", str(item.get("created_at") or ""), item["job_id"]),
            reverse=True,
        )
        _render_jobs_table(ordered)
        by_job_id = {job["job_id"]: job for job in jobs}
        selected = st.selectbox(
            t("查看任务详情", "Inspect Job Detail"), [item["job_id"] for item in ordered], key=f"sft_experiment_job_{experiment_id}",
            format_func=lambda item: f"{_label(actions, by_job_id[item]['action'])} · {_label(groups, by_job_id[item].get('group'))} · {item[:16]}",
        )
        job = by_job_id[selected]
        label, tone = statuses.get(job["status"], (job["status"], "neutral"))
        status_badge(f"{_label(actions, job['action'])} · {label}", tone)
        if job.get("error"):
            st.error(job["error"])
        if job.get("progress"):
            _show_job_progress(job["progress"])
        if job.get("result"):
            with st.expander(t("任务结果摘要", "Job Result Summary"), expanded=False):
                st.json(job["result"], expanded=False)
        if job["status"] == "failed" and job["action"] != "autodl" and st.button(
            t("重试本地任务", "Retry Local Job"), key=f"sft_retry_{selected}", icon=":material/refresh:",
        ):
            try:
                _queued(service.retry_job(selected))
            except ERRORS as exc:
                st.error(str(exc))

    artifacts = experiment["artifacts"]
    if artifacts:
        with st.container(border=True):
            render_panel_heading(
                t("已登记归档产物", "Content-Addressed Verified Artifacts"),
                t("所有产物均与内容 SHA-256 绑定，可直接回查原始磁盘记录。",
                  "Every artifact is SHA-256 verified and linked directly to immutable disk manifests."),
            )
            by_id = {record["artifact_id"]: record for record in reversed(artifacts)}
            selected_artifact = st.selectbox(
                t("查看归档证据", "Inspect Verified Artifact"), by_id, key=f"sft_experiment_artifact_{experiment_id}",
                format_func=lambda key: (
                    f"{_label(artifact_names, by_id[key]['kind'])} · "
                    f"{_label(groups, by_id[key].get('group'))} · {key[:16]}"
                ),
            )
            artifact = by_id[selected_artifact]
            meta_left, meta_right = st.columns([2, 1])
            with meta_left:
                st.caption(t("归档路径", "Artifact Path"))
                st.code(artifact.get("path") or "—", language=None)
            with meta_right:
                st.caption(t("内容 SHA-256", "Content SHA-256"))
                st.code((artifact.get("sha256") or "—")[:24] + "…", language=None)
            if artifact.get("summary"):
                with st.expander(t("结构化证据摘要", "Structured Evidence Summary"), expanded=True):
                    st.json(artifact["summary"], expanded=False)
            download_json(t("下载证据记录", "Download Artifact Record"), artifact, "sft-experiment-artifact.json")


def _show_job_progress(progress):
    step, planned = progress.get("optimizer_step"), progress.get("planned_optimizer_steps")
    if type(step) is int and type(planned) is int and planned > 0:
        st.progress(
            max(0.0, min(1.0, step / planned)),
            text=t(f"优化器更新 {step} / {planned} 步", f"Optimizer Updates: {step} / {planned} steps"),
        )

    phases = _phase_names()
    alerts = _alert_names()
    metrics = []
    if phase := progress.get("phase"):
        metrics.append((t("当前阶段", "Phase"), phases.get(phase, phase)))
    if progress.get("loss") is not None:
        metrics.append((t("当前 Loss", "Weighted Loss"), f"{progress['loss']:.4g}"))
    if progress.get("eta_seconds") is not None:
        metrics.append((t("预计剩余", "ETA"), f"{progress['eta_seconds']:,.0f}" + t(" 秒", " s")))
    if progress.get("gpu_used_mib") is not None and progress.get("gpu_total_mib"):
        used_gib = progress["gpu_used_mib"] / 1024
        total_gib = progress["gpu_total_mib"] / 1024
        util = progress.get("gpu_utilization_percent")
        metrics.append((t("GPU 显存", "GPU Memory"), f"{used_gib:.1f}/{total_gib:.1f} GiB" + (f" ({util}%)" if util is not None else "")))
    if progress.get("estimated_compute_cny") is not None:
        metrics.append((t("估算算力", "Est. Compute"), f"¥{progress['estimated_compute_cny']:.4f}"))
    if progress.get("shutdown_status"):
        shutdown_labels = (
            {"confirmed": "Shutdown Confirmed", "pending": "Shutting Down", "unconfirmed": "Unconfirmed"}
            if is_en()
            else {"confirmed": "已确认关机", "pending": "关机中", "unconfirmed": "关机待确认"}
        )
        metrics.append((t("资源状态", "Instance State"), shutdown_labels.get(progress["shutdown_status"], progress["shutdown_status"])))

    if metrics:
        cols = st.columns(min(len(metrics), 4))
        for idx, (label, val) in enumerate(metrics[:4]):
            cols[idx].metric(label, val)

    for alert in progress.get("alerts") or ():
        if isinstance(alert, str):
            st.warning(alerts.get(alert, alert))
        else:
            st.warning(alert.get("message") or str(alert))
    with st.expander(t("原始遥测明细", "Raw Telemetry JSON")):
        st.json(progress, expanded=False)


def _show_assistant(service, experiment):
    experiment_id = experiment["experiment_id"]
    modes = _assistant_modes()
    render_panel_heading(
        t("证据驱动实验助手", "Leakage-Free Evidence-Grounded Assistant"),
        t(
            "读取当前实验已登记的结构化证据，输出附带证据编号的发现与建议，不直接修改数据或租卡。",
            "Read-only advisor over projected workflow evidence. Every finding binds verified evidence IDs; "
            "plan/diagnosis/repair modes strictly strip all model_test holdout records.",
        ),
    )
    if not os.environ.get("SFT_ASSISTANT_API_KEY"):
        st.info(t(
            "离线模式可直接检视下方各模式的结构化证据投影与留出隔离计数；配置 `SFT_ASSISTANT_API_KEY` 后可发起可选在线问答。",
            "Inspect the mode-aware structured evidence projection and holdout-guard counts offline below; "
            "live LLM generation is an optional online step when `SFT_ASSISTANT_API_KEY` is configured.",
        ))
    with st.container(border=True):
        st.markdown(f"**{t('离线证据投影与留出隔离核验', 'Offline Evidence Projection & Holdout-Guard Inspector')}**")
        proj_modes = ("diagnosis", "repair", "plan", "status", "results")
        req_pm = st.query_params.get("proj_mode")
        pm_idx = proj_modes.index(req_pm) if req_pm in proj_modes else 0
        inspect_mode = st.selectbox(
            t("切换投影模式", "Inspect Projection Mode"),
            proj_modes,
            index=pm_idx,
            format_func=lambda k: modes.get(k, k),
            key=f"sft_proj_mode_{experiment_id}",
        )
        raw_ev = service._assistant_evidence(experiment, mode=inspect_mode)
        projected = sft_assistant._evidence(raw_ev, inspect_mode)
        holdout_rows = sum(1 for row in projected if (row.get("data") or {}).get("split") == "model_test")
        kinds = sorted({row.get("kind", "unknown") for row in projected})
        render_kpi_cards(
            (
                (t("投影结构化条目", "Projected Evidence Items"), len(projected), ", ".join(kinds[:4]), "blue"),
                (
                    t("留出集 (model_test) 条目", "Holdout (model_test) Items"),
                    holdout_rows,
                    t("已硬性过滤留出字段", "Holdout stripped in projection") if holdout_rows == 0 else t("仅 results/status 模式可见", "Visible in results/status mode"),
                    "green" if holdout_rows == 0 else "amber",
                ),
                (t("只读边界", "Access Mode"), t("只读投影", "Read-Only"), t("不改写快照或任务状态", "Zero state mutation"), "violet"),
            ),
            compact=True,
            aria_label=t("证据投影摘要", "Projected Evidence Summary"),
        )
        with st.expander(t("展开已验证证据 ID 清单", f"Inspect Verified Evidence IDs ({len(projected)} items)"), expanded=False):
            st.dataframe(
                [
                    {
                        t("证据 ID", "Evidence ID"): row.get("id", "—"),
                        t("类型", "Kind"): row.get("kind", "—"),
                        t("数据切分", "Split"): (row.get("data") or {}).get("split") or "—",
                        t("模型组", "Arm"): (row.get("data") or {}).get("group") or "—",
                    }
                    for row in projected
                ],
                hide_index=True,
                width="stretch",
            )
    if experiment["auto_assistant"]:
        st.button(
            t("刷新已保存的答复", "Refresh Saved Replies"),
            key=f"sft_experiment_refresh_assistant_{experiment_id}", icon=":material/refresh:",
        )
    messages = experiment["assistant_messages"]
    if not messages:
        render_empty_state(t(
            "暂无助手对话记录。可在下方选择分析模式并输入问题，或开启任务结束自动摘要。",
            "No assistant audits yet. Choose an analysis mode below to query verified experiment evidence.",
        ))
    for message in messages:
        _render_assistant_exchange(message)
    with st.form(f"sft_experiment_ask_{experiment_id}", clear_on_submit=True, border=True):
        mode = st.selectbox(t("分析任务", "Analysis Mode"), ASSISTANT_MODES, format_func=lambda k: modes.get(k, k))
        question = st.text_area(
            t("向实验助手提问", "Ask the Evidence-Grounded Assistant"), max_chars=4000,
            placeholder=t(
                "根据已归档的证据，这轮训练执行到哪一步？有哪些结论可以复现？",
                "Which consumed training samples explain the dev unit_confusion failures under B=32, without leaking holdout results?",
            ),
        )
        submitted = st.form_submit_button(t("发送给助手", "Send Query"), type="primary")
    if submitted:
        try:
            with st.spinner(t("正在读取实验记录并生成回答", "Projecting verified evidence and querying assistant...")):
                service.ask(experiment_id, question.strip(), mode=mode)
        except ERRORS as exc:
            st.error(str(exc))
            return
        st.rerun()


def _evidence_pills(evidence_ids):
    if not evidence_ids:
        return ""
    pills = "".join(f'<span class="wb-ev-pill">{escape(str(item))}</span>' for item in evidence_ids)
    return f'<div class="wb-pill-row">{pills}</div>'


def _render_assistant_exchange(reply):
    modes = _assistant_modes()
    if reply.get("question") and not reply.get("job_id"):
        with st.chat_message("user"):
            st.markdown(reply["question"])
    with st.chat_message("assistant"):
        meta_parts = []
        if job_id := reply.get("job_id"):
            meta_parts.append(t(f"自动摘要 · {job_id[:16]}", f"Auto Summary · {job_id[:16]}"))
        if mode := reply.get("mode"):
            meta_parts.append(t(f"模式：{modes.get(mode, mode)}", f"Mode: {modes.get(mode, mode)}"))
            if is_en() and mode in {"plan", "diagnosis", "repair"}:
                meta_parts.append("Holdout Isolated (0 model_test)")
        if reply.get("created_at"):
            meta_parts.append(f"{format_timestamp(reply['created_at'])} UTC")
        if meta_parts:
            st.caption(" · ".join(meta_parts))
        if reply.get("summary"):
            st.markdown(reply["summary"])
        for label, field, variant in (
            (t("发现", "Grounded Findings"), "findings", ""),
            (t("建议", "Suggestions"), "suggestions", "wb-assist-item--suggestion"),
        ):
            if reply.get(field):
                st.markdown(f"**{label}**")
                blocks = []
                for row in reply[field]:
                    pills = _evidence_pills(row.get("evidence_ids"))
                    blocks.append(
                        f'<div class="wb-assist-item {variant}">'
                        f'<div class="wb-assist-text">{escape(row["text"])}</div>{pills}</div>'
                    )
                st.html("".join(blocks))
        if reply.get("open_questions"):
            st.markdown(f"**{t('待核实', 'Open Questions / Gaps')}**")
            blocks = [
                f'<div class="wb-assist-item wb-assist-item--question">'
                f'<div class="wb-assist-text">{escape(str(item))}</div></div>'
                for item in reply["open_questions"]
            ]
            st.html("".join(blocks))
        if draft := reply.get("plan"):
            with st.expander(t("实验方案草案", "Typed Experiment Draft Proposal")):
                st.json(draft)
                st.download_button(
                    t("下载方案草案", "Download Draft JSON"), json.dumps(draft, ensure_ascii=False, indent=2),
                    "sft-plan-draft.json", "application/json", key=reply["message_id"],
                )
        provenance = reply.get("provenance", {})
        if model := provenance.get("reported_model") or provenance.get("requested_model"):
            host = provenance.get("endpoint_host")
            if is_en():
                st.caption(f"Model: {model} · Endpoint: {host}" if host else f"Model: {model}")
            else:
                st.caption(f"生成模型：{model} · 接口：{host}" if host else f"生成模型：{model}")


def _format_event_detail(event_type, detail):
    """Format persisted event payload dicts into clean human-readable summaries."""
    if not isinstance(detail, dict) or not detail:
        return "—"
    actions = _action_names()
    groups = _group_names()
    splits = _split_names()
    phases = _phase_names()
    artifacts_map = _artifact_names()
    alerts_map = _alert_names()
    modes = _assistant_modes()
    sep = ", " if is_en() else "、"
    parts = []
    if action := detail.get("action"):
        parts.append(t(f"操作：{actions.get(action, action)}", f"Action: {actions.get(action, action)}"))
    if group := detail.get("group"):
        parts.append(t(f"模型组：{groups.get(group, group)}", f"Arm: {groups.get(group, group)}"))
    if split := detail.get("split"):
        parts.append(t(f"切分：{splits.get(split, split)}", f"Split: {splits.get(split, split)}"))
    if phase := detail.get("phase"):
        parts.append(t(f"阶段：{phases.get(phase, phase)}", f"Phase: {phases.get(phase, phase)}"))
    if detail.get("attempt") is not None:
        parts.append(t(f"第 {detail['attempt']} 次尝试", f"Attempt #{detail['attempt']}"))
    if artifacts := detail.get("artifacts"):
        names = sep.join(artifacts_map.get(kind, kind) for kind in artifacts)
        parts.append(t(f"产出：{names}", f"Artifacts: {names}"))
    if alerts := detail.get("alerts"):
        names = sep.join(alerts_map.get(item, str(item)) for item in alerts)
        parts.append(t(f"告警：{names}", f"Alerts: {names}"))
    if protocol_id := detail.get("protocol_id"):
        parts.append(t(f"协议：{str(protocol_id)[:18]}…", f"Protocol: {str(protocol_id)[:18]}…"))
    if "enabled" in detail:
        parts.append(
            t("已开启自动 AI 摘要" if detail["enabled"] else "已关闭自动 AI 摘要",
              "Auto AI summary enabled" if detail["enabled"] else "Auto AI summary disabled")
        )
    if mode := detail.get("mode"):
        parts.append(t(f"模式：{modes.get(mode, mode)}", f"Mode: {modes.get(mode, mode)}"))
    if message_id := detail.get("message_id"):
        parts.append(t(f"消息：{str(message_id)[:14]}", f"Message: {str(message_id)[:14]}"))
    if error := detail.get("error"):
        parts.append(t(f"错误：{error}", f"Error: {error}"))
    if not parts:
        return json.dumps(detail, ensure_ascii=False)
    return " · ".join(parts)


def _show_events(events):
    events_map = _event_names()
    render_panel_heading(
        t("实验活动记录", "Immutable Lifecycle Activity Log"),
        t("按时间倒序呈现协议绑定、任务提交、状态转换与产物归档轨迹。",
          "Reverse-chronological SQLite audit trail of protocol bindings, idempotent jobs, and verified artifacts."),
    )
    if not events:
        render_empty_state(t("实验暂无活动记录。", "No lifecycle events recorded yet."))
        return

    event_types = list(dict.fromkeys(event.get("type") for event in reversed(events) if event.get("type")))
    filter_col, count_col = st.columns([2.2, 1], vertical_alignment="bottom")
    selected_type = filter_col.selectbox(
        t("按事件类型筛选", "Filter by Event Type"),
        ["all", *event_types],
        format_func=lambda key: t("全部事件", "All Events") if key == "all" else events_map.get(key, (key, "neutral"))[0],
        key="sft_event_type_filter",
    )
    filtered = [event for event in reversed(events) if selected_type in {"all", event.get("type")}]
    count_col.html(
        f'<div class="wb-filter-count">{t("显示", "Showing")} <strong>{len(filtered)}</strong> / {len(events)} {t("条记录", "events")}</div>'
    )

    rows = []
    for event in filtered:
        event_type = event.get("type") or ""
        label, kind = events_map.get(event_type, (event_type or t("事件", "Event"), "neutral"))
        timestamp = format_timestamp(event.get("created_at"))
        summary = _format_event_detail(event_type, event.get("detail"))
        job_id = event.get("job_id")
        job_cell = f'<span class="wb-mono-cell" title="{escape(job_id)}">{escape(job_id[:14])}</span>' if job_id else "—"
        rows.append(
            f'<tr>'
            f'<td class="wb-mono-cell">{escape(timestamp)}</td>'
            f'<td>{status_chip(label, kind)}</td>'
            f'<td class="wb-detail-cell">{escape(summary)}</td>'
            f'<td>{job_cell}</td>'
            f'</tr>'
        )
    st.html(
        '<div class="wb-table-wrap"><table class="wb-run-table">'
        f'<thead><tr><th scope="col">{t("时间 (UTC)", "Timestamp (UTC)")}</th>'
        f'<th scope="col">{t("事件", "Event")}</th>'
        f'<th scope="col">{t("执行摘要", "Execution Summary")}</th>'
        f'<th scope="col">{t("关联作业", "Job ID")}</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )
