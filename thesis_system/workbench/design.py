"""Presentation helpers for the local SFT experiment and evaluation workbench."""

from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path
import sqlite3

import streamlit as st

from thesis_system.sft import data as sft_data
from thesis_system.sft.experiments import ExperimentService
from thesis_system.workbench.i18n import (
    LANG_KEY,
    PAGE_CONTENT_EN,
    PAGE_LABELS_EN,
    SUPPORTED_LANGS,
    is_en,
    t,
)


NAV_KEY = "workbench_page"
OVERVIEW = "总览"
PAGE_CONTENT = {
    OVERVIEW: (
        "SFT 实验与评测工作台",
        "统一管理监督微调实验协议、可追溯训练任务、训练数据迭代与有据问答评测。",
        "研究工作区总览",
    ),
    "SFT 实验": (
        "SFT 实验工作台",
        "串联协议冻结、云端单卡训练、消费溯源、同预算数据修订、开发集锁模与留出对照。",
        "监督微调主线",
    ),
    "数据与版本": (
        "数据与版本",
        "校验训练、评测输入与参考问答快照，追踪不可变内容指纹与父子派生谱系。",
        "快照与谱系",
    ),
    "任务与运行": (
        "任务与运行",
        "提交有据问答评测任务、查看执行进度，并复用已归档模型回答发起复评。",
        "有据评测执行",
    ),
    "评测结果": (
        "评测结果",
        "逐题核对模型回答、证据引用、差额复算与执行尝试历史，导出结构化运行报告。",
        "逐题结果核查",
    ),
    "人工复核": (
        "人工复核",
        "盲审对照原回答与原始资料，记录独立人工判定并统计与机器裁判的一致性。",
        "盲审与一致性",
    ),
    "诊断证据": (
        "诊断证据",
        "结合失败样本检索参考问答候选，展示可核验的原始资料片段与覆盖范围。",
        "参考库诊断",
    ),
    "修复与对比": (
        "修复与对比",
        "审核同预算修复建议与子版本发布，并对齐同答配对实验与多运行汇总指标。",
        "版本修复与配对",
    ),
}
RUN_STATUSES = {
    "completed": ("已完成", "good"),
    "failed": ("执行失败", "bad"),
    "running": ("运行中", "active"),
    "queued": ("排队中", "waiting"),
    "ready": ("协议已绑定", "active"),
    "draft": ("实验草案", "neutral"),
}
RUN_STATUSES_EN = {
    "completed": ("Completed", "good"),
    "failed": ("Failed", "bad"),
    "running": ("Running", "active"),
    "queued": ("Queued", "waiting"),
    "ready": ("Protocol Bound", "active"),
    "draft": ("Draft", "neutral"),
}
PROVIDERS = {"fixture-defect": "金融受控坏例", "rules": "样例规则基线"}
PROVIDERS_EN = {"fixture-defect": "Controlled Financial Fixture", "rules": "Rules Baseline"}
JUDGES = {"rules": "证据规则", "hybrid": "模型辅助"}
JUDGES_EN = {"rules": "Evidence Rules", "hybrid": "Hybrid Judge"}
STYLE_PATH = Path(__file__).with_name("assets") / "workbench.css"


def install_styles():
    st.html(STYLE_PATH)


def format_timestamp(value):
    """Format ISO-8601 UTC timestamps into compact readable strings."""
    if not value or not isinstance(value, str):
        return "—"
    cleaned = value.strip()
    try:
        parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        return parsed.strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return cleaned[:19].replace("T", " ")


def render_sidebar(pages, *, state_dir=None):
    options = list(pages)
    if st.session_state.get(NAV_KEY) not in options:
        st.session_state[NAV_KEY] = OVERVIEW if OVERVIEW in options else options[0]
    with st.sidebar:
        brand_title = t("SFT 实验工作台", "TraceSFT")
        brand_sub = t("微调溯源 · 数据迭代", "SFT Provenance · Data Debugging")
        nav_heading = t("工作区导航", "Navigation")
        st.html(
            '<div class="wb-side-brand">'
            '<span class="wb-side-icon" aria-hidden="true"><i></i><i></i><i></i></span>'
            f'<div><div class="wb-side-title">{escape(brand_title)}</div>'
            f'<div class="wb-side-subtitle">{escape(brand_sub)}</div></div></div>'
            f'<div class="wb-side-section">{escape(nav_heading)}</div>'
        )
        page = st.radio(
            t("工作区页面", "Workspace Pages"),
            options,
            key=NAV_KEY,
            format_func=lambda item: PAGE_LABELS_EN.get(item, item) if is_en() else item,
            label_visibility="collapsed",
            width="stretch",
        )
        st.selectbox(
            t("界面语言", "Language"),
            SUPPORTED_LANGS,
            key=LANG_KEY,
            format_func=lambda code: "English (TraceSFT)" if code == "en" else "中文",
        )
        if state_dir is not None:
            raw_path = str(state_dir)
            display_path = (
                "/".join(Path(raw_path).parts[-3:]) if is_en() and len(Path(raw_path).parts) >= 3 else raw_path
            )
            path = escape(display_path)
            state_label = t("本地状态目录", "Local State Store")
            st.html(
                '<div class="wb-side-foot"><strong><span class="wb-local-dot" aria-hidden="true"></span>'
                f'{escape(state_label)}</strong><small title="{path}">{path}</small></div>'
            )
    return page


def render_page_hero(page, subtitle=None):
    content_map = PAGE_CONTENT_EN if is_en() else PAGE_CONTENT
    fallback_eyebrow = t("工作区", "Workspace")
    title, description, eyebrow = content_map.get(page, (page, "", fallback_eyebrow))
    description = description if subtitle is None else subtitle
    hero_class = "wb-hero wb-hero--overview" if page == OVERVIEW else "wb-hero"
    ws_badge = t("本地持久化工作区", "Local Auditable Workspace")
    alt = f'<span class="wb-hero-meta"><span class="wb-local-dot" aria-hidden="true"></span>{escape(ws_badge)}</span>'
    st.html(
        f'<section class="{hero_class}"><div class="wb-hero-content">'
        f'<div class="wb-hero-eyebrow">{escape(eyebrow)}</div>'
        f'<h1 class="wb-hero-title">{escape(title)}</h1>'
        f'<p class="wb-hero-description">{escape(description)}</p></div>{alt}</section>'
    )


def render_panel_heading(title, description=None):
    detail = f"<p>{escape(description)}</p>" if description else ""
    st.html(f'<div class="wb-panel-heading"><h2>{escape(title)}</h2>{detail}</div>')


def render_text_card(label, content, *, answer=False):
    kind = "wb-text-card wb-text-card--answer" if answer else "wb-text-card"
    header = f'<div class="wb-text-card-label">{escape(label)}</div>' if label else ""
    st.html(f'<div class="{kind}">{header}{escape(str(content))}</div>')


def render_evidence_quote(evidence_id, quote):
    st.html(
        '<div class="wb-evidence">'
        f'<div class="wb-evidence-id">{escape(str(evidence_id))}</div>'
        f'<blockquote>{escape(str(quote))}</blockquote></div>'
    )


def render_empty_state(message):
    st.html(f'<div class="wb-empty">{escape(message)}</div>')


def render_kpi_cards(cards, *, compact=False, aria_label="统计指标"):
    grid_class = "wb-kpi-grid wb-kpi-grid--compact" if compact else "wb-kpi-grid"
    card_class = "wb-kpi wb-kpi--compact" if compact else "wb-kpi"
    markup = []
    for title, value, description, color in cards:
        rendered = f"{value:,}" if isinstance(value, int) else str(value)
        markup.append(
            f'<div class="{card_class} wb-kpi--{color}"><div class="wb-kpi-title">{escape(title)}</div>'
            f'<div class="wb-kpi-value">{escape(rendered)}</div>'
            f'<div class="wb-kpi-description">{escape(description)}</div></div>'
        )
    st.html(f'<div class="{grid_class}" aria-label="{escape(aria_label)}">{"".join(markup)}</div>')


def status_chip(label, kind="neutral"):
    safe_kind = kind if kind in {"good", "bad", "active", "waiting"} else "neutral"
    return f'<span class="wb-chip wb-chip--{safe_kind}"><span class="wb-chip-dot" aria-hidden="true"></span>{escape(label)}</span>'


def _load_sft_summary(store):
    try:
        protocols = sft_data.list_protocols(store)
    except (ValueError, OSError, sqlite3.Error):
        protocols = []
    try:
        service = ExperimentService(store)
        listed = service.list_experiments()
        experiments = [service.get_experiment(item["experiment_id"]) for item in listed]
    except (ValueError, OSError, sqlite3.Error):
        experiments = []
    return protocols, experiments


def _cards(datasets, runs, diagnoses, repairs, protocols, experiments):
    roles = Counter(row["role"] for row in datasets)
    states = Counter(row["status"] for row in runs)
    sft_jobs = sum(len(item["jobs"]) for item in experiments)
    sft_artifacts = sum(len(item["artifacts"]) for item in experiments)
    progress = sum(row["completed"] + row["failed"] for row in runs)
    total = sum(row["total"] for row in runs)
    cards = (
        (
            t("SFT 实验", "SFT Experiments"),
            len(experiments),
            t(f"{len(protocols)} 份冻结协议 · {sft_jobs} 项作业 · {sft_artifacts} 份产物",
              f"{len(protocols)} frozen protocols · {sft_jobs} jobs · {sft_artifacts} artifacts"),
            "blue",
        ),
        (
            t("数据快照", "Immutable Snapshots"),
            len(datasets),
            t(f"{roles['sft_train']} 份训练 · {roles['eval_input']} 份评测 · {roles['reference_qa']} 份参考",
              f"{roles['sft_train']} train · {roles['eval_input']} eval · {roles['reference_qa']} reference"),
            "green",
        ),
        (
            t("评测运行", "Evaluation Runs"),
            len(runs),
            t(f"{states['completed'] + states['failed']} 次结束 · 已处理 {progress:,}/{total:,} 题",
              f"{states['completed'] + states['failed']} finished · {progress:,}/{total:,} items"),
            "violet",
        ),
        (
            t("诊断与修复", "Diagnosis & Repairs"),
            len(diagnoses),
            t(f"{len(repairs)} 份参考库修复方案", f"{len(repairs)} reference repair plans"),
            "amber",
        ),
    )
    render_kpi_cards(cards, aria_label=t("工作区统计", "Workspace Metrics"))


def _render_recent_experiments(experiments):
    if not experiments:
        render_empty_state(t(
            "暂无 SFT 实验。前往「SFT 实验」创建草案、绑定冻结协议并提交训练与修订任务。",
            "No SFT experiments yet. Open SFT Experiments to create a draft, bind a frozen protocol, and queue jobs.",
        ))
        return
    status_map = RUN_STATUSES_EN if is_en() else RUN_STATUSES
    rows = []
    for exp in experiments[:5]:
        exp_id = exp["experiment_id"]
        label, kind = status_map.get(exp.get("status"), (exp.get("status", "—"), "neutral"))
        protocol = exp.get("protocol_id")
        protocol_text = f"{protocol[:14]}…" if protocol else t("未绑定协议", "Unbound")
        counts_text = t(
            f"{len(exp['jobs'])} 作业 · {len(exp['artifacts'])} 产物",
            f"{len(exp['jobs'])} jobs · {len(exp['artifacts'])} artifacts",
        )
        rows.append(
            f'<tr><td><span class="wb-run-name">{escape(exp["title"])}</span>'
            f'<span class="wb-run-id" title="{escape(exp_id)}">{escape(exp_id[:16])}</span></td>'
            f'<td class="wb-mono-cell">{escape(protocol_text)}</td>'
            f'<td class="wb-run-count">{escape(counts_text)}</td>'
            f'<td>{status_chip(label, kind)}</td></tr>'
        )
    st.html(
        '<div class="wb-table-wrap"><table class="wb-run-table">'
        f'<thead><tr><th scope="col">{t("实验名称", "Experiment")}</th>'
        f'<th scope="col">{t("冻结协议", "Frozen Protocol")}</th>'
        f'<th scope="col">{t("记录概览", "Lineage Records")}</th>'
        f'<th scope="col">{t("状态", "Status")}</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def _render_recent_runs(runs):
    if not runs:
        render_empty_state(t(
            "暂无有据问答评测运行。登记评测输入后可在「任务与运行」提交评测。",
            "No grounded QA runs recorded yet. Register an eval snapshot and submit a run.",
        ))
        return
    status_map = RUN_STATUSES_EN if is_en() else RUN_STATUSES
    provider_map = PROVIDERS_EN if is_en() else PROVIDERS
    judge_map = JUDGES_EN if is_en() else JUDGES
    rows = []
    for run in sorted(runs, key=lambda row: (row["created_at"], row["run_id"]), reverse=True)[:5]:
        config = run["config"]
        provider = config["provider"]
        name = config.get("model_id", "").rsplit("/", 1)[-1] or provider_map.get(provider, provider)
        label, kind = status_map.get(run["status"], (run["status"], "neutral"))
        judge = judge_map.get(config.get("judge_mode", "rules"), t("证据规则", "Evidence Rules"))
        if config.get("judge_backend") == "deepseek":
            judge = f"{t('证据规则', 'Rules')} + {config['judge_model']}"
        run_id = run["run_id"]
        progress = run["completed"] + run["failed"]
        rows.append(
            f'<tr><td><span class="wb-run-name">{escape(name)}</span>'
            f'<span class="wb-run-id" title="{escape(run_id)}">{escape(run_id[:12])}</span></td>'
            f'<td>{escape(judge)} · {escape(config["split"])}</td>'
            f'<td class="wb-run-count">{progress} / {run["total"]}</td>'
            f'<td>{status_chip(label, kind)}</td></tr>'
        )
    st.html(
        '<div class="wb-table-wrap"><table class="wb-run-table">'
        f'<thead><tr><th scope="col">{t("回答后端", "Backend")}</th>'
        f'<th scope="col">{t("评测配置", "Judge & Split")}</th>'
        f'<th scope="col">{t("已处理", "Processed")}</th>'
        f'<th scope="col">{t("状态", "Status")}</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    )


def _go_to(page):
    st.session_state[NAV_KEY] = page


def show_overview(store, workflow):
    datasets = store.list_datasets()
    runs = store.list_runs()
    protocols, experiments = _load_sft_summary(store)
    _cards(datasets, runs, workflow.list_diagnoses(), workflow.list_repairs(), protocols, experiments)
    left, actions = st.columns([2.35, 1], gap="medium")
    with left:
        with st.container(key="wb-sft-recent"):
            render_panel_heading(
                t("最近 SFT 实验", "Recent SFT Experiments"),
                t("围绕实验标识串联协议冻结、可追溯训练、数据修订与留出比较。",
                  "Track frozen protocols, optimizer-step consumption, budgeted repairs, and holdout comparisons."),
            )
            _render_recent_experiments(experiments)
            st.button(
                t("进入 SFT 实验工作台", "Open TraceSFT Workbench"),
                key="wb-all-sft", on_click=_go_to, args=("SFT 实验",), icon=":material/science:",
            )
        with st.container(key="wb-recent"):
            render_panel_heading(
                t("最近有据问答运行", "Recent Grounded QA Runs"),
                t("按提交时间查看近期本地或远程裁判评测任务。",
                  "Inspect recent local or remote-judge grounded evaluation runs."),
            )
            _render_recent_runs(runs)
            st.button(
                t("查看所有运行", "View All Runs"),
                key="wb-all-runs", on_click=_go_to, args=("任务与运行",), icon=":material/arrow_forward:",
            )
    with actions, st.container(key="wb-actions"):
        render_panel_heading(
            t("快速操作", "Quick Actions"),
            t("直达常用实验编排与核查入口。", "Jump directly to core orchestration and auditing views."),
        )
        for destination, title, icon in (
            ("SFT 实验", t("管理 SFT 实验工作流", "Manage SFT Experiments"), ":material/science:"),
            ("数据与版本", t("登记与核查数据快照", "Inspect Data Snapshots"), ":material/database:"),
            ("任务与运行", t("提交有据评测任务", "Submit Evaluation Run"), ":material/play_arrow:"),
            ("人工复核", t("开展盲审人工复核", "Blind Human Review"), ":material/fact_check:"),
            ("诊断证据", t("检索参考库诊断证据", "Reference Diagnosis"), ":material/troubleshoot:"),
        ):
            st.button(
                title, key=f"wb-action-{destination}", on_click=_go_to, args=(destination,), icon=icon,
                type="primary" if destination == "SFT 实验" else "secondary", width="stretch",
            )
