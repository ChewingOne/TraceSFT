"""Streamlit configuration, navigation and page routing."""

import argparse
from pathlib import Path

import streamlit as st

from thesis_system.engine.workflow import Workflow
from thesis_system.storage.store import Store

from .datasets import show_datasets
from .design import install_styles, render_page_hero, render_sidebar, show_overview
from .diagnosis import show_comparison, show_diagnosis, show_repair
from .experiments import show_paired_experiment
from .i18n import LANG_KEY, SUPPORTED_LANGS, default_lang, is_en, t
from .labels import run_label
from .results import show_results
from .review import show_manual_review
from .runs import show_runs
from .sft import show_sft


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=Path(".thesis/state"))
    parser.add_argument("--lang", choices=SUPPORTED_LANGS, default=None)
    args = parser.parse_args()
    q_lang = st.query_params.get("lang")
    if q_lang in SUPPORTED_LANGS:
        st.session_state[LANG_KEY] = q_lang
    elif LANG_KEY not in st.session_state:
        st.session_state[LANG_KEY] = args.lang or default_lang()
    elif args.lang and st.session_state.get("_cli_lang_applied") != args.lang:
        st.session_state[LANG_KEY] = args.lang
        st.session_state["_cli_lang_applied"] = args.lang
    if st.query_params.get("page") == "sft" and "workbench_page" not in st.session_state:
        st.session_state["workbench_page"] = "SFT 实验"
    st.set_page_config(
        page_title="TraceSFT — Auditable LLM Fine-Tuning & Data Debugging" if is_en() else "大语言模型 SFT 实验与评测工作台",
        page_icon="🧪",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    install_styles()
    state_dir = args.state_dir.resolve()
    store = Store(state_dir)
    workflow = Workflow(store)
    pages = ["总览", "SFT 实验", "数据与版本", "任务与运行", "评测结果", "人工复核", "诊断证据", "修复与对比"]
    page = render_sidebar(pages, state_dir=state_dir)
    render_page_hero(page)
    handlers = {
        "总览": lambda: show_overview(store, workflow),
        "SFT 实验": lambda: show_sft(store),
        "数据与版本": lambda: show_datasets(store),
        "任务与运行": lambda: show_runs(store, state_dir),
        "评测结果": lambda: show_results(store),
        "人工复核": lambda: show_manual_review(store, run_label),
        "诊断证据": lambda: show_diagnosis(store, workflow),
        "修复与对比": lambda: _show_repair_and_comparison(store, workflow),
    }
    with st.container(key=f"wb-page-{pages.index(page)}"):
        handlers[page]()


def _show_repair_and_comparison(store, workflow):
    repair, experiment, comparison = st.tabs(
        [t("修复方案", "Repair Plans"), t("配对实验", "Paired Experiments"), t("运行汇总", "Run Summary")]
    )
    with repair:
        show_repair(workflow)
    with experiment:
        show_paired_experiment(store, run_label)
    with comparison:
        show_comparison(store, workflow)
