"""Lightweight bilingual (zh/en) localization helpers for the TraceSFT workbench."""

from __future__ import annotations

import os

import streamlit as st


LANG_ENV = "THESIS_UI_LANG"
LANG_KEY = "workbench_lang"
SUPPORTED_LANGS = ("zh", "en")

PAGE_LABELS_EN = {
    "总览": "Overview",
    "SFT 实验": "SFT Experiments",
    "数据与版本": "Datasets & Snapshots",
    "任务与运行": "Evaluation Runs",
    "评测结果": "Evaluation Results",
    "人工复核": "Manual Review",
    "诊断证据": "Reference Diagnosis",
    "修复与对比": "Repair & Paired Eval",
}

PAGE_CONTENT_EN = {
    "总览": (
        "TraceSFT Workbench",
        "End-to-end provenance tracking, optimizer-step lineage, and budgeted data debugging for LLM supervised fine-tuning.",
        "Research Workspace Overview",
    ),
    "SFT 实验": (
        "TraceSFT Experiment Workbench",
        "Connect protocol freezing, auditable QLoRA training, optimizer-step provenance, budgeted data repair, and holdout comparison.",
        "Auditable SFT Pipeline",
    ),
    "数据与版本": (
        "Datasets & Immutable Snapshots",
        "Inspect content-addressed training, development, and holdout snapshots with parent-child versioning lineage.",
        "Snapshots & Lineage",
    ),
    "任务与运行": (
        "Grounded QA Runs",
        "Submit grounded QA evaluation jobs, monitor execution progress, and re-judge archived model responses.",
        "Evaluation Execution",
    ),
    "评测结果": (
        "Per-Sample Evaluation Results",
        "Audit responses, evidence citations, deterministic monetary difference checks, and execution attempt history.",
        "Per-Item Inspection",
    ),
    "人工复核": (
        "Blind Human Review",
        "Review model responses against frozen source evidence while hiding machine verdicts and computing agreement.",
        "Human Audit & Agreement",
    ),
    "诊断证据": (
        "Reference QA Diagnosis",
        "Retrieve candidate reference records for failed evaluations with verifiable source passages.",
        "Reference Retrieval",
    ),
    "修复与对比": (
        "Repair & Paired Comparison",
        "Inspect budgeted repair proposals, child dataset publications, and paired model evaluations.",
        "Versioning & Pairing",
    ),
}

SCENARIO_EN = {
    "英文财报有据数值问答": "Grounded Financial Numeric QA (TAT-QA)",
    "英文财报数值问答": "Grounded Financial Numeric QA (TAT-QA)",
    "英文财报有据数值问答（受控缺陷注入正式对照）": "TAT-QA Controlled Defect Protocol",
}


def default_lang() -> str:
    raw = os.environ.get(LANG_ENV, "zh").strip().lower()
    return "en" if raw.startswith("en") else "zh"


def current_lang() -> str:
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx
        if get_script_run_ctx() is not None:
            stored = st.session_state.get(LANG_KEY)
            if stored in SUPPORTED_LANGS:
                return stored
    except Exception:
        pass
    return default_lang()


def is_en() -> bool:
    return current_lang() == "en"


def t(zh: str, en: str) -> str:
    return en if is_en() else zh


def pick(zh_map: dict, en_map: dict, key, default="—"):
    mapping = en_map if is_en() else zh_map
    return mapping.get(key, key) if key else default


def translate_scenario(text: str | None) -> str:
    if not text:
        return "—"
    if is_en():
        return SCENARIO_EN.get(text, text)
    return text
