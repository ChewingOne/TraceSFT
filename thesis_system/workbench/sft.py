"""Streamlit controls for SFT inputs, local evidence inspection, and lineage auditing."""

from html import escape
import json
import shutil
import sqlite3
import tempfile
from pathlib import Path

import streamlit as st

from thesis_system.engine import sft_compare
from thesis_system.sft import data as sft_data
from thesis_system.sft import operations, training
from thesis_system.sft.experiments import ExperimentService
from thesis_system.workbench.components import download_json, evidence_cards
from thesis_system.workbench.design import (
    render_empty_state,
    render_kpi_cards,
    render_panel_heading,
    render_text_card,
    status_chip,
)
from thesis_system.workbench.i18n import is_en, t, translate_scenario
from thesis_system.workbench.sft_experiments import (
    GROUP_NAMES,
    _display_title,
    _group_names,
    _split_names,
    show_experiment_workbench,
)


ERRORS = (ValueError, OSError, RuntimeError, sqlite3.Error, KeyError, TypeError)
TARGET_NAMES = {"unit_confusion": "金额与百分比", "year_column": "年份列"}
TARGET_NAMES_EN = {"unit_confusion": "Unit Confusion", "year_column": "Year Column"}
SPLIT_DISPLAY = {"train": "训练集 (train)", "dev": "开发集 (feedback)", "test": "最终测试集 (model_test)"}
SPLIT_DISPLAY_EN = {"train": "Train (sft_train)", "dev": "Dev (feedback)", "test": "Holdout (model_test)"}


def _target_names():
    return TARGET_NAMES_EN if is_en() else TARGET_NAMES


def _split_display():
    return SPLIT_DISPLAY_EN if is_en() else SPLIT_DISPLAY


def show_sft(store):
    focus = st.query_params.get("focus")
    if focus == "lineage":
        _show_lineage_and_audit(store)
        return
    if focus == "compare":
        _show_comparison(store)
        return
    experiments, inputs, lineage, evidence = st.tabs([
        t("实验工作流", "Experiment Workflow"),
        t("数据与协议", "Data & Protocol"),
        t("谱系与防篡改审计", "Lineage & Audit"),
        t("模型对照", "Model Comparison"),
    ])
    with experiments:
        show_experiment_workbench(store)
    with inputs:
        _show_protocols(store)
        _show_intake(store)
    with lineage:
        _show_lineage_and_audit(store)
    with evidence:
        _show_comparison(store)


def _show_protocols(store):
    try:
        protocols = {item["protocol_id"]: item for item in sft_data.list_protocols(store)}
    except ERRORS as exc:
        st.error(str(exc))
        return
    targets = _target_names()
    splits = _split_display()
    with st.container(border=True):
        render_panel_heading(
            t("已冻结评测协议", "Frozen Evaluation Protocols"),
            t("查看协议锁定的三份数据快照、内容指纹与评测配置。",
              "Inspect immutable train/dev/holdout snapshots, content SHA-256 digests, and locked scoring code hashes."),
        )
        if not protocols:
            render_empty_state(t(
                "当前工作区尚无冻结协议。请在下方导入公开数据或上传 JSONL 后冻结。",
                "No frozen protocol yet. Import a verified public dataset or upload JSONL splits below.",
            ))
            return
        selected = st.selectbox(
            t("冻结协议", "Frozen Protocol"),
            protocols,
            format_func=lambda key: f"{translate_scenario(protocols[key]['scenario'])} · {key[:16]}",
        )
        protocol = protocols[selected]
        datasets = protocol["datasets"]
        judge = protocol.get("judge", {})
        judge_desc = (
            t("冻结数值评分", "Deterministic Numeric")
            if judge.get("backend") == "numeric_only"
            else f"{t('数值', 'Numeric')} + {judge.get('model', 'Judge')}"
        )
        render_kpi_cards(
            (
                (t("训练快照", "Train Snapshot"), datasets["train"]["record_count"], t("带监督答案样本", "Supervised records"), "blue"),
                (t("开发快照", "Dev Snapshot"), datasets["dev"]["record_count"], t("用于诊断与开发集锁模", "Diagnosis & dev lock"), "violet"),
                (t("留出快照", "Holdout Snapshot"), datasets["test"]["record_count"], t("仅用于最终对照", "Isolated final test"), "green"),
                (
                    t("评分方式", "Frozen Scorer"),
                    judge_desc,
                    f"{t('主目标：', 'Primary: ')}{targets.get(protocol.get('primary_target'), '—')}",
                    "amber",
                ),
            ),
            compact=True,
            aria_label=t("冻结协议摘要", "Frozen Protocol Summary"),
        )
        st.dataframe([{
            t("切分", "Split"): splits.get(split, split),
            t("题数", "Records"): dataset["record_count"],
            t("数据版本", "Dataset ID"): dataset["dataset_id"],
            t("快照 SHA-256", "Snapshot SHA-256"): dataset["snapshot_hash"],
        } for split, dataset in datasets.items()], hide_index=True, width="stretch")
        download_json(t("下载冻结协议", "Download Frozen Protocol"), protocol, "sft-protocol.json")


def _show_intake(store):
    targets = _target_names()
    with st.container(border=True):
        render_panel_heading(
            t("导入数据并冻结新协议", "Import Splits & Freeze Protocol"),
            t("支持检索已核验公开数据（TAT-QA）或上传自定义领域的三份 JSONL 与独立私有标签。",
              "Import verified public TAT-QA splits or upload custom JSONL splits with isolated private oracles."),
        )
        opt_pub = t("查找公开数据", "Verified Public Source")
        opt_up = t("上传 JSONL", "Upload Custom JSONL")
        mode = st.radio(t("训练数据来源", "Data Source"), [opt_pub, opt_up], horizontal=True)
        scenario = st.text_input(
            t("垂直场景", "Scenario"),
            value="Grounded Financial Numeric QA (TAT-QA)" if is_en() else "英文财报有据数值问答",
        )
        cache = store.root / "sft" / "sources"
        if mode == opt_pub:
            if st.button(t("检索已核验来源", "Lookup Verified Source"), icon=":material/search:"):
                try:
                    st.session_state["sft_source_lookup"] = sft_data.research_sources(scenario, cache_dir=cache)
                except ERRORS as exc:
                    st.error(str(exc))
                    return
            lookup = st.session_state.get("sft_source_lookup", {})
            if lookup.get("scenario") != scenario:
                return
            if not lookup["candidates"]:
                st.info(t("当前目录无匹配公开来源，请切换至上传入口。", "No built-in source matched; switch to Upload Custom JSONL."))
                return
            candidate = lookup["candidates"][0]
            with st.container(border=True):
                st.subheader(candidate["name"])
                st.caption(f"{candidate['language']} · {candidate['task']} · rev {candidate['revision']}")
                st.caption(t("证据字段 · ", "Evidence fields · ") + ", ".join(candidate["evidence_fields"]))
                st.link_button(t("查看许可证 · ", "License · ") + candidate["attribution"]["license"], candidate["attribution"]["license_url"])
                with st.expander(t("来源文件与原始样例", "Source Files & Raw Examples")):
                    st.json({"files": candidate["files"], "examples": candidate["examples"]})
        with st.form("sft_freeze", border=False):
            target_rules = {}
            with st.expander(t("目标错误与评测条件", "Target Errors & Evaluation Constraints")):
                col_a, col_b, col_c = st.columns(3)
                primary = col_a.selectbox(t("主指标", "Primary Target"), TARGET_NAMES, format_func=lambda k: targets.get(k, k))
                max_drop = col_b.number_input(t("非目标正确率最大降幅", "Max Non-Target Drop"), 0.0, 1.0, 0.05, step=0.01)
                judge = col_c.selectbox(
                    t("固定评分配置", "Frozen Scorer"), ["numeric_only", "deepseek-v4-pro", "deepseek-flash"],
                    format_func=lambda name: t("冻结数值评分", "Deterministic Numeric") if name == "numeric_only" else f"Numeric + {name}",
                )
                model = st.selectbox(t("锁定基座", "Locked Base Model"), [operations.PILOT_MODEL_ID, operations.BASE_MODEL_ID])
                for name, default in sft_data.TARGETS.items():
                    target_rules[name] = st.text_area(
                        f"{targets[name]} {t('判定说明', 'Definition')}", value=default,
                        key=f"sft_def_{name}", help=t("协议记录说明文字。评分使用冻结的规则实现。", "Recorded in protocol metadata."),
                    )
            if mode == opt_pub:
                train, dev, test = st.columns(3)
                counts = {
                    "train_count": train.number_input(t("训练题数", "Train Count"), 1, 5000, 32),
                    "dev_count": dev.number_input(t("开发题数", "Dev Count"), 1, 5000, 12),
                    "test_count": test.number_input(t("最终测试题数", "Holdout Count"), 1, 5000, 12),
                }
            else:
                labels = {
                    "train": t("训练数据 (sft_train)", "Train Data (sft_train)"),
                    "dev": t("开发集输入 (feedback)", "Dev Inputs (feedback)"),
                    "test": t("最终测试集输入 (model_test)", "Holdout Inputs (model_test)"),
                    "dev_gold": t("开发集私有标签", "Dev Private Oracle"),
                    "test_gold": t("最终测试集私有标签", "Holdout Private Oracle"),
                    "train_gold": t("训练复核标签（可选）", "Train Audit Oracle (Optional)"),
                }
                uploads = {}
                left_col, right_col = st.columns(2)
                for idx, (name, label) in enumerate(labels.items()):
                    target_col = left_col if idx % 2 == 0 else right_col
                    uploads[name] = target_col.file_uploader(label, type="jsonl", key=f"sft_input_{name}")
                metadata = st.file_uploader(t("来源元数据 (JSON)", "Source Metadata (JSON)"), type="json")
            submitted = st.form_submit_button(
                t("确认导入并冻结协议", "Import & Freeze Protocol") if mode == opt_pub else t("校验并冻结协议", "Validate & Freeze Protocol"),
                type="primary",
            )
        if not submitted:
            return
        try:
            options = operations.freeze_options(
                scenario=scenario, primary_target=primary, targets=target_rules,
                max_non_target_drop=max_drop, judge=judge, base_model=model,
            )
            if mode == opt_pub:
                result = operations.import_public_protocol(store, cache_dir=cache, **counts, **options)
            else:
                if metadata is None or any(upload is None for key, upload in uploads.items() if key != "train_gold"):
                    raise ValueError(t("请上传 5 份 JSONL 和来源元数据。", "Please upload all 5 JSONL files and source metadata."))
                blobs = {key: uploads[key].getvalue() for key in ("train", "dev", "test")}
                with tempfile.TemporaryDirectory() as directory:
                    for key in ("dev_gold", "test_gold", "train_gold"):
                        if uploads[key] is None:
                            continue
                        path = Path(directory) / f"{key}.jsonl"
                        path.write_bytes(uploads[key].getvalue())
                        blobs[key] = path
                    result = operations.freeze_uploads(store, blobs, source=json.loads(metadata.getvalue()), **options)
            st.success(f"{t('已冻结协议', 'Protocol frozen:')} {result['protocol_id']}")
            download_json(t("下载本次冻结协议", "Download Frozen Protocol"), result, "sft-protocol.json")
        except ERRORS as exc:
            st.error(str(exc))


def _latest_artifact(experiment, kind, *, group=None, split=None):
    for item in reversed(experiment["artifacts"]):
        if item["kind"] != kind:
            continue
        if group is not None and item.get("group") != group:
            continue
        if split is not None and item.get("split") != split:
            continue
        return item
    return None


def _latest_archive_path(experiment, *, group, split) -> Path | None:
    if arch := _latest_artifact(experiment, "archive", group=group, split=split):
        return Path(arch["path"])
    for job in reversed(experiment.get("jobs", [])):
        if (
            job.get("action") == "score"
            and job.get("status") == "completed"
            and job.get("group") == group
            and job.get("split") == split
            and (job.get("result") or {}).get("archive")
        ):
            return Path(job["result"]["archive"])
    return None


def _run_tamper_simulation(bundle_path: Path, archive_path: Path, attack: str) -> tuple[bool, str]:
    """Copy archive into a temporary directory, apply an attack, and run real verification."""
    source_out = archive_path / "output" if (archive_path / "output" / "run.json").is_file() else archive_path
    with tempfile.TemporaryDirectory() as tmp:
        copy_dir = Path(tmp) / "archive_copy"
        shutil.copytree(source_out, copy_dir)
        eval_inputs = bundle_path / "evaluation.jsonl"
        eval_arg = eval_inputs if eval_inputs.is_file() else None
        if attack == "clean":
            info = training.verify_training_artifacts(bundle_path, copy_dir, evaluation=eval_arg)
            return True, (
                f"PASS: Verified {info['optimizer_steps']} optimizer steps, "
                f"{info['supervised_tokens']:,} supervised tokens, and byte-exact manifest."
            )
        if attack == "trailing_newline":
            run_file = copy_dir / "run.json"
            run_file.write_bytes(run_file.read_bytes() + b"\n")
        elif attack == "swap_first_two_samples":
            steps_file = copy_dir / "steps.jsonl"
            cons_file = copy_dir / "consumption.jsonl"
            steps = training.read_jsonl(steps_file)
            cons = training.read_jsonl(cons_file)
            if len(steps[0]["samples"]) >= 2 and len(cons) >= 2:
                steps[0]["samples"][0], steps[0]["samples"][1] = steps[0]["samples"][1], steps[0]["samples"][0]
                cons[0], cons[1] = cons[1], cons[0]
            steps_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in steps) + "\n", encoding="utf-8")
            cons_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in cons) + "\n", encoding="utf-8")
            training.write_artifact_manifest(copy_dir)
        elif attack == "zero_weight_delta":
            run_file = copy_dir / "run.json"
            run_data = json.loads(run_file.read_text(encoding="utf-8"))
            run_data["final_adapter_weights_sha256"] = run_data["lora_initialization_sha256"]
            run_file.write_text(json.dumps(run_data, ensure_ascii=False, indent=2), encoding="utf-8")
            training.write_artifact_manifest(copy_dir)
        elif attack == "token_plus_one":
            run_file = copy_dir / "run.json"
            run_data = json.loads(run_file.read_text(encoding="utf-8"))
            run_data["supervised_tokens"] = int(run_data["supervised_tokens"]) + 1
            run_file.write_text(json.dumps(run_data, ensure_ascii=False, indent=2), encoding="utf-8")
            training.write_artifact_manifest(copy_dir)
        try:
            training.verify_training_artifacts(bundle_path, copy_dir, evaluation=eval_arg)
            return True, "Unexpected pass"
        except Exception as exc:
            raw_err = str(exc)
            en_explain = {
                "trailing_newline": "Byte-level manifest SHA-256 mismatch on run.json (trailing newline detected).",
                "swap_first_two_samples": "Deterministic seed-ordered Step-1 consumption sequence mismatch (forged manifest bypassed byte check, caught at semantic window replay).",
                "zero_weight_delta": "No physical LoRA weight update recorded (final_adapter_weights_sha256 == lora_initialization_sha256).",
                "token_plus_one": "Run-level supervised_tokens sum disagrees with per-sample consumption.jsonl receipts.",
            }
            return False, (en_explain.get(attack, raw_err) if is_en() else raw_err)


def _show_lineage_and_audit(store):
    service = ExperimentService(store)
    groups = _group_names()
    try:
        listed = service.list_experiments()
    except ERRORS as exc:
        st.error(str(exc))
        return
    if not listed:
        render_empty_state(t(
            "当前工作区尚无 SFT 实验。创建并完成训练后可在此执行反向谱系追查、防篡改演练与同预算策略对比。",
            "No SFT experiments found in this workspace yet.",
        ))
        return
    by_id = {item["experiment_id"]: item for item in listed}
    exp_id = st.selectbox(
        t("选择审计实验", "Select Experiment to Audit"),
        by_id,
        key="sft_audit_exp_picker",
        format_func=lambda k: f"{_display_title(by_id[k]['title'])} · {k[:18]}",
    )
    experiment = service.get_experiment(exp_id)
    if not experiment.get("protocol_id"):
        render_empty_state(t("该实验尚未绑定冻结协议。", "Experiment has no bound frozen protocol."))
        return
    protocol = sft_data.load_protocol(store, experiment["protocol_id"])

    # --- Panel A: Budgeted Strategy Showdown (Scenario 2) ---
    diag_art = _latest_artifact(experiment, "diagnosis")
    gq_plan_art = _latest_artifact(experiment, "repair_plan", group="general_quality")
    dg_plan_art = _latest_artifact(experiment, "repair_plan", group="diagnosis")
    gq_pub_art = _latest_artifact(experiment, "publication", group="general_quality")
    dg_pub_art = _latest_artifact(experiment, "publication", group="diagnosis")

    with st.container(border=True):
        render_panel_heading(
            t("同预算双策略数据清洗对比（Scenario 2）", "Budgeted Data Debugging Showdown (Scenario 2)"),
            t(
                "在同一经验证已消费训练池与相同审核预算下，对比静态质检与开发反馈诊断的候选分流、算式复演证据与子快照谱系。",
                "Compare Static Quality vs. Diagnosis-Guided ranking over the identical optimizer-consumed pool and fixed audit budget B.",
            ),
        )
        if gq_plan_art and dg_plan_art and gq_pub_art and dg_pub_art:
            gq_plan = json.loads(Path(gq_plan_art["path"]).read_text(encoding="utf-8"))
            dg_plan = json.loads(Path(dg_plan_art["path"]).read_text(encoding="utf-8"))
            gq_pub = json.loads(Path(gq_pub_art["path"]).read_text(encoding="utf-8"))
            dg_pub = json.loads(Path(dg_pub_art["path"]).read_text(encoding="utf-8"))
            gq_ids = {row["sample_id"] for row in gq_plan.get("reviews", [])}
            dg_ids = {row["sample_id"] for row in dg_plan.get("reviews", [])}
            overlap = len(gq_ids & dg_ids)
            budget = gq_plan["budget"]
            render_kpi_cards(
                (
                    (t("共享审核预算 B", "Shared Budget B"), budget, t(f"已消费池 {gq_plan['eligible_count']} 条", f"Consumed pool: {gq_plan['eligible_count']} records"), "blue"),
                    (t("两策略候选重叠", "Queue Overlap"), f"{overlap}/{budget}", t("显著候选分流", "Distinct candidate prioritization"), "violet"),
                    (t("常规修复补丁", "Static Repair Patches"), gq_pub["patch_count"], t(f"自动 {len(gq_plan['patches'])} + 人工 {gq_pub['patch_count'] - len(gq_plan['patches'])}", f"{len(gq_plan['patches'])} auto + {gq_pub['patch_count'] - len(gq_plan['patches'])} human"), "green"),
                    (t("诊断优先补丁", "Diagnosis Repair Patches"), dg_pub["patch_count"], t(f"自动 {len(dg_plan['patches'])} + 人工 {dg_pub['patch_count'] - len(dg_plan['patches'])}", f"{len(dg_plan['patches'])} auto + {dg_pub['patch_count'] - len(dg_plan['patches'])} human"), "amber"),
                ),
                compact=True,
                aria_label=t("同预算清洗对比", "Budgeted Repair Comparison"),
            )
            strat_choice = st.radio(
                t("检视已发布子快照补丁证据", "Inspect Published Child Snapshot Patches"),
                ("diagnosis", "general_quality"),
                horizontal=True,
                format_func=lambda k: groups.get(k, k),
                key="sft_audit_patch_strat",
            )
            pub = dg_pub if strat_choice == "diagnosis" else gq_pub
            patches = pub.get("patches", [])
            if patches:
                patch_by_id = {p["sample_id"]: p for p in patches}

                def _patch_method_tag(p: dict) -> str:
                    method = (p.get("verification") or {}).get("method")
                    if method == "replay_published_arithmetic":
                        return "formula-replay"
                    if method == "year_column_arithmetic":
                        return "year-column-table"
                    if method == "human_review":
                        return "human-review"
                    return method or "human-review"

                chosen_sid = st.selectbox(
                    t("选择补丁样本", "Select Verified Patch Record"),
                    list(patch_by_id),
                    key="sft_audit_patch_sample",
                    format_func=lambda sid: (
                        f"{sid} · {', '.join(patch_by_id[sid].get('target_errors') or ['format_noise'])} "
                        f"({_patch_method_tag(patch_by_id[sid])})"
                    ),
                )
                patch = patch_by_id[chosen_sid]
                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    render_text_card(t("修订前（父快照）", "Before Patch (Parent Snapshot)"), patch["before"])
                    st.caption(f"before_sha256: `{patch['before_sha256'][:24]}…`")
                with c2:
                    render_text_card(t("修订后（子快照）", "After Patch (Child Snapshot)"), patch["after"], answer=True)
                    st.caption(f"after_sha256: `{patch['after_sha256'][:24]}…`")
                ver = patch.get("verification") or {}
                method = ver.get("method")
                if method == "replay_published_arithmetic":
                    st.success(
                        t("40 位十进制算式复演通过：", "40-Digit Formula AST Replay Verified: ")
                        + f"`{ver.get('formula')}` → `{ver.get('recomputed')}` "
                        + (f"(percent_ratio_scaled={ver.get('percent_ratio_scaled')})" if "percent_ratio_scaled" in ver else "")
                    )
                elif method == "year_column_arithmetic":
                    tr = ver.get("trace") or {}
                    bef = tr.get("before") or {}
                    aft = tr.get("after") or {}
                    row_lbl = tr.get("row_label") or "table row"
                    op = tr.get("operation") or "arithmetic"
                    diff = tr.get("difference")
                    scale = f" {tr['scale']}" if tr.get("scale") else ""
                    ev_id = tr.get("evidence_id") or "table"
                    st.success(
                        t("表格年份列定位与重算核验通过：", "Year-Column Table Arithmetic Verified: ")
                        + f'row `"{row_lbl}"` · `{bef.get("year")}` ({bef.get("cell")}) → `{aft.get("year")}` ({aft.get("cell")}) '
                        + f"· {op} = `{diff}{scale}` · evidence=`{ev_id}`"
                    )
                else:
                    reviewer = ver.get("reviewer") or patch.get("reviewer") or "author-evidence-audit"
                    ev_ids = [e.get("evidence_id") for e in (patch.get("evidence") or []) if isinstance(e, dict) and e.get("evidence_id")]
                    ev_str = f" · evidence=`{', '.join(ev_ids[:3])}`" if ev_ids else ""
                    st.info(f"{t('有据人工复核补丁', 'Evidence-Backed Human Review')} · reviewer=`{reviewer}`{ev_str}")
        else:
            render_empty_state(t("尚未完成双策略修复发布。", "Both budgeted repair publications are not yet present."))

    # --- Panel B: Reverse Optimizer-Step Lineage & Tamper-Evident Audit (Scenario 1) ---
    col_trace, col_tamper = st.columns([1.25, 1], gap="medium")
    with col_trace, st.container(border=True):
        render_panel_heading(
            t("反向优化器步谱系追查（Scenario 1）", "Reverse Optimizer-Step Lineage Tracer (Scenario 1)"),
            t("给定留出评测归档与指定训练样本，核验适配器哈希、源训练运行、快照谱系与确切优化器步号。",
              "Given a holdout evaluation archive and training row ID, verify the locked adapter hash, source training run, snapshot lineage, and exact optimizer steps."),
        )
        arm = st.selectbox(
            t("选择模型组", "Select Model Arm"),
            ("diagnosis", "general_quality", "original"),
            format_func=lambda k: groups.get(k, k),
            key="sft_trace_arm",
        )
        dev_bundle_art = _latest_artifact(experiment, "bundle", group=arm, split="feedback")
        dev_arch_path = _latest_archive_path(experiment, group=arm, split="feedback")
        test_bundle_art = _latest_artifact(experiment, "bundle", group=arm, split="model_test")
        test_arch_path = _latest_archive_path(experiment, group=arm, split="model_test")
        if dev_arch_path and test_arch_path and test_bundle_art:
            cons_root = dev_arch_path
            cons_root = cons_root / "output" if (cons_root / "output" / "consumption.jsonl").is_file() else cons_root
            consumed_rows = training.read_jsonl(cons_root / "consumption.jsonl")
            unique_sids = list(dict.fromkeys(r["sample_id"] for r in consumed_rows))
            # Put patched samples first if available
            pub_art = _latest_artifact(experiment, "publication", group=arm)
            patched_ids = []
            if pub_art:
                patched_ids = [p["sample_id"] for p in json.loads(Path(pub_art["path"]).read_text(encoding="utf-8")).get("patches", [])]
            ordered_sids = [sid for sid in patched_ids if sid in unique_sids] + [sid for sid in unique_sids if sid not in set(patched_ids)]
            trace_sid = st.selectbox(
                t("选择已消费训练样本 ID", "Select Consumed Training Sample ID"),
                ordered_sids[:40],
                key="sft_trace_sid",
                format_func=lambda sid: f"{sid} {'[PATCHED]' if sid in set(patched_ids) else ''}",
            )
            try:
                traced = operations.trace_archive(
                    store,
                    protocol,
                    Path(test_bundle_art["path"]),
                    test_arch_path,
                    training_archive=dev_arch_path,
                    sample_id=trace_sid,
                )
                cons = traced.get("consumption") or []
                step_nums = [row["optimizer_step"] for row in cons]
                tok_sum = sum(row["supervised_tokens"] for row in cons)
                rec_hash = cons[0].get("source_record_sha256") if cons else traced.get("snapshot_sha256", "—")
                parent_id = (traced.get("parent_ids") or ["—"])[0]
                st.html(
                    '<div class="wb-table-wrap"><table class="wb-run-table">'
                    f'<thead><tr><th>{t("谱系节点", "Provenance Hop")}</th><th>{t("已核验标识 / 事实", "Verified Identity / Fact")}</th></tr></thead>'
                    '<tbody>'
                    f'<tr><td><strong>1. Holdout Archive</strong></td><td class="wb-mono-cell">{escape(traced["run_id"])} ({escape(traced["mode"])})</td></tr>'
                    f'<tr><td><strong>2. Adapter SHA-256</strong></td><td class="wb-mono-cell">{escape((traced.get("adapter_sha256") or "—")[:28])}…</td></tr>'
                    f'<tr><td><strong>3. Source Training Run</strong></td><td class="wb-mono-cell">{escape(traced["source_training_run_id"])} ({traced["optimizer_steps"]} steps · {traced["supervised_tokens"]:,} tok)</td></tr>'
                    f'<tr><td><strong>4. Child → Parent</strong></td><td class="wb-mono-cell">{escape(traced["train_dataset_id"][:16])}… ← {escape(parent_id[:16])}…</td></tr>'
                    f'<tr><td><strong>5. Optimizer Steps</strong></td><td class="wb-mono-cell">steps {escape(str(step_nums))} · {tok_sum} supervised tok ({len(cons)} epochs)</td></tr>'
                    f'<tr><td><strong>6. Source Record Hash</strong></td><td class="wb-mono-cell">{escape(rec_hash[:28])}…</td></tr>'
                    '</tbody></table></div>'
                )
                if traced.get("repair_publications"):
                    pub_ids = ", ".join(p["publication_id"][:18] + "…" for p in traced["repair_publications"])
                    st.caption(f"{t('关联子版本发布：', 'Linked Child Publication(s):')} `{pub_ids}`")
            except ERRORS as exc:
                st.error(str(exc))
        else:
            render_empty_state(t("缺少该模型组的完整开发+留出归档。", "Missing paired dev + holdout archives for this model arm."))

    with col_tamper, st.container(border=True):
        render_panel_heading(
            t("实时防篡改校验演练（Scenario 1）", "Live Tamper-Evident Audit Simulator (Scenario 1)"),
            t("只读复制真实训练归档至临时沙箱，注入隐蔽篡改并实时运行验证器。",
              "Clones the real training archive into a temp sandbox (read-only), injects a tamper attack, and runs the live verifier."),
        )
        attack_labels = {
            "swap_first_two_samples": t("对调步 1 前两条样本顺序（并伪造清单）", "Swap Step-1 First 2 Samples (+ Forged Manifest)"),
            "zero_weight_delta": t("令初末 LoRA 权重散列相等（并伪造清单）", "Zero LoRA Weight Hash Delta (+ Forged Manifest)"),
            "token_plus_one": t("将总监督词元数加 1（并伪造清单）", "Perturb Supervised Tokens +1 (+ Forged Manifest)"),
            "trailing_newline": t("在 run.json 末尾追加单个换行符", "Append 1 Trailing Newline to run.json"),
            "clean": t("正向对照（未作任何改动）", "Positive Control (Untampered Archive)"),
        }
        attack = st.selectbox(
            t("选择篡改向量", "Select Tamper Vector"),
            list(attack_labels),
            format_func=attack_labels.__getitem__,
            key="sft_tamper_attack",
        )
        if st.button(t("在沙箱中执行实时校验", "Run Live Verification in Sandbox"), type="primary", key="sft_tamper_btn"):
            if dev_bundle_art and dev_arch_path:
                ok, msg = _run_tamper_simulation(Path(dev_bundle_art["path"]), dev_arch_path, attack)
                st.session_state["sft_tamper_result"] = (attack, ok, msg)
        if res := st.session_state.get("sft_tamper_result"):
            _, ok, msg = res
            if ok:
                st.success(msg)
            else:
                st.error(f"{t('防篡改拦截成功：', 'TAMPER DETECTED & REJECTED:')} {msg}")


def _show_comparison(store):
    groups = _group_names()
    targets = _target_names()
    splits = _split_names()
    service = ExperimentService(store)
    result = None
    samples = {}

    with st.container(border=True):
        render_panel_heading(
            t("四组模型逐题对照", "4-Arm Paired Model Comparison"),
            t(
                "可直接加载本工作区已归档的四组对照，或手动上传四组独立评分报告与开发锁模记录。",
                "Load a verified persisted 4-arm comparison directly from the workspace, or upload independent score reports manually.",
            ),
        )
        source_opt_persisted = t("从已归档实验直接加载", "Load from Persisted Experiment")
        source_opt_upload = t("手动上传评分 JSON", "Upload Report JSONs Manually")
        load_mode = st.radio(
            t("对照数据来源", "Comparison Source"),
            (source_opt_persisted, source_opt_upload),
            horizontal=True,
            key="sft_compare_load_mode",
        )
        if load_mode == source_opt_persisted:
            listed = service.list_experiments()
            if not listed:
                render_empty_state(t("暂无已归档实验。", "No persisted experiments available."))
                return
            exp_map = {item["experiment_id"]: item for item in listed}
            col_e, col_s = st.columns([2.2, 1])
            chosen_exp_id = col_e.selectbox(
                t("选择实验", "Experiment"),
                exp_map,
                key="sft_cmp_exp",
                format_func=lambda k: f"{_display_title(exp_map[k]['title'])} · {k[:16]}",
            )
            chosen_split = col_s.selectbox(
                t("评测切分", "Split"),
                ("model_test", "feedback"),
                key="sft_cmp_split",
                format_func=lambda k: splits.get(k, k),
            )
            experiment = service.get_experiment(chosen_exp_id)
            cmp_art = _latest_artifact(experiment, "comparison", split=chosen_split)
            if not cmp_art or not Path(cmp_art["path"]).is_file():
                render_empty_state(t("所选切分暂无已归档四组对照报告。", "No archived comparison report for the selected split."))
                return
            try:
                result = json.loads(Path(cmp_art["path"]).read_text(encoding="utf-8"))
                protocol = sft_data.load_protocol(store, result["protocol_id"])
                samples = {item["sample_id"]: item for item in operations._frozen_eval(store, protocol, result["split"])}
            except ERRORS as exc:
                st.error(str(exc))
                return
        else:
            files = {}
            row1 = st.columns(2)
            row2 = st.columns(2)
            slots = [row1[0], row1[1], row2[0], row2[1]]
            for slot, group in zip(slots, sft_compare.GROUPS):
                files[group] = slot.file_uploader(
                    f"{groups[group]} {t('评分报告', 'Score Report')}", type="json", key=f"sft_compare_{group}",
                )
            activation_file = st.file_uploader(
                t("开发集模型锁定记录（最终测试必填）", "Dev Model Lock Record (required for model_test)"),
                type="json", key="sft_activation",
            )
            if any(file is None for file in files.values()):
                render_empty_state(t(
                    "上传基座、原始 SFT、常规修复与诊断优先四组评分 JSON 后，将自动展开聚合指标、同预算审核记录与逐题对照。",
                    "Upload all four score report JSONs (Base, Original, Static Repair, Diagnosis Repair) to inspect paired metrics.",
                ))
                return
            try:
                reports = {group: json.loads(file.getvalue()) for group, file in files.items()}
                protocol = sft_data.load_protocol(store, reports["base"]["protocol_id"])
                activation = json.loads(activation_file.getvalue()) if activation_file else None
                if reports["base"]["split"] == "model_test":
                    operations.verify_activation(store, protocol["protocol_id"], activation)
                result = sft_compare.compare_reports(reports, activation=activation)
                result["training_evidence"] = operations.comparison_training_evidence(
                    store, protocol, reports, selection=activation if result["split"] == "model_test" else None,
                )
                samples = {item["sample_id"]: item for item in operations._frozen_eval(store, protocol, result["split"])}
            except ERRORS as exc:
                st.error(str(exc))
                return

    diff = result.get("diagnosis_minus_general_quality", {})
    num_delta = diff.get("numeric_correct_rate")
    non_target_delta = diff.get("non_target_numeric_correct_rate")
    render_kpi_cards(
        (
            (t("配对题目", "Paired Questions"), result["pair_count"], f"{t('切分：', 'Split: ')}{splits.get(result['split'], result['split'])}", "blue"),
            (t("全题正确率差", "Accuracy Delta"), "—" if num_delta is None else f"{num_delta:+.1%}", t("诊断优先 − 常规修复", "Diagnosis − Static Repair"), "green"),
            (t("非目标正确率差", "Non-Target Delta"), "—" if non_target_delta is None else f"{non_target_delta:+.1%}", t("监控非目标退化", "Guards non-target drift"), "violet"),
            (
                t("锁定状态", "Activation Lock"),
                t("已核验", "Verified") if result.get("activation_id") else t("开发集对照", "Dev Split"),
                (result.get("activation_id") or t("未进入留出", "Pre-holdout"))[:16],
                "amber",
            ),
        ),
        compact=True,
        aria_label=t("四组模型对照摘要", "4-Arm Comparison Summary"),
    )

    with st.container(border=True):
        render_panel_heading(t("各组评分与同预算审核证据", "Per-Arm Metrics & Same-Budget Repair Provenance"))
        st.dataframe([{
            t("模型组", "Model Arm"): groups[group],
            t("数值正确", "Numeric Correct"): f"{metrics['numeric']['correct']}/{metrics['numeric']['total']} ({metrics['numeric']['correct_over_total']:.1%})",
            t("数值待定", "Unresolved"): metrics["numeric"]["unresolved"],
            t("生成失败", "Tech Fail"): metrics["generation_technical_failures"],
            **{
                targets[name]: (
                    f"{target['errors']}/{target['applicable']} "
                    f"(unres {target['unresolved']}, r_U={'—' if target.get('upper_bound') is None else format(target['upper_bound'], '.2%')})"
                )
                for name, target in metrics["target_errors"].items()
            },
        } for group, metrics in result["group_metrics"].items()], hide_index=True, width="stretch")
        if result.get("training_evidence", {}).get("repairs"):
            st.dataframe([{
                t("模型组", "Strategy"): groups[group],
                t("审核数", "Reviewed"): values["reviewed_count"],
                t("修复数", "Patches"): values["patch_count"],
                t("审核预算", "Budget B"): values["budget"],
                t("发布 ID", "Publication ID"): values["publication_id"],
            } for group, values in result["training_evidence"]["repairs"].items()], hide_index=True, width="stretch")
        if trans := result.get("numeric_transitions"):
            chips = " ".join(status_chip(f"{k}: {v}", "good" if "-> pass" in k and not k.startswith("pass") else ("bad" if "pass ->" in k and not k.endswith("pass") else "neutral")) for k, v in trans.items() if v)
            st.html(f'<div class="wb-pill-row"><strong>{escape(t("逐题迁移（常规 → 诊断）：", "Paired Transitions (Static → Diagnosis):"))}</strong> {chips}</div>')

    with st.container(border=True):
        render_panel_heading(t("逐题回答与原始资料对照", "Per-Question 4-Arm Responses & Frozen Financial Evidence"))
        by_id = {item["sample_id"]: item for item in result["items"]}
        # Highlight interesting divergent cases first (e.g., where diagnosis and general_quality differ)
        divergent = [
            sid for sid, row in by_id.items()
            if row["groups"]["general_quality"]["numeric"]["status"] != row["groups"]["diagnosis"]["numeric"]["status"]
            or row["groups"]["original"]["numeric"]["status"] != row["groups"]["diagnosis"]["numeric"]["status"]
        ]
        ordered_q = divergent + [sid for sid in by_id if sid not in set(divergent)]
        sample = st.selectbox(
            t("逐题对照", "Inspect Question"),
            ordered_q,
            format_func=lambda sample_id: (
                f"{'[DIFF] ' if sample_id in set(divergent) else ''}"
                f"{sample_id[:14]} · {samples[sample_id]['question']}"
            ),
        )
        with st.expander(t("冻结的原始资料", "Frozen Financial Context & Table")):
            evidence_cards(samples[sample]["context"])
        cols = st.columns(2, gap="medium")
        for idx, (group, item) in enumerate(by_id[sample]["groups"].items()):
            verdict = item["numeric"]["status"]
            with cols[idx % 2], st.expander(f"{groups[group]} · [{verdict}]", expanded=group in {"general_quality", "diagnosis"}):
                render_text_card(
                    t("模型输出", "Model Output") if item["response"] else t("执行异常", "Execution Error"),
                    item["response"] or item["error"],
                    answer=bool(item["response"]),
                )
                reason_raw = item["numeric"]["reason"]
                reason_en_map = {
                    "归一化数值一致": "Normalized numeric value & unit match ground truth",
                    "归一化数值不一致": "Normalized numeric value or unit scale mismatch",
                    "未提取到可判定数值": "No parseable final numeric answer extracted",
                }
                st.caption(reason_en_map.get(reason_raw, reason_raw) if is_en() else reason_raw)
        download_json(t("下载逐题对照报告", "Download Paired Comparison JSON"), result, "sft-comparison.json")
