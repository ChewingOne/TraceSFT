"""Dataset registration and snapshot inspection."""

import streamlit as st

from thesis_system.storage.store import Store

from .components import evidence_cards as show_evidence
from .design import render_empty_state, render_kpi_cards, render_panel_heading, render_text_card
from .labels import ROLE_NAMES, SERVICE_ERRORS, dataset_label


def show_datasets(store: Store) -> None:
    datasets = store.list_datasets()
    with st.expander("登记数据版本", expanded=not datasets, icon=":material/upload_file:"):
        with st.form("register_dataset", clear_on_submit=True, border=False):
            role = st.selectbox("文件角色", ("eval_input", "reference_qa"), format_func=ROLE_NAMES.__getitem__)
            upload = st.file_uploader("选择 JSONL 文件", type="jsonl")
            if st.form_submit_button("校验并登记", type="primary"):
                if upload is None:
                    st.warning("请选择 JSONL 文件。")
                else:
                    try:
                        added = store.register_bytes(upload.getvalue(), role)
                        datasets = store.list_datasets()
                        st.success(f"已登记 {dataset_label(added)}。")
                    except SERVICE_ERRORS as exc:
                        st.error(str(exc))
    if not datasets:
        render_empty_state("尚未登记数据版本。请点击上方「登记数据版本」导入评测输入或参考问答 JSONL，或在「SFT 实验」冻结训练数据。")
        return

    with st.container(border=True):
        render_panel_heading("快照选择与谱系概览", "按数据角色浏览不可变快照的内容指纹与父版本来源。")
        roles = {dataset["role"] for dataset in datasets}
        scope, version = st.columns([1, 3])
        selected_role = scope.selectbox(
            "文件角色筛选", ["all", *sorted(roles)], format_func=lambda key: ROLE_NAMES.get(key, "全部角色"),
        )
        lookup = {
            dataset["dataset_id"]: dataset for dataset in reversed(datasets)
            if selected_role in {"all", dataset["role"]}
        }
        dataset_id = version.selectbox("数据版本", list(lookup), format_func=lambda key: dataset_label(lookup[key]))
        dataset = store.get_dataset(dataset_id)
        try:
            records = store.read_records(dataset_id)
        except SERVICE_ERRORS as exc:
            st.error(str(exc))
            return
        sources = sorted({record["source"]["dataset"] for record in records})
        parents = dataset.get("parents", ())
        render_kpi_cards(
            (
                ("样本总数", dataset["record_count"], ROLE_NAMES.get(dataset["role"], dataset["role"]), "blue"),
                ("数据切分", len(dataset["splits"]), " · ".join(dataset["splits"]), "violet"),
                ("数据来源", sources[0] if len(sources) == 1 else f"{len(sources)} 个来源", "内容寻址不可变快照", "green"),
                ("派生谱系", len(parents), "包含父快照记录" if parents else "根快照版本", "amber"),
            ),
            compact=True,
            aria_label="快照统计",
        )
        with st.expander("版本指纹与谱系", icon=":material/fingerprint:"):
            st.caption("数据版本 ID")
            st.code(dataset_id, language=None)
            st.caption("快照 SHA-256")
            st.code(dataset["snapshot_hash"], language=None)
            for parent_id in parents:
                st.caption("父快照")
                st.code(parent_id, language=None)

    with st.container(border=True):
        render_panel_heading("逐条样本检视", "按关键词或切分检索快照记录，核对问题、已登记回答与原始资料。")
        search, split_filter = st.columns([3, 1])
        query = search.text_input("搜索样本", placeholder="输入题目关键词或样本 ID").strip().casefold()
        split = split_filter.selectbox("切分筛选", ["all", *dataset["splits"]], format_func=lambda key: "全部切分" if key == "all" else key)
        matched = {
            row["sample_id"]: row for row in records
            if split in {"all", row["split"]} and query in f"{row['sample_id']} {row['question']}".casefold()
        }
        if not matched:
            render_empty_state("当前筛选条件下无匹配样本，请调整关键词或切分范围。")
            return
        st.caption(f"匹配 {len(matched)} / {len(records)} 条样本")
        sample_id = st.selectbox("选择样本", matched, format_func=lambda key: f"{key} · {matched[key]['question'][:48]}")
        sample = matched[sample_id]
        left, right = st.columns(2, gap="medium")
        with left, st.container(border=True):
            render_panel_heading("问题与监督内容", f"{sample['source']['dataset']} · {sample['split']} · {sample['task']}")
            render_text_card("问题", sample["question"])
            if "answer" in sample:
                render_text_card("已登记回答", sample["answer"], answer=True)
        with right, st.container(border=True):
            render_panel_heading("原始资料依据", f"共 {len(sample['context'])} 段关联材料")
            show_evidence(sample["context"])
