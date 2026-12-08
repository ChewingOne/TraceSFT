"""Evaluation submission, worker launch and run history."""

import subprocess
import sys
from pathlib import Path
from shlex import join

import streamlit as st

from thesis_system import PROJECT_ROOT
from thesis_system.engine.deepseek_judge import DEFAULT_MODEL, MODELS
from thesis_system.engine.verification import is_verification
from thesis_system.storage.store import Store

from .components import status_badge
from .design import render_empty_state, render_kpi_cards, render_panel_heading
from .labels import BACKEND_NAMES, SERVICE_ERRORS, STATUS_NAMES, dataset_label, run_label

JUDGE_CHOICES = {
    **{model: f"证据规则 + DeepSeek API（{model}）" for model in MODELS},
    "rules": "仅证据规则", "local": "证据规则 + 本地 Qwen3-0.6B",
}


def judge_options(choice: str) -> dict:
    if choice in MODELS:
        return {"judge_mode": "hybrid", "judge_backend": "deepseek", "judge_model": choice}
    return {"judge_mode": "hybrid" if choice == "local" else "rules", "judge_backend": "local"}


def show_runs(store: Store, state_dir: Path) -> None:
    datasets = {
        row["dataset_id"]: row for row in store.list_datasets() if row["role"] == "eval_input"
    }
    with st.container(border=True):
        render_panel_heading("提交有据问答评测任务", "选择评测输入版本、切分及裁判方式；重复提交相同配置将自动幂等复用。")
        if datasets:
            dataset_id = st.selectbox(
                "评测输入版本", list(datasets), format_func=lambda key: dataset_label(datasets[key])
            )
            splits = list(datasets[dataset_id]["splits"])
            with st.form("create_run", border=False):
                default = splits.index("tune") if "tune" in splits else 0
                c1, c2 = st.columns(2)
                split = c1.selectbox("评测切分", splits, index=default, key=f"split_{dataset_id}")
                provider = c2.selectbox("回答后端", list(BACKEND_NAMES), format_func=BACKEND_NAMES.__getitem__)
                c3, c4 = st.columns([2, 1])
                judge_choice = c3.selectbox(
                    "模型评测方式", list(JUDGE_CHOICES), format_func=JUDGE_CHOICES.__getitem__,
                    index=list(JUDGE_CHOICES).index(DEFAULT_MODEL),
                )
                max_tokens = c4.number_input("模型生成长度上限", min_value=1, max_value=2048, value=384)
                st.caption("DeepSeek API 裁判接收待评题目的资料、问题与原答。worker 从环境读取 DEEPSEEK_API_KEY。样例规则基线和受控坏例使用本地规则。")
                if st.form_submit_button("提交评测任务", type="primary"):
                    try:
                        config = {"provider": provider, "split": split}
                        if provider == "mlx-smoke":
                            config.update(max_tokens=max_tokens, **judge_options(judge_choice))
                        run = store.create_run(dataset_id, config)
                        st.session_state["run_picker"] = run["run_id"]
                        st.success(f"任务 {run['run_id']} 已登记。")
                    except SERVICE_ERRORS as exc:
                        st.error(str(exc))
        else:
            render_empty_state("在「数据与版本」页登记评测输入后即可创建评测任务。")

    worker_command = [sys.executable, "-m", "thesis_system", "--state-dir", str(state_dir), "worker"]
    runs = store.list_runs()
    with st.container(border=True):
        render_panel_heading("后台执行与任务控制", "启动本地 worker 消费排队任务，或查看已登记运行的状态与复评入口。")
        actions = st.columns([1.2, 1, 3.8])
        if actions[0].button(
            "启动处理", disabled=not any(run["status"] == "queued" for run in runs),
            type="primary" if any(run["status"] == "queued" for run in runs) else "secondary",
            icon=":material/play_arrow:",
        ):
            try:
                with (state_dir / "worker.log").open("ab") as log:
                    subprocess.Popen(
                        worker_command, cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    )
                st.success("后台处理已启动，刷新页面可查看进度。")
            except OSError as exc:
                st.error(str(exc))
        actions[1].button("刷新任务", icon=":material/refresh:")
        with st.expander("后台执行命令", icon=":material/terminal:"):
            st.code(join(worker_command), language="bash")
        log_path = state_dir / "worker.log"
        if log_path.is_file():
            with st.expander("后台日志"):
                try:
                    with log_path.open("rb") as log:
                        log.seek(max(0, log_path.stat().st_size - 6000))
                        st.code(log.read(6000).decode("utf-8", errors="replace"), language=None)
                except OSError as exc:
                    st.error(str(exc))

        if not runs:
            render_empty_state("当前暂无评测任务。")
            return
        lookup = {run["run_id"]: run for run in runs}
        run_id = st.selectbox(
            "任务", list(lookup), format_func=lambda key: run_label(lookup[key]), key="run_picker"
        )
        run = store.get_run(run_id)
        tone_map = {"completed": "positive", "failed": "negative", "running": "active", "queued": "warning"}
        status_badge(STATUS_NAMES[run["status"]], tone_map.get(run["status"], "neutral"))
        st.caption(f"输入版本 `{run['dataset_id']}` · 任务 ID `{run_id}`")
        processed = run["completed"] + run["failed"]
        st.progress(processed / run["total"] if run["total"] else 0.0, text=f"已处理 {processed} / {run['total']} 题")
        render_kpi_cards(
            (
                ("已完成", run["completed"], "通过或得到结构化判定", "green"),
                ("执行失败", run["failed"], "技术失败单独留痕", "red"),
                ("总样本数", run["total"], f"切分：{run['config']['split']}", "blue"),
                ("待处理", max(0, run["total"] - processed), "支持断点恢复继续执行", "amber"),
            ),
            compact=True,
            aria_label="运行进度统计",
        )
        if run["error"]:
            st.error(run["error"])
        with st.expander("运行配置"):
            st.code(run_id, language=None)
            st.json(run["config"])
        if (run["status"] in {"completed", "failed"} and run["config"]["provider"] == "mlx-smoke"
                and not is_verification(run["config"])):
            with st.expander("复用已保存回答", icon=":material/replay:"):
                replay_choice = st.selectbox("复评方式", list(JUDGE_CHOICES), format_func=JUDGE_CHOICES.__getitem__)
                if st.button("提交复评", key=f"rejudge_{run_id}", type="primary"):
                    try:
                        replay = store.create_replay(run_id, **judge_options(replay_choice))
                        st.success(f"复评任务 {replay['run_id']} 已登记。")
                    except SERVICE_ERRORS as exc:
                        st.error(str(exc))
        can_resume = "judge_archive" not in run["config"] or is_verification(run["config"])
        if can_resume and run["status"] in {"running", "failed"} and st.button("恢复任务", icon=":material/restart_alt:"):
            try:
                store.resume_run(run_id)
                st.rerun()
            except SERVICE_ERRORS as exc:
                st.error(str(exc))
