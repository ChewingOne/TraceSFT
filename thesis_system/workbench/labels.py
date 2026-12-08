"""Labels shared by dataset, run and review pages."""

import sqlite3

from thesis_system.engine.verification import is_verification

ROLE_NAMES = {
    "eval_input": "评测输入",
    "reference_qa": "参考问答库",
    "sft_train": "SFT 训练数据",
}

BACKEND_NAMES = {
    "mlx-smoke": "Qwen3-0.6B · 本地 MLX",
    "rules": "样例规则基线",
    "fixture-defect": "金融受控坏例",
}

JUDGE_NAMES = {"rules": "证据规则", "hybrid": "证据规则 + 模型辅助"}

STATUS_NAMES = {
    "queued": "排队中",
    "pending": "待执行",
    "running": "执行中",
    "completed": "已完成",
    "failed": "执行失败",
}

VERDICT_NAMES = {"pass": "通过", "fail": "未通过", "unresolved": "待核验"}

SERVICE_ERRORS = (ValueError, OSError, RuntimeError, sqlite3.Error)


def dataset_label(row: dict) -> str:
    role = ROLE_NAMES.get(row['role'], row['role'])
    return f"{role} · {row['record_count']} 条 · {row['dataset_id'][:15]}"


def run_label(run: dict) -> str:
    config = run["config"]
    model_id = config.get("model_id", "")
    backend = model_id.rsplit("/", 1)[-1] or BACKEND_NAMES.get(config["provider"], config["provider"])
    method = JUDGE_NAMES.get(config.get("judge_mode"), "证据规则")
    if config.get("judge_backend") == "deepseek":
        method = f"证据规则 + {config['judge_model']}"
    if archive := config.get("judge_archive"):
        method = f"E7 {archive['source_study']} · {config['judge_model']} 归档"
    if is_verification(config):
        method = "归档差额核验"
    return f"{backend} · {config['split']} · {method} · {STATUS_NAMES[run['status']]} · {run['run_id'][:12]}"
