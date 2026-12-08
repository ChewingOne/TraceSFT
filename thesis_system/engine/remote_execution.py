"""Run a local answer model with a separately identified remote judge."""

from hashlib import sha256
from pathlib import Path

from thesis_system import deepseek_judge, execution
from thesis_system.contracts import digest
from thesis_system.evaluation import JUDGE_PROMPT_VERSION, judge_messages, merge_judge, parse_judge, profile_for


def _implementation_hash(local_hash):
    files = (Path(__file__), Path(deepseek_judge.__file__))
    return digest([local_hash, {p.name: sha256(p.read_bytes()).hexdigest() for p in files}])


def lock_config(config, records, prediction_source):
    base = dict(config)
    backend = base.pop("judge_backend", "local")
    model = base.pop("judge_model", None)
    if backend == "local":
        if model is not None:
            raise ValueError("--judge-model 仅适用于 DeepSeek 裁判。")
        return execution.lock_config(base, records)
    if backend != "deepseek" or base.get("judge_mode") != "hybrid":
        raise ValueError("DeepSeek 裁判需要 hybrid 评测方式。")
    if prediction_source is None:
        locked = execution.lock_config(base, records)
    else:
        # Replays run on the archived producer's data and do not require its MLX installation.
        source = prediction_source["config"]
        if (set(base) != {"provider", "split", "max_tokens", "judge_mode"}
                or any(base[k] != source[k] for k in ("provider", "split", "max_tokens"))
                or source["provider"] != execution.MODEL_PROVIDER):
            raise ValueError("远程裁判复评需要匹配来源模型、切分和生成配置。")
        selected = [row for row in records if row["split"] == base["split"]]
        profile = profile_for(selected)
        if profile.identifier != source["profile"]:
            raise ValueError("原答来源与当前领域不匹配。")
        locked = {k: source[k] for k in (
            "provider", "profile", "split", "model_id", "model_revision", "prompt_version", "max_tokens",
            "thinking", "decoding", "packages",
        )}
        locked.update(judge_mode="hybrid", judge_prompt_version=JUDGE_PROMPT_VERSION, judge_max_tokens=512,
                      implementation_hash=execution._implementation_hash(locked["provider"], profile))
    local_hash = locked["implementation_hash"]
    return {
        **locked, "scope": "local_answers_deepseek_api_judge", "judge_backend": "deepseek",
        "judge_model": deepseek_judge.validate_model(deepseek_judge.DEFAULT_MODEL if model is None else model),
        "judge_endpoint": deepseek_judge.ENDPOINT, "judge_protocol": deepseek_judge.PROTOCOL_VERSION,
        "judge_temperature": 0, "judge_thinking": False, "generation_implementation_hash": local_hash,
        "implementation_hash": _implementation_hash(local_hash),
    }


def evaluate_pending(store, run_id, dataset_id, config):
    records = {row["sample_id"]: row for row in store.read_records(dataset_id) if row["split"] == config["split"]}
    profile = profile_for(list(records.values()))
    local_hash = execution._implementation_hash(config["provider"], profile)
    if (config["profile"] != profile.identifier or config["generation_implementation_hash"] != local_hash
            or config["implementation_hash"] != _implementation_hash(local_hash)):
        raise ValueError("运行锁定的模型适配器或评测实现已变化，请创建新任务。")
    judge = None
    predict = None
    for item in store.list_items(run_id):
        if item["status"] != "pending":
            continue
        sample_id = item["sample_id"]
        sample = records.get(sample_id)
        if sample is None or digest(sample) != item["input_hash"]:
            raise ValueError(f"样本内容校验失败：{sample_id}")
        store.start_item(run_id, sample_id)
        result = None
        try:
            prediction = store.read_prediction(run_id, sample_id)
            if prediction is None:
                if config.get("prediction_run_id"):
                    raise ValueError("复评任务缺少已绑定的原回答。")
                if predict is None:
                    predict = execution._provider({**config, "implementation_hash": local_hash}, profile)
                prediction = predict(sample)
                if not isinstance(prediction.get("response"), str) or not prediction["response"].strip():
                    raise ValueError("模型返回了空回答或非文本回答。")
                store.save_prediction(run_id, sample_id, prediction)
            result = execution._evaluation_result(profile, sample, prediction)
            if result["verdict"]["status"] == "unresolved" and prediction.get("finish_reason") != "length":
                if judge is None:
                    judge = deepseek_judge.DeepSeekJudge(config["judge_model"])
                call = judge.generate_messages(judge_messages(sample, result["response"]), max_tokens=config["judge_max_tokens"])
                result["judge_raw"] = call["response"]
                result["judge_metrics"] = {k: v for k, v in call.items() if k != "response"}
                if call["finish_reason"] != "stop":
                    raise ValueError(f"DeepSeek 裁判未正常结束（{call['finish_reason']}）。")
                result["verdict"] = merge_judge(result["verdict"], parse_judge(sample, call["response"]))
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            store.finish_item(run_id, sample_id, result=result, error=execution._error_text(exc))
            if isinstance(exc, deepseek_judge.DeepSeekAPIError) and (
                judge is None or exc.status_code in (401, 402, 403, 404, 429)
            ):
                raise
        else:
            store.finish_item(run_id, sample_id, result=result)
