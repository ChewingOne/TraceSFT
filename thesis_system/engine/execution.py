"""Execute queued inference and evaluation with durable per-sample checkpoints."""

from collections import Counter
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from thesis_system import inference
from thesis_system.contracts import digest
from thesis_system.evaluation import (
    FINANCE, JUDGE_MODES, JUDGE_PROMPT_VERSION, judge_messages, merge_judge, parse_judge, profile_for, rule_verdict,
)


EVAL_SPLITS = ("tune", "feedback", "model_test", "judge", "transfer")
PROVIDERS = ("rules", "fixture-defect", "mlx-smoke")
MODEL_PROVIDER = "mlx-smoke"


def _versions():
    packages = ("mlx", "mlx-metal", "mlx-lm", "transformers", "tokenizers", "safetensors", "huggingface-hub")
    try:
        return {package: version(package) for package in packages}
    except PackageNotFoundError as exc:
        raise ValueError("MLX 运行环境未安装，请查看 requirements-mlx.txt。") from exc


def _implementation_hash(provider, profile):
    files = ["contracts.py", profile.source_file, "execution.py", "evaluation.py"]
    if provider == MODEL_PROVIDER:
        files.append("inference.py")
    if provider == "fixture-defect":
        files.append("diagnosis.py")
    return digest({name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in files})


def lock_config(config, records):
    provider = config.get("provider", "rules")
    if provider not in PROVIDERS:
        raise ValueError("启用的回答后端为 rules、fixture-defect 和 mlx-smoke。")
    if set(config) - {"provider", "split", "max_tokens", "judge_mode"}:
        raise ValueError("运行配置包含未识别字段。")
    split = config.get("split")
    if split not in EVAL_SPLITS:
        raise ValueError("需要明确指定要评测的有效切分。")
    selected = [sample for sample in records if sample["split"] == split]
    if not selected:
        raise ValueError("所选切分没有可评测样本。")
    profile = profile_for(selected)
    judge_mode = config.get("judge_mode", "rules")
    if judge_mode not in JUDGE_MODES:
        raise ValueError("评测方式需为 rules 或 hybrid。")
    if provider != MODEL_PROVIDER and (judge_mode != "rules" or profile != FINANCE):
        raise ValueError("受控回答仅适用于金融样例的规则评测。")
    locked = {
        "provider": provider,
        "profile": profile.identifier,
        "split": split,
        "judge_mode": judge_mode,
        "implementation_hash": _implementation_hash(provider, profile),
    }
    if provider == MODEL_PROVIDER:
        max_tokens = config.get("max_tokens", 256)
        if type(max_tokens) is not int or not 1 <= max_tokens <= 2048:
            raise ValueError("max_tokens 需要是 1 至 2048 之间的整数。")
        locked.update({
            "model_id": inference.SMOKE_MODEL_ID, "model_revision": inference.SMOKE_MODEL_REVISION,
            "prompt_version": inference.PROMPT_VERSION, "max_tokens": max_tokens,
            "thinking": False, "decoding": "greedy", "packages": _versions(),
            "scope": "local_quantized_0_6b_integration_only",
        })
        if judge_mode == "hybrid":
            locked["judge_prompt_version"] = JUDGE_PROMPT_VERSION
            locked["judge_max_tokens"] = 512
    else:
        if "max_tokens" in config:
            raise ValueError("rules 不使用 max_tokens。")
        locked["scope"] = "fixture_rules_smoke" if provider == "rules" else "controlled_fixture_defect_replay"
    return locked


def _provider(config, profile):
    implementation_hash = _implementation_hash(config["provider"], profile)
    if config["profile"] != profile.identifier or config["implementation_hash"] != implementation_hash:
        raise ValueError("配置对应的代码已变化，请创建新任务。")
    if config["provider"] == "rules":
        return lambda sample: {"response": profile.rule_response(sample)}
    if config["provider"] == "fixture-defect":
        from thesis_system.diagnosis import fixture_defect_response

        return lambda sample: {"response": fixture_defect_response(sample)}
    if config.get("prediction_run_id") and config["judge_mode"] == "rules":
        return None
    if config["packages"] != _versions():
        raise ValueError("配置对应的 MLX 依赖已变化，请创建新任务。")
    provider = inference.MLXProvider(config["model_id"], config["model_revision"], config["max_tokens"])
    provider.prepare()
    return provider


def run_worker(store, *, once=False):
    finished = []
    with store.worker_lock():
        while (run := store.claim_run()) is not None:
            run_id = run["run_id"]
            config = run["config"]
            try:
                _evaluate_pending(store, run_id, run["dataset_id"], config)
            except KeyboardInterrupt:
                store.finish_run(run_id, error="任务已中断，可继续处理未完成样本。")
                raise
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                finished.append(store.finish_run(run_id, error=_error_text(exc)))
            else:
                finished.append(store.finish_run(run_id))
            if once:
                break
    return finished


def _evaluate_pending(store, run_id, dataset_id, config):
    records = {
        record["sample_id"]: record for record in store.read_records(dataset_id) if record["split"] == config["split"]
    }
    pending = [item for item in store.list_items(run_id) if item["status"] == "pending"]
    if not pending:
        return
    profile = profile_for(list(records.values()))
    predict = _provider(config, profile)
    for item in pending:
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
                prediction = predict(sample)
                response = prediction.get("response")
                if not isinstance(response, str) or not response.strip():
                    raise ValueError("模型返回了空回答或非文本回答。")
                store.save_prediction(run_id, sample_id, prediction)
            result = _evaluation_result(profile, sample, prediction)
            if config["judge_mode"] == "hybrid" and result["verdict"]["status"] == "unresolved" and prediction.get("finish_reason") != "length":
                judgement = predict.generate_messages(
                    judge_messages(sample, result["response"]), max_tokens=config["judge_max_tokens"],
                )
                result["judge_metrics"] = {key: value for key, value in judgement.items() if key != "response"}
                result["judge_raw"] = judgement["response"]
                if judgement.get("finish_reason") == "length":
                    raise ValueError("Judge 响应达到生成长度上限。")
                dimensions = parse_judge(sample, judgement["response"])
                result["verdict"] = merge_judge(result["verdict"], dimensions)
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            store.finish_item(run_id, sample_id, result=result, error=_error_text(exc))
        else:
            store.finish_item(run_id, sample_id, result=result)


def _evaluation_result(profile, sample, prediction):
    response = prediction["response"]
    verdict = rule_verdict(profile, sample, response)
    if prediction.get("finish_reason") == "length":
        verdict = {**verdict, "status": "unresolved", "reason": "回答达到生成长度上限。", "evidence_ids": []}
    return {
        "response": response,
        "verdict": verdict,
        "provider_metrics": {key: value for key, value in prediction.items() if key != "response"},
    }


def _error_text(exc):
    return f"{type(exc).__name__}: {exc}"


def summarize(store, run_id):
    run, items = store.read_run_with_items(run_id)
    verdicts = Counter(item["result"]["verdict"]["status"] for item in items if item["status"] == "completed")
    results = [item["result"] for item in items if item["result"] is not None]
    return {
        "run": run,
        "metrics": {
            "total": run["total"],
            "execution_completed": run["completed"],
            "technical_errors": run["failed"],
            "pending_or_in_progress": run["total"] - run["completed"] - run["failed"],
            "pass": verdicts["pass"],
            "fail": verdicts["fail"],
            "unresolved": verdicts["unresolved"],
            "execution_coverage": run["completed"] / run["total"],
            "verdict_coverage": (verdicts["pass"] + verdicts["fail"]) / run["total"],
            "archived_responses": len(results),
            "items_with_judge_output": sum("judge_raw" in result for result in results),
            "generation_tokens": sum(result["provider_metrics"].get("generation_tokens", 0) for result in results),
            "judge_output_tokens": sum(result.get("judge_metrics", {}).get("generation_tokens", 0) for result in results),
        },
        "items": items,
    }
