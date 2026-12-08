"""Export a portable SFT training bundle for a CUDA host."""

from __future__ import annotations

import json
import math
import random
import re
import tempfile
from hashlib import file_digest
from pathlib import Path

from thesis_system.contracts import canonical_json, digest, read_dataset, validate_dataset
from thesis_system.inference import grounded_messages


BASE_MODEL_ID = "Qwen/Qwen3-8B"
BASE_MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
PILOT_MODEL_ID = "Qwen/Qwen3-4B"
PILOT_MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
LLAMAFACTORY_RELEASE = "v0.9.5"
LLAMAFACTORY_REVISION = "7af909522a951e3ad9f022ea6f88b6755257eaa5"
TRACEABLE_RUNNER = "thesis-sft-qlora/1"
SFT_PROMPT_VERSION = "grounded-qa-sft-v1"
BUNDLE_FILES = frozenset({"sft.json", "dataset_info.json", "train.json", "planned_inputs.jsonl"})
INTEGER_OPTIONS = {
    "lora_rank": (1, None), "lora_alpha": (1, None), "cutoff_len": (2, None),
    "per_device_train_batch_size": (1, None), "gradient_accumulation_steps": (1, None),
    "max_steps": (-1, None), "seed": (0, 2**32 - 1), "data_seed": (0, 2**32 - 1),
}
NUMBER_OPTIONS = {
    "lora_dropout": (0, 1), "learning_rate": (0, None), "warmup_ratio": (0, 1),
    "num_train_epochs": (0, None),
}
SCHEDULERS = frozenset({"linear", "cosine", "constant", "constant_with_warmup"})


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sft_messages(record: dict) -> list[dict[str, str]]:
    return grounded_messages(record, numeric=record["task"] == "grounded_numeric")


def _training_config(base_model_id, base_model_revision, template, overrides):
    if not isinstance(base_model_id, str) or re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", base_model_id, re.ASCII) is None:
        raise ValueError("基座模型须使用 Hugging Face 仓库 ID（组织/模型）。")
    if not isinstance(base_model_revision, str) or re.fullmatch(r"[0-9a-f]{40}", base_model_revision) is None:
        raise ValueError("基座模型 revision 须为 40 位小写 Git commit SHA。")
    if not isinstance(template, str) or re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_-]*", template) is None:
        raise ValueError("模板名须使用字母、数字、下划线或连字符。")
    config = {
        "model_name_or_path": base_model_id,
        "model_revision": base_model_revision,
        "trust_remote_code": False,
        "quantization_bit": 4,
        "quantization_method": "bnb",
        "quantization_type": "nf4",
        "double_quantization": True,
        "stage": "sft",
        "do_train": True,
        "finetuning_type": "lora",
        "lora_target": "all",
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "dataset": "thesis_sft",
        "dataset_dir": ".",
        "template": template,
        "enable_thinking": False,
        "cutoff_len": 2048,
        "packing": False,
        "train_on_prompt": False,
        "preprocessing_num_workers": 1,
        "output_dir": "adapter",
        "overwrite_output_dir": False,
        "save_strategy": "epoch",
        "logging_steps": 1,
        "report_to": "none",
        "bf16": True,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "dataloader_drop_last": False,
        "learning_rate": 0.0001,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "num_train_epochs": 1.0,
        "max_steps": -1,
        "seed": 17,
        "data_seed": 17,
    }
    editable = INTEGER_OPTIONS.keys() | NUMBER_OPTIONS.keys() | {"bf16", "lr_scheduler_type"}
    if not isinstance(overrides, dict):
        raise ValueError("训练参数覆盖须为 JSON 对象。")
    if overrides.keys() - editable:
        raise ValueError(f"不支持覆盖训练参数：{sorted(overrides.keys() - editable)}")
    config.update(overrides)
    for name, (lower, upper) in INTEGER_OPTIONS.items():
        value = config[name]
        if type(value) is not int or value < lower or (upper is not None and value > upper):
            raise ValueError(f"无效的整数训练参数 {name}：{value!r}")
    for name, (lower, upper) in NUMBER_OPTIONS.items():
        value = config[name]
        if (type(value) not in (int, float) or not math.isfinite(value) or value < lower
                or (upper is not None and value > upper)):
            raise ValueError(f"无效的数值训练参数 {name}：{value!r}")
    if config["max_steps"] == 0 or not config["learning_rate"] or not config["num_train_epochs"]:
        raise ValueError("步数须为 -1 或正数，学习率和训练轮次须为正数。")
    if config["lora_dropout"] == 1 or type(config["bf16"]) is not bool:
        raise ValueError("lora_dropout 须小于 1，bf16 须为布尔值。")
    if not isinstance(config["lr_scheduler_type"], str) or config["lr_scheduler_type"] not in SCHEDULERS:
        raise ValueError(f"学习率调度只支持 {', '.join(sorted(SCHEDULERS))}。")
    return config


def export_training_bundle(records: list[dict], dataset: dict, output: Path, *,
                           base_model_id: str = BASE_MODEL_ID, base_model_revision: str = BASE_MODEL_REVISION,
                           template: str = "qwen3", config_overrides: dict | None = None) -> dict:
    """Write ShareGPT data, an immutable data index, and a configurable QLoRA plan."""
    if dataset["role"] != "sft_train" or not records:
        raise ValueError("训练导出需要非空的 sft_train 数据快照。")
    validate_dataset(records, "sft_train")
    if digest(records) != dataset["snapshot_hash"] or len(records) != dataset["record_count"]:
        raise ValueError("训练导出记录与所登记的数据快照不一致。")
    config = _training_config(base_model_id, base_model_revision, template,
                              {} if config_overrides is None else config_overrides)

    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"训练导出需要一个新目录或空目录：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    training_data = []
    planned_inputs = []
    for row, record in enumerate(records, start=1):
        system, user = sft_messages(record)
        entry = {
            "system": system["content"],
            "conversations": [
                {"from": "human", "value": user["content"]},
                {"from": "gpt", "value": record["answer"]},
            ],
        }
        training_data.append(entry)
        planned_inputs.append({
            "export_row": row,
            "sample_id": record["sample_id"],
            "product_id": record["product_id"],
            "evidence_ids": [evidence["evidence_id"] for evidence in record["context"]],
            "source_record_sha256": digest(record),
            "sharegpt_record_sha256": digest(entry),
        })

    dataset_info = {
        "thesis_sft": {
            "file_name": "sft.json",
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "system": "system"},
            "tags": {
                "role_tag": "from", "content_tag": "value",
                "user_tag": "human", "assistant_tag": "gpt",
            },
        },
    }
    instructions = {
        "schema_version": 2,
        "status": "planned_not_started",
        "dataset_id": dataset["dataset_id"],
        "dataset_parents": dataset.get("parents", []),
        "snapshot_sha256": dataset["snapshot_hash"],
        "record_count": len(records),
        "planned_input_index": "planned_inputs.jsonl",
        "record_hash_format": "canonical_json_utf8_sha256",
        "actual_consumption": "not_recorded",
        "prompt_version": SFT_PROMPT_VERSION,
        "base_model": {"id": base_model_id, "revision": base_model_revision},
        "template": template,
        "traceable_runner": TRACEABLE_RUNNER,
        "llamafactory": {
            "release": LLAMAFACTORY_RELEASE,
            "revision": LLAMAFACTORY_REVISION,
            "source": "https://github.com/hiyouga/LlamaFactory/releases/tag/v0.9.5",
        },
        "working_directory": ".",
        "environment": {"CUDA_VISIBLE_DEVICES": "0"},
        "command": ["llamafactory-cli", "train", "train.json"],
        "traceable_command": ["python", "-m", "thesis_system.sft_runner", "--bundle", ".", "--output", "run"],
        "config_sha256": digest(config),
        "operator_notes": [
            "将训练包和 thesis_system 传到单张 NVIDIA GPU 主机，使用 traceable_command 获取实际消费与适配器回载记录。",
            "在独立 Python 环境安装 CUDA 兼容的 PyTorch 和 requirements-sft-cuda.txt 中的依赖。",
            "LLaMA-Factory 的 command 供历史配置复现。",
            "先检查模板展开后的 token 和 labels，确认资料、问题与空思考块被掩码、目标答案保留，再测吞吐与峰值显存。",
            "完成后保留 adapter、训练配置、日志、已完成步数以及预处理后的过滤、截断、消费记录，并核对所用数据和模型版本。",
            "planned_inputs.jsonl 表示导出计划；训练完成及覆盖需用远端运行产物核验。",
        ],
    }

    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temp_path:
        staging = Path(temp_path)
        _write_json(staging / "sft.json", training_data)
        _write_json(staging / "dataset_info.json", dataset_info)
        _write_json(staging / "train.json", config)
        (staging / "planned_inputs.jsonl").write_text(
            "".join(canonical_json(item) + "\n" for item in planned_inputs), encoding="utf-8"
        )
        instructions["files"] = {name: sha256_file(staging / name) for name in sorted(BUNDLE_FILES)}
        instructions["bundle_sha256"] = digest(instructions)
        _write_json(staging / "training_plan.json", instructions)
        staging.replace(output)

    return {"output_dir": str(output), **instructions}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"JSONL 的每行须为对象：{path}")
    return rows


def read_training_bundle(path: Path) -> dict:
    """Load the exact config, ShareGPT rows and source index pinned by the plan."""
    path = Path(path)
    plan = read_json(path / "training_plan.json")
    if plan.get("schema_version") != 2 or plan.get("traceable_runner") != TRACEABLE_RUNNER:
        raise ValueError("可追溯训练需要带文件散列的新版训练包，请重新导出训练快照。")
    identity = plan["bundle_sha256"]
    if digest({key: value for key, value in plan.items() if key != "bundle_sha256"}) != identity:
        raise ValueError("训练包计划的散列不一致。")
    if (set(plan["files"]) != BUNDLE_FILES
            or any(sha256_file(path / name) != value for name, value in plan["files"].items())):
        raise ValueError("训练包文件 SHA-256 不一致。")
    config = read_json(path / "train.json")
    base = plan["base_model"]
    editable = INTEGER_OPTIONS.keys() | NUMBER_OPTIONS.keys() | {"bf16", "lr_scheduler_type"}
    defaults = _training_config(base["id"], base["revision"], plan["template"],
                                {key: config[key] for key in editable})
    if config != defaults or digest(config) != plan["config_sha256"] or plan["prompt_version"] != SFT_PROMPT_VERSION:
        raise ValueError("训练计划与当前受支持的固定配置不匹配。")
    data = read_json(path / "sft.json")
    index = read_jsonl(path / "planned_inputs.jsonl")
    if (len(data) != len(index) or len(index) != plan["record_count"] or not index
            or len({item["sample_id"] for item in index}) != len(index)
            or any(item["export_row"] != row or item["sharegpt_record_sha256"] != digest(record)
                   for row, (item, record) in enumerate(zip(index, data), start=1))):
        raise ValueError("ShareGPT 数据与训练输入索引不匹配。")
    return {"plan": plan, "config": config, "records": data, "planned_inputs": index}


def generation_settings(plan: dict, max_new_tokens: int, *, bf16: bool = True) -> dict:
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("生成 token 上限须为正整数。")
    return {
        "base_model": plan["base_model"], "template": plan["template"],
        "prompt_version": plan["prompt_version"], "decoding": "greedy", "thinking": False,
        "max_new_tokens": max_new_tokens, "quantization": "nf4-double", "format_version": 1,
        "compute_dtype": "bfloat16" if bf16 else "float32", "stop": "base_generation_eos",
    }


def verify_evaluation_plan(path, rows, bundle_data, max_new_tokens, *, mode, training_manifest_sha256=None):
    """Check a protocol bundle's frozen prompts, generation settings and selected adapter."""
    path = Path(path)
    plan, config = bundle_data["plan"], bundle_data["config"]
    split = rows[0]["split"]
    if split == "model_test" and mode == "train":
        raise ValueError("最终测试需要使用基座或已训练并锁定的适配器。")
    if not path.is_file():
        if split == "model_test":
            raise ValueError("最终测试需要开发集选择后导出的 evaluation_plan.json。")
        return None
    frozen = read_json(path)
    expected = {
        "split": split, "record_count": len(rows), "evaluation_sha256": digest(rows),
        "settings": generation_settings(plan, max_new_tokens, bf16=config["bf16"]),
    }
    if any(frozen.get(key) != value for key, value in expected.items()):
        raise ValueError("推理输入或生成设置与 evaluation_plan.json 不匹配。")
    if split == "model_test":
        if not frozen.get("activation_id"):
            raise ValueError("最终测试缺少开发集模型锁定记录。")
        if mode == "adapter_eval" and plan["bundle_sha256"] not in frozen.get("allowed_adapter_bundles", ()):
            raise ValueError("最终测试适配器的训练包未登记在开发集锁定记录中。")
        if mode == "adapter_eval" and training_manifest_sha256 not in frozen.get("allowed_training_manifests", ()):
            raise ValueError("最终测试适配器的原始训练归档未登记在开发集锁定记录中。")
    return frozen


def optimizer_steps(config: dict, record_count: int) -> int:
    if config["max_steps"] > 0:
        return config["max_steps"]
    window_size = config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
    return math.ceil(config["num_train_epochs"] * math.ceil(record_count / window_size))


def optimizer_windows(records, config):
    """Yield the data order and accumulation boundaries for the locked optimization budget."""
    if not records:
        raise ValueError("没有可参与优化的训练样本。")
    window_size = config["per_device_train_batch_size"] * config["gradient_accumulation_steps"]
    remaining = optimizer_steps(config, len(records))
    epoch = 0
    while remaining:
        ordered = list(records)
        random.Random(config["data_seed"] + epoch).shuffle(ordered)
        epoch += 1
        for offset in range(0, len(ordered), window_size):
            yield epoch, ordered[offset:offset + window_size]
            remaining -= 1
            if not remaining:
                break


def _artifact_files(path: Path) -> dict[str, str]:
    result = {}
    for item in sorted(path.rglob("*")):
        name = item.relative_to(path).as_posix()
        if item.is_symlink():
            raise ValueError(f"运行归档中含符号链接：{name}")
        if item.is_file() and name != "artifact_manifest.json":
            result[name] = sha256_file(item)
    return result


def write_artifact_manifest(path: Path) -> None:
    from thesis_system.store import atomic_write

    manifest = {"schema_version": 1, "files": _artifact_files(path)}
    atomic_write(path / "artifact_manifest.json", (canonical_json(manifest) + "\n").encode("utf-8"))


def read_artifact_manifest(output: Path) -> dict:
    """Validate the transport manifest before consuming any artifact metadata."""
    output = Path(output)
    files = _artifact_files(output)
    manifest = read_json(output / "artifact_manifest.json")
    if manifest.get("schema_version") != 1 or manifest.get("files") != files:
        raise ValueError("训练归档的文件清单或 SHA-256 不一致。")
    return manifest


def verify_training_artifacts(bundle: Path, output: Path, *, evaluation: Path | None = None,
                              base_only: bool = False) -> dict:
    """Check archived provenance, real optimizer-step evidence and generated input identities."""
    output = Path(output)
    data = read_training_bundle(bundle)
    plan, config = data["plan"], data["config"]
    files = read_artifact_manifest(output)["files"]
    run = read_json(output / "run.json")
    fixed = ("bundle_sha256", "dataset_id", "snapshot_sha256", "base_model", "template", "config_sha256")
    if (run.get("status") != "completed" or run.get("exit_code") != 0 or run.get("base_only") is not base_only
            or any(run.get(key) != plan[key] for key in fixed)):
        raise ValueError("运行记录与训练包或所选运行类型不匹配。")
    mode = run.get("mode")
    if not base_only and mode in {"train", "adapter_eval"}:
        _verify_adapter(output, plan, run, files)
    elif mode != "base" or not base_only or run.get("adapter_reloaded") or any(name.startswith("adapter/") for name in files):
        raise ValueError("归档的训练／推理模式与适配器产物不匹配。")
    if mode == "train":
        _verify_training_evidence(data, output, run, config)
    elif run.get("optimizer_steps") != 0 or run.get("supervised_tokens") != 0 or "consumption.jsonl" in files:
        raise ValueError("独立推理归档出现训练更新或消费记录。")
    if mode == "adapter_eval":
        source = run.get("training_source", {})
        if (source.get("adapter_sha256") != adapter_digest(files) or source.get("bundle_sha256") != plan["bundle_sha256"]
                or not source.get("run_id") or not isinstance(source.get("artifact_manifest_sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", source["artifact_manifest_sha256"]) is None):
            raise ValueError("独立推理归档的适配器与来源训练不匹配。")

    info = run.get("evaluation")
    if info is not None:
        if info.get("split") == "model_test" and mode == "train":
            raise ValueError("最终测试需要使用基座或已训练并锁定的适配器。")
        rows = read_jsonl(output / "predictions.jsonl")
        completed = sum(row.get("status") == "completed" for row in rows)
        if (completed < 1 or completed != info["completed"] or len(rows) != info["record_count"]
                or info.get("failed") != len(rows) - completed
                or info.get("input_index_sha256") != digest([[row["sample_id"], row["input_hash"]] for row in rows])
                or (any("prompt_tokens_sha256" in row for row in rows) and info.get("prompt_index_sha256") != digest([
                    [row["sample_id"], row.get("prompt_tokens_sha256")] for row in rows
                ]))
                or len({row["sample_id"] for row in rows}) != len(rows)
                or info["settings"] != generation_settings(plan, info["settings"]["max_new_tokens"], bf16=config["bf16"])
                or any(row["status"] not in {"completed", "failed"}
                       or (row["status"] == "completed" and (not row.get("response", "").strip() or row.get("error")))
                       or (row["status"] == "failed" and (not row.get("error", "").strip() or row.get("response")))
                       for row in rows)):
            raise ValueError("逐题回答的输入、设置或覆盖计数不一致。")
        if evaluation is not None:
            records = read_dataset(evaluation, "eval_input")
            expected = [(record["sample_id"], digest(record)) for record in records]
            actual = [(row["sample_id"], row["input_hash"]) for row in rows]
            if (info["snapshot_sha256"] != digest(records) or expected != actual
                    or {record["split"] for record in records} != {info["split"]}):
                raise ValueError("逐题回答与冻结评测输入不匹配。")
            frozen = verify_evaluation_plan(
                Path(bundle) / "evaluation_plan.json", records, data, info["settings"]["max_new_tokens"], mode=mode,
                training_manifest_sha256=run.get("training_source", {}).get("artifact_manifest_sha256"),
            )
            if frozen is not None and info.get("plan_sha256") != digest(frozen):
                raise ValueError("评测归档指纹与冻结计划不匹配。")
    elif evaluation is not None or mode != "train" or "predictions.jsonl" in files:
        raise ValueError("运行归档缺少对应评测输入的回答。")
    return run


def adapter_digest(files):
    adapter_files = {name: value for name, value in files.items() if name.startswith("adapter/")}
    return digest(adapter_files) if adapter_files else None


def _verify_adapter(output, plan, run, files):
    required_adapter = {"adapter/adapter_config.json", "adapter/adapter_model.safetensors",
                        "adapter/tokenizer_config.json"}
    if run.get("adapter_reloaded") is not True or not required_adapter <= files.keys():
        raise ValueError("运行归档缺少已独立回载的适配器和 tokenizer。")
    adapter = read_json(output / "adapter" / "adapter_config.json")
    if adapter.get("base_model_name_or_path") != plan["base_model"]["id"] or adapter.get("revision") != plan["base_model"]["revision"]:
        raise ValueError("适配器配置与锁定的基座不匹配。")


def _verify_training_evidence(data, output, run, config):
    initial, final = (run.get(key) for key in ("lora_initialization_sha256", "final_adapter_weights_sha256"))
    if (initial is not None or final is not None) and (
        any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None for value in (initial, final))
        or initial == final
    ):
        raise ValueError("训练归档的适配器权重未记录有效更新。")
    index = data["planned_inputs"]
    prep_rows = read_jsonl(output / "preprocessing.jsonl")
    if (len(prep_rows) != len(index)
            or any(any(prep.get(key) != source[key] for key in ("sample_id", "source_record_sha256", "sharegpt_record_sha256"))
                   or prep.get("status") not in {"accepted", "dropped"}
                   for prep, source in zip(prep_rows, index))):
        raise ValueError("预处理记录未覆盖锁定的训练数据。")
    for prep in prep_rows:
        masked, answer, input_tokens = (prep[name] for name in ("masked_tokens", "answer_tokens", "input_tokens"))
        if masked != prep["prompt_tokens"] or input_tokens != masked + answer + 1 or prep["truncated_tokens"] != 0:
            raise ValueError("预处理记录的 prompt 掩码或长度不一致。")
        if prep["status"] == "accepted" and (prep.get("reason") is not None or not (masked and answer)
                or input_tokens > config["cutoff_len"] or prep["supervised_tokens"] != answer + 1):
            raise ValueError("预处理记录的监督范围与答案及 EOS 不一致。")
        if prep["status"] == "dropped" and (not prep.get("reason") or prep["supervised_tokens"]):
            raise ValueError("过滤记录缺少原因或含监督 token。")
    used_rows = read_jsonl(output / "consumption.jsonl")
    steps = read_jsonl(output / "steps.jsonl")
    accepted = {row["sample_id"]: row for row in prep_rows if row["status"] == "accepted"}
    expected_steps = optimizer_steps(config, len(accepted))
    if (not steps or not accepted or len(steps) != expected_steps or len(steps) != run["optimizer_steps"] or not used_rows
            or used_rows != [row for step in steps for row in step["samples"]]
            or sum(row["supervised_tokens"] for row in used_rows) != run["supervised_tokens"]):
        raise ValueError("训练步和实际监督消费记录的汇总不一致。")
    for step_no, (step, expected) in enumerate(zip(steps, optimizer_windows(list(accepted), config)), 1):
        epoch, sample_ids = expected
        samples = step["samples"]
        if (step["optimizer_step"] != step_no or step["epoch"] != epoch
                or [row["sample_id"] for row in samples] != sample_ids
                or not math.isfinite(step["loss"]) or not math.isfinite(step["learning_rate"])
                or not step["learning_rate"] > 0 or not math.isfinite(step["gradient_norm"])
                or not step["gradient_norm"] > 0
                or step["supervised_tokens"] != sum(row["supervised_tokens"] for row in samples)):
            raise ValueError(f"优化器第 {step_no} 步的监督消费记录不一致。")
        for row in samples:
            item = accepted.get(row["sample_id"])
            if (item is None or row["optimizer_step"] != step_no
                    or type(row["supervised_tokens"]) is not int or row["supervised_tokens"] < 2
                    or any(row[key] != item[key] for key in ("source_record_sha256", "supervised_tokens"))):
                raise ValueError(f"第 {step_no} 步含与归档预处理不一致的监督样本。")
