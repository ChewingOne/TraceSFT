"""Single-GPU QLoRA with optimizer-step receipts and independent adapter inference."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import math
import os
import platform
import shutil
import subprocess
import uuid
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from thesis_system import contracts, inference, training
from thesis_system.contracts import canonical_json, digest
from thesis_system.store import atomic_write, jsonl


IGNORE_LABEL = -100
RELOAD_CHECK = "adapter_config_and_tokenizer"
FIRST_STEP_STOP = "first_optimizer_step"
SUPPORTED_TEMPLATES = frozenset({"qwen3", "tokenizer"})


def _write_json(path, value):
    atomic_write(path, (canonical_json(value) + "\n").encode("utf-8"))


def _write_jsonl(path, rows):
    atomic_write(path, jsonl(rows))


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _load_tokenizer(base):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(base["id"], revision=base["revision"], trust_remote_code=False)


def _prompt_ids(tokenizer, messages, template):
    if template not in SUPPORTED_TEMPLATES:
        raise ValueError(f"可追溯 runner 支持模板 {', '.join(sorted(SUPPORTED_TEMPLATES))}。")
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    if template == "qwen3" and not rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"):
        raise ValueError("Qwen3 tokenizer 未生成预期的关闭思考提示后缀。")
    return tokenizer.encode(rendered, add_special_tokens=False)


def _tokenizer_identity(tokenizer):
    if tokenizer.eos_token_id is None or tokenizer.pad_token_id is None or not tokenizer.chat_template:
        raise ValueError("tokenizer 须提供 EOS、PAD 和对话模板。")
    return {
        "chat_template_sha256": digest(tokenizer.chat_template),
        "vocabulary_sha256": digest(tokenizer.get_vocab()),
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "bos_token_id": tokenizer.bos_token_id,
    }


def _prepare_examples(bundle, tokenizer):
    config = bundle["config"]
    special_ids = set(tokenizer.all_special_ids)
    prepared = []
    receipts = []
    for row, source in zip(bundle["records"], bundle["planned_inputs"]):
        user, assistant = row["conversations"]
        messages = [{"role": "system", "content": row["system"]}, {"role": "user", "content": user["value"]}]
        prompt = _prompt_ids(tokenizer, messages, config["template"])
        answer = tokenizer.encode(assistant["value"], add_special_tokens=False)
        target = answer + [tokenizer.eos_token_id]
        token_count = len(prompt) + len(target)
        receipt = {
            **source, "prompt_tokens": len(prompt), "answer_tokens": len(answer), "input_tokens": token_count,
            "masked_tokens": len(prompt), "truncated_tokens": 0, "status": "dropped", "supervised_tokens": 0,
        }
        receipts.append(receipt)
        if not prompt or not answer:
            receipt["reason"] = "empty_tokenized_prompt_or_answer"
        elif special_ids.intersection(answer):
            receipt["reason"] = "special_token_in_answer"
        elif token_count > config["cutoff_len"]:
            receipt["reason"] = "exceeds_cutoff_preserving_full_prompt_and_answer"
        else:
            input_ids = prompt + target
            labels = [IGNORE_LABEL] * len(prompt) + target
            receipt.update(status="accepted", reason=None, supervised_tokens=len(target),
                           input_ids_sha256=digest(input_ids), labels_sha256=digest(labels))
            prepared.append({"input_ids": input_ids, "labels": labels, "receipt": receipt})
    return prepared, receipts


def check_training_masks(bundle: Path, *, tokenizer=None) -> dict:
    """Check the pinned tokenizer and assistant-only label mask without loading weights."""
    data = training.read_training_bundle(bundle)
    plan = data["plan"]
    if tokenizer is None:
        tokenizer = _load_tokenizer(plan["base_model"])
    tokenizer_info = _tokenizer_identity(tokenizer)
    prepared, rows = _prepare_examples(data, tokenizer)
    return {
        "bundle_sha256": plan["bundle_sha256"], "base_model": plan["base_model"], "template": plan["template"],
        "tokenizer": tokenizer_info, "accepted": len(prepared), "dropped": len(rows) - len(prepared),
        "supervised_tokens": sum(row["supervised_tokens"] for row in rows), "records": rows,
    }


def _append_jsonl(path, row):
    with path.open("ab") as stream:
        stream.write((canonical_json(row) + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())


def _scheduler_multiplier(step, *, schedule, steps, warmup):
    if schedule == "constant":
        return 1.0
    if step < warmup:
        return (step + 1) / warmup
    if schedule == "constant_with_warmup":
        return 1.0
    remaining = max(0, steps - step) / (steps - warmup)
    return remaining if schedule == "linear" else math.sin(math.pi * remaining / 2) ** 2


def _batches(torch, examples, batch_size, pad_id, *, device):
    for offset in range(0, len(examples), batch_size):
        group = examples[offset:offset + batch_size]
        width = max(len(example["input_ids"]) for example in group)
        batch = {"input_ids": [], "labels": [], "attention_mask": []}
        for example in group:
            length = len(example["input_ids"])
            padding = width - length
            batch["input_ids"].append(example["input_ids"] + [pad_id] * padding)
            batch["labels"].append(example["labels"] + [IGNORE_LABEL] * padding)
            batch["attention_mask"].append([1] * length + [0] * padding)
        tensors = {name: torch.tensor(rows, device=device, dtype=torch.long) for name, rows in batch.items()}
        yield tensors, sum(example["receipt"]["supervised_tokens"] for example in group)


def _load_base(torch, model_identity, config):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    compute_dtype = torch.bfloat16 if config["bf16"] else torch.float32
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_identity["id"], revision=model_identity["revision"], trust_remote_code=False,
        quantization_config=quantization, device_map={"": 0}, torch_dtype=compute_dtype,
        attn_implementation="sdpa", use_safetensors=True,
    )
    actual_revision = getattr(model.config, "_commit_hash", None)
    if actual_revision != model_identity["revision"]:
        raise ValueError(f"模型实际 revision {actual_revision} 与锁定 revision 不一致。")
    if not getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("模型未以 4-bit 量化加载。")
    return model


def _adapter_weights_sha256(torch, model):
    checksum = sha256()
    for name, parameter in sorted(model.named_parameters()):
        if parameter.requires_grad:
            value = parameter.detach().cpu().contiguous()
            checksum.update(canonical_json([name, list(value.shape), str(value.dtype)]).encode("utf-8"))
            checksum.update(value.view(torch.uint8).numpy().tobytes())
    return checksum.hexdigest()


def _optimize(torch, model, tokenizer, prepared, config, output, *, stop_after_first_step=False):
    trainable = [param for param in model.parameters() if param.requires_grad]
    device = next(model.parameters()).device
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"], weight_decay=0.0)
    steps = training.optimizer_steps(config, len(prepared))
    warmup = min(steps - 1, math.ceil(config["warmup_ratio"] * steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: _scheduler_multiplier(
        step, schedule=config["lr_scheduler_type"], steps=steps, warmup=warmup,
    ))
    consumed = []
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    for step, (epoch, window) in enumerate(training.optimizer_windows(prepared, config), 1):
        step_start = perf_counter()
        receipts = [
            {"sample_id": row["receipt"]["sample_id"], "source_record_sha256": row["receipt"]["source_record_sha256"],
             "optimizer_step": step, "supervised_tokens": row["receipt"]["supervised_tokens"]}
            for row in window
        ]
        supervised = sum(row["supervised_tokens"] for row in receipts)
        optimizer.zero_grad(set_to_none=True)
        weighted_loss = 0.0
        rate = optimizer.param_groups[0]["lr"]
        for tensors, tokens in _batches(torch, window, config["per_device_train_batch_size"], tokenizer.pad_token_id, device=device):
            loss = model(**tensors, use_cache=False).loss
            loss_value = float(loss.detach())
            if not math.isfinite(loss_value):
                raise RuntimeError(f"优化器第 {step} 步的 loss 非有限值。")
            weight = tokens / supervised
            (loss * weight).backward()
            weighted_loss += loss_value * weight
        norm = float(torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0, error_if_nonfinite=True))
        if norm == 0:
            raise RuntimeError(f"优化器第 {step} 步的梯度为零，未执行权重更新。")
        optimizer.step()
        scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        entry = {"optimizer_step": step, "epoch": epoch, "loss": weighted_loss, "learning_rate": rate,
                 "gradient_norm": norm, "supervised_tokens": supervised,
                 "elapsed_seconds": round(perf_counter() - step_start, 6), "samples": receipts}
        _append_jsonl(output / "steps.jsonl", entry)
        consumed.extend(receipts)
        print(canonical_json({k: v for k, v in entry.items() if k != "samples"}), flush=True)
        if stop_after_first_step:
            break
    _write_jsonl(output / "consumption.jsonl", consumed)
    elapsed = perf_counter() - started
    total_tokens = sum(row["supervised_tokens"] for row in consumed)
    return {
        "optimizer_steps": step, "supervised_tokens": total_tokens, "training_elapsed_seconds": round(elapsed, 6),
        "supervised_tokens_per_second": round(total_tokens / elapsed, 4),
        "training_peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "training_peak_reserved_gpu_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else None,
    }


def _train(torch, tokenizer, bundle, prepared, output, *, stop_after_first_step=False):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import set_seed

    plan, config = bundle["plan"], bundle["config"]
    set_seed(config["seed"])
    model = _load_base(torch, plan["base_model"], config)
    if config["cutoff_len"] > model.config.max_position_embeddings:
        raise ValueError("训练 cutoff 超过锁定模型的上下文长度。")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    set_seed(config["seed"])
    model = get_peft_model(model, LoraConfig(
        r=config["lora_rank"], lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
        bias="none", task_type="CAUSAL_LM", target_modules="all-linear",
    ))
    initial_weights = _adapter_weights_sha256(torch, model)
    result = _optimize(torch, model, tokenizer, prepared, config, output, stop_after_first_step=stop_after_first_step)
    final_weights = _adapter_weights_sha256(torch, model)
    if initial_weights == final_weights:
        raise RuntimeError("已记录的训练步未改变适配器权重。")
    result.update(lora_initialization_sha256=initial_weights, final_adapter_weights_sha256=final_weights)
    if stop_after_first_step:
        return result
    adapter = model.peft_config["default"]
    adapter.base_model_name_or_path = plan["base_model"]["id"]
    adapter.revision = plan["base_model"]["revision"]
    model.save_pretrained(output / "adapter", safe_serialization=True, save_embedding_layers=False)
    tokenizer.save_pretrained(output / "adapter")
    result["checkpoint"] = {"kind": "inference_adapter", "path": "adapter", "optimizer_step": result["optimizer_steps"]}
    return result


def _generate(torch, model, tokenizer, rows, settings, output):
    from transformers import GenerationConfig

    model.eval()
    max_new_tokens = settings["max_new_tokens"]
    stop_ids = model.generation_config.eos_token_id
    stop_ids = [stop_ids] if isinstance(stop_ids, int) else list(stop_ids or ())
    if tokenizer.eos_token_id not in stop_ids:
        stop_ids.append(tokenizer.eos_token_id)
    generation = GenerationConfig(do_sample=False, num_beams=1, use_cache=True, max_new_tokens=max_new_tokens,
                                  eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id,
                                  bos_token_id=tokenizer.bos_token_id)
    context_size = model.config.max_position_embeddings
    device = next(model.parameters()).device
    predictions = []
    generation_started = perf_counter()
    for sample in rows:
        input_hash = digest(sample)
        entry = {"sample_id": sample["sample_id"], "input_hash": input_hash}
        started = perf_counter()
        try:
            prompt = _prompt_ids(tokenizer, training.sft_messages(sample), settings["template"])
            entry.update(prompt_tokens=len(prompt), prompt_tokens_sha256=digest(prompt))
            if len(prompt) + max_new_tokens > context_size:
                raise ValueError("题目输入和生成上限之和超过锁定模型的上下文长度。")
            tokens = torch.tensor([prompt], dtype=torch.long, device=device)
            with torch.inference_mode():
                result = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                        generation_config=generation)
            generated = result[0, len(prompt):].tolist()
            response = tokenizer.decode(generated, skip_special_tokens=True).strip()
            if not response:
                raise ValueError("模型返回空回答。")
            entry.update(status="completed", response=response, generation_tokens=len(generated),
                         finish_reason="stop" if generated[-1] in stop_ids else "length")
        except (ValueError, RuntimeError, OSError) as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        entry["latency_ms"] = round((perf_counter() - started) * 1000, 2)
        _append_jsonl(output / "predictions.jsonl", entry)
        predictions.append(entry)
    completed = sum(row["status"] == "completed" for row in predictions)
    return {
        "snapshot_sha256": digest(rows), "split": rows[0]["split"], "record_count": len(rows), "completed": completed,
        "failed": len(rows) - completed, "settings": settings, "eos_token_ids": stop_ids,
        "generation_elapsed_seconds": round(perf_counter() - generation_started, 6),
        "input_index_sha256": digest([[row["sample_id"], row["input_hash"]] for row in predictions]),
        "prompt_index_sha256": digest([[row["sample_id"], row.get("prompt_tokens_sha256")] for row in predictions]),
    }


def _runtime(torch):
    properties = torch.cuda.get_device_properties(0)
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True, timeout=10,
        ).splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        driver = None
    packages = ("torch", "transformers", "tokenizers", "bitsandbytes", "peft", "accelerate", "huggingface-hub", "safetensors")
    return {"gpu": properties.name, "gpu_memory_bytes": properties.total_memory, "cuda": torch.version.cuda,
            "driver_version": driver, "python": platform.python_version(), "platform": platform.platform(),
            "package_versions": {name: importlib.metadata.version(name) for name in packages},
            "sources_sha256": {p.name: training.sha256_file(p) for p in (
                Path(__file__), Path(training.__file__), Path(inference.__file__), Path(contracts.__file__),
            )}}


def check_evaluation_isolation(rows, bundle_data):
    """Reject evaluation records sharing training sample, source or evidence identifiers."""
    if len({row["split"] for row in rows}) != 1:
        raise ValueError("每次推理需要选定单个冻结评测切分。")
    train_index = bundle_data["planned_inputs"]
    identity_sets = ({item["sample_id"] for item in train_index}, {item["product_id"] for item in train_index},
                     {evidence for item in train_index for evidence in item["evidence_ids"]})
    if any(row["sample_id"] in identity_sets[0] or row["product_id"] in identity_sets[1]
           or any(evidence["evidence_id"] in identity_sets[2] for evidence in row["context"]) for row in rows):
        raise ValueError("训练与评测在样本、资料分组或证据 ID 上重叠。")


def _restore_adapter(torch, plan, config, output):
    from peft import PeftModel
    from transformers import AutoTokenizer

    base = _load_base(torch, plan["base_model"], config)
    model = PeftModel.from_pretrained(base, output / "adapter", is_trainable=False,
                                      torch_device=str(next(base.parameters()).device))
    tokenizer = AutoTokenizer.from_pretrained(output / "adapter", trust_remote_code=False)
    return model, tokenizer


def verify_first_training_step(bundle: Path, output: Path) -> dict:
    data = training.read_training_bundle(bundle)
    plan = data["plan"]
    files = training.read_artifact_manifest(output)["files"]
    run = training.read_json(output / "run.json")
    fixed = ("bundle_sha256", "dataset_id", "snapshot_sha256", "base_model", "template", "config_sha256",
             "prompt_version", "traceable_runner")
    if (files.keys() != {"run.json", "preprocessing.jsonl", "steps.jsonl", "consumption.jsonl"}
            or run.get("status") != "stopped" or run.get("stop_reason") != FIRST_STEP_STOP
            or run.get("exit_code") != 0 or run.get("mode") != "train" or run.get("base_only") is not False
            or run.get("adapter_reloaded") is not False or run.get("evaluation") is not None
            or not run.get("lora_initialization_sha256") or not run.get("final_adapter_weights_sha256")
            or any(run.get(key) != plan[key] for key in fixed)):
        raise ValueError("首步训练记录与锁定训练包或运行类型不匹配。")
    training._verify_training_evidence(data, output, run, {**data["config"], "max_steps": 1})
    return run


def run_sft(bundle: Path, output: Path, *, evaluation: Path | None = None, max_new_tokens: int = 384,
            base_only: bool = False, adapter_run: Path | None = None, stop_after_first_step: bool = False) -> dict:
    """Train on an immutable bundle and independently reload its adapter, with optional evaluation."""
    bundle_data = training.read_training_bundle(bundle)
    plan, config = bundle_data["plan"], bundle_data["config"]
    eval_rows = contracts.read_dataset(evaluation, "eval_input") if evaluation is not None else None
    if eval_rows is not None:
        check_evaluation_isolation(eval_rows, bundle_data)
    if base_only and adapter_run is not None:
        raise ValueError("一次任务只可指定基座或已有适配器之一。")
    mode = "base" if base_only else "adapter_eval" if adapter_run is not None else "train"
    if stop_after_first_step and mode != "train":
        raise ValueError("首步停止仅适用于训练。")
    if mode != "train" and eval_rows is None:
        raise ValueError("独立推理需要冻结的 eval_input JSONL。")
    if mode == "train" and eval_rows is not None and eval_rows[0]["split"] == "model_test":
        raise ValueError("最终测试需要使用基座或已训练并锁定的适配器。")
    if plan["template"] not in SUPPORTED_TEMPLATES:
        raise ValueError(f"可追溯 runner 支持模板 {', '.join(sorted(SUPPORTED_TEMPLATES))}。")
    settings = training.generation_settings(plan, max_new_tokens, bf16=config["bf16"])
    source = None
    source_manifest_sha256 = None
    if adapter_run is not None:
        source = training.verify_training_artifacts(bundle, adapter_run)
        if source["mode"] != "train":
            raise ValueError("已有适配器须来自带优化器更新记录的训练归档。")
        source_manifest_sha256 = training.sha256_file(Path(adapter_run) / "artifact_manifest.json")
    evaluation_plan = None
    if eval_rows is not None:
        evaluation_plan = training.verify_evaluation_plan(
            Path(bundle) / "evaluation_plan.json", eval_rows, bundle_data, max_new_tokens,
            mode=mode, training_manifest_sha256=source_manifest_sha256,
        )
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    run = {key: plan[key] for key in ("bundle_sha256", "dataset_id", "snapshot_sha256", "base_model", "template",
                                      "config_sha256", "prompt_version", "traceable_runner")}
    run.update(run_id="sft_" + uuid.uuid4().hex, status="running", started_at=_now(), base_only=base_only, mode=mode,
               optimizer_steps=0, supervised_tokens=0, adapter_reloaded=False, evaluation=None)
    _write_json(output / "run.json", run)
    try:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("可追溯 SFT 需要一张可见的 NVIDIA GPU，请配置 CUDA_VISIBLE_DEVICES。")
        if config["bf16"] and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("此 GPU 不支持原生 BF16。")
        run["environment"] = _runtime(torch)
        run["compute_dtype"] = "bfloat16" if config["bf16"] else "float32"
        tokenizer = _load_tokenizer(plan["base_model"])
        run["tokenizer"] = _tokenizer_identity(tokenizer)
        if mode == "train":
            prepared, rows = _prepare_examples(bundle_data, tokenizer)
            _write_jsonl(output / "preprocessing.jsonl", rows)
            run["preprocessing"] = {"accepted": len(prepared), "dropped": len(rows) - len(prepared)}
            if not prepared:
                raise ValueError("训练样本经长度和监督 token 检查后全部被过滤。")
            run.update(_train(torch, tokenizer, bundle_data, prepared, output,
                              stop_after_first_step=stop_after_first_step))
            if stop_after_first_step:
                run.update(status="stopped", stop_reason=FIRST_STEP_STOP, exit_code=0, finished_at=_now())
                _write_json(output / "run.json", run)
                training.write_artifact_manifest(output)
                return run
            gc.collect()
            torch.cuda.empty_cache()
        elif source is not None:
            adapter_run = Path(adapter_run)
            shutil.copytree(adapter_run / "adapter", output / "adapter")
            manifest = training.read_artifact_manifest(adapter_run)
            if training.sha256_file(adapter_run / "artifact_manifest.json") != source_manifest_sha256:
                raise ValueError("复制期间来源训练归档发生变化。")
            run["training_source"] = {
                "run_id": source["run_id"], "artifact_manifest_sha256": source_manifest_sha256,
                "bundle_sha256": source["bundle_sha256"], "adapter_sha256": training.adapter_digest(manifest["files"]),
                "optimizer_steps": source["optimizer_steps"], "supervised_tokens": source["supervised_tokens"],
                "training_elapsed_seconds": source["training_elapsed_seconds"],
                "lora_initialization_sha256": source["lora_initialization_sha256"],
            }
            copied = {"adapter/" + path.relative_to(output / "adapter").as_posix(): training.sha256_file(path)
                      for path in (output / "adapter").rglob("*") if path.is_file()}
            if training.adapter_digest(copied) != run["training_source"]["adapter_sha256"]:
                raise ValueError("回载前复制的适配器与来源训练归档不一致。")
        if mode == "base":
            model = _load_base(torch, plan["base_model"], config)
        else:
            model, tokenizer = _restore_adapter(torch, plan, config, output)
            if _tokenizer_identity(tokenizer) != run["tokenizer"]:
                raise ValueError("回载 tokenizer 与训练所用的锁定 tokenizer 不匹配。")
            run.update(adapter_reloaded=True, reload_check=RELOAD_CHECK)
        if eval_rows is not None:
            run["evaluation"] = _generate(torch, model, tokenizer, eval_rows, settings, output)
            if evaluation_plan is not None:
                run["evaluation"]["plan_sha256"] = digest(evaluation_plan)
                run["evaluation"]["protocol_id"] = evaluation_plan.get("protocol_id")
                run["evaluation"]["activation_id"] = evaluation_plan.get("activation_id")
            if not run["evaluation"]["completed"]:
                raise RuntimeError("评测输入全部生成失败，请查看逐题错误。")
        run.update(status="completed", exit_code=0, finished_at=_now())
        _write_json(output / "run.json", run)
        training.write_artifact_manifest(output)
    except Exception as exc:
        run.update(status="failed", exit_code=1, error=f"{type(exc).__name__}: {exc}", finished_at=_now())
        if (output / "steps.jsonl").exists() and not (output / "consumption.jsonl").exists():
            steps = training.read_jsonl(output / "steps.jsonl")
            consumed = [row for step in steps for row in step["samples"]]
            _write_jsonl(output / "consumption.jsonl", consumed)
            run.update(optimizer_steps=len(steps), supervised_tokens=sum(row["supervised_tokens"] for row in consumed))
        _write_json(output / "run.json", run)
        raise
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation", "--eval", "--inputs", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--base-only", action="store_true")
    modes.add_argument("--adapter-run", type=Path)
    modes.add_argument("--mask-only", action="store_true")
    modes.add_argument("--stop-after-first-step", action="store_true")
    args = parser.parse_args()
    if args.mask_only:
        result = check_training_masks(args.bundle)
        args.output.mkdir(parents=True, exist_ok=False)
        rows = result.pop("records")
        _write_jsonl(args.output / "preprocessing.jsonl", rows)
        _write_json(args.output / "mask_check.json", result)
        if not result["accepted"]:
            raise ValueError("掩码检查未找到可监督的样本。")
    else:
        result = run_sft(args.bundle, args.output, evaluation=args.evaluation,
                         max_new_tokens=args.max_new_tokens, base_only=args.base_only, adapter_run=args.adapter_run,
                         stop_after_first_step=args.stop_after_first_step)
    print(canonical_json(result))


if __name__ == "__main__":
    main()
