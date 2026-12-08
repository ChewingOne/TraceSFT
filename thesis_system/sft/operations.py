"""Shared application operations for SFT data, model archives and comparisons."""

from __future__ import annotations

import fcntl
import json
import math
import tempfile
from pathlib import Path

from thesis_system.engine import deepseek_judge, sft_compare
from thesis_system.engine.contracts import canonical_json, digest
from thesis_system.engine.sft_compare import GROUPS
from thesis_system.sft import data as sft_data
from thesis_system.sft import repair as sft_repair
from thesis_system.sft import training
from thesis_system.sft.training import BASE_MODEL_ID, BASE_MODEL_REVISION, PILOT_MODEL_ID, PILOT_MODEL_REVISION
from thesis_system.storage.store import atomic_write, jsonl


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value, *, immutable=False):
    path = Path(path)
    payload = (canonical_json(value) + "\n").encode("utf-8")
    if not immutable:
        atomic_write(path, payload)
        return value
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            atomic_write(path, payload)
        elif path.read_bytes() != payload:
            raise ValueError(f"已有不同的归档记录：{path}")
    return value


def export_from_store(store, dataset_id, output, *, model=None, revision=None, template="qwen3", config=None):
    defaults = {BASE_MODEL_ID: BASE_MODEL_REVISION, PILOT_MODEL_ID: PILOT_MODEL_REVISION}
    model = model or BASE_MODEL_ID
    revision = revision or defaults.get(model)
    if revision is None:
        raise ValueError("其他基座模型需要显式指定 40 位 revision。")
    overrides = read_json(config) if isinstance(config, (str, Path)) else config
    if overrides is not None and not isinstance(overrides, dict):
        raise ValueError("训练参数必须是 JSON 对象。")
    return training.export_training_bundle(store.read_records(dataset_id), store.get_dataset(dataset_id), output,
                                           base_model_id=model, base_model_revision=revision, template=template,
                                           config_overrides=overrides)


def freeze_options(*, scenario, primary_target="unit_confusion", targets=None, max_non_target_drop=0.05,
                   judge="numeric_only", judge_max_tokens=384, base_model=PILOT_MODEL_ID, revision=None,
                   template="qwen3", max_new_tokens=384, bf16=True):
    targets = dict(sft_data.TARGETS) if targets is None else targets
    if primary_target not in targets or not math.isfinite(max_non_target_drop) or not 0 <= max_non_target_drop <= 1:
        raise ValueError("请选择协议内的主目标，并将非目标正确率最大降幅设为 0 到 1。")
    revision = revision or {PILOT_MODEL_ID: PILOT_MODEL_REVISION, BASE_MODEL_ID: BASE_MODEL_REVISION}.get(base_model)
    training._training_config(base_model, revision, template, {})
    if type(judge_max_tokens) is not int or not 1 <= judge_max_tokens <= 8192:
        raise ValueError("裁判 token 上限须为 1 到 8192 的整数。")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 8192:
        raise ValueError("生成 token 上限须为 1 到 8192 的整数。")
    generation = training.generation_settings({
        "base_model": {"id": base_model, "revision": revision},
        "template": template, "prompt_version": training.SFT_PROMPT_VERSION,
    }, max_new_tokens, bf16=bf16)
    judge_options = {"backend": "numeric_only"} if judge == "numeric_only" else {
        "backend": "deepseek", "model": deepseek_judge.validate_model(judge), "max_tokens": judge_max_tokens,
    }
    return {
        "scenario": scenario, "targets": targets, "generation": generation, "judge": judge_options,
        "primary_target": primary_target, "max_non_target_drop": max_non_target_drop,
    }


def import_public_protocol(store, *, cache_dir, train_count, dev_count, test_count, **options):
    imported = sft_data.import_tatqa(store, cache_dir=cache_dir, confirm=sft_data.TATQA_SOURCE,
                                    train_count=train_count, dev_count=dev_count, test_count=test_count)
    return sft_data.freeze_protocol(
        store, **{split + "_id": data["dataset_id"] for split, data in imported["datasets"].items()},
        dev_gold=imported["oracle_paths"]["dev"], test_gold=imported["oracle_paths"]["test"],
        source={"kind": "public", "name": "TAT-QA", "revision": imported["revision"],
                "license": imported["license"], "license_url": imported["license_url"], "files": imported["sources"]},
        import_id=imported["import_id"], **options,
    )


def freeze_uploads(store, blobs, *, source, **options):
    from thesis_system.engine.contracts import parse_dataset

    records = {
        split: parse_dataset(blobs[split], role)
        for split, role in (("train", "sft_train"), ("dev", "eval_input"), ("test", "eval_input"))
    }
    sft_data.check_split_isolation(records)
    datasets = {
        split + "_id": store.register_bytes(blobs[split], role)["dataset_id"]
        for split, role in (("train", "sft_train"), ("dev", "eval_input"), ("test", "eval_input"))
    }
    return sft_data.freeze_protocol(store, **datasets, source=source, **options,
                                    dev_gold=blobs["dev_gold"], test_gold=blobs["test_gold"],
                                    train_gold=blobs.get("train_gold"))


def _frozen_eval(store, protocol, split):
    part = {"feedback": "dev", "model_test": "test"}.get(split)
    if part is None:
        raise ValueError("请选择开发集反馈或最终测试集。")
    return store.read_records(protocol["datasets"][part]["dataset_id"])


def _selection_path(store, protocol_id):
    return store.root / "sft" / "selections" / (protocol_id + ".json")


def verify_activation(store, protocol_id, activation, *, activation_record=None):
    selection = Path(activation_record) if activation_record is not None else _selection_path(store, protocol_id)
    if not activation or not selection.is_file():
        raise ValueError("最终测试需要本工作区保存的开发集模型锁定记录。")
    body = {key: value for key, value in activation.items() if key != "activation_id"}
    if (read_json(selection) != activation or activation.get("protocol_id") != protocol_id
            or activation.get("activation_id") != digest(body)):
        raise ValueError("最终测试模型锁定记录与本工作区不一致。")
    return activation


def export_protocol_bundle(store, protocol, output, *, split="feedback", dataset_id=None, config=None, activation=None,
                           activation_record=None):
    if split == "model_test":
        verify_activation(store, protocol["protocol_id"], activation, activation_record=activation_record)
    parent = protocol["datasets"]["train"]["dataset_id"]
    dataset_id = dataset_id or parent
    dataset = store.get_dataset(dataset_id)
    if dataset_id != parent and parent not in dataset.get("parents", []):
        raise ValueError("训练包须使用协议冻结的父训练快照或其直接子版本。")
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"请指定新目录或空目录：{output}")
    rows = _frozen_eval(store, protocol, split)
    output.parent.mkdir(parents=True, exist_ok=True)
    generation = protocol["generation"]
    overrides = read_json(config) if config is not None else {}
    if not isinstance(overrides, dict):
        raise ValueError("训练参数必须是 JSON 对象。")
    bf16 = generation["compute_dtype"] == "bfloat16"
    if overrides.get("bf16", bf16) is not bf16:
        raise ValueError("训练计算精度须与冻结生成配置一致。")
    overrides["bf16"] = bf16
    with tempfile.TemporaryDirectory(prefix=".sft-export-", dir=output.parent) as tmp:
        stage = Path(tmp) / "bundle"
        result = export_from_store(store, dataset_id, stage, model=generation["base_model"]["id"],
                                   revision=generation["base_model"]["revision"],
                                   template=generation["template"], config=overrides)
        atomic_write(stage / "evaluation.jsonl", jsonl(rows))
        eval_plan = {
            "protocol_id": protocol["protocol_id"], "split": split, "evaluation_sha256": digest(rows),
            "record_count": len(rows), "settings": generation,
        }
        if split == "model_test":
            if not any(
                model["bundle_sha256"] == result["bundle_sha256"] for model in activation["models"].values()
            ) and dataset_id != parent:
                raise ValueError("最终测试训练包与开发集锁定的子版本和训练设置不符。")
            eval_plan["activation_id"] = activation["activation_id"]
            eval_plan["allowed_adapter_bundles"] = sorted({
                model["bundle_sha256"] for model in activation["models"].values() if model["bundle_sha256"]
            })
            eval_plan["allowed_training_manifests"] = sorted({
                model["training_manifest_sha256"] for model in activation["models"].values()
                if model["training_manifest_sha256"]
            })
        write_json(stage / "evaluation_plan.json", eval_plan)
        stage.replace(output)
    return {**result, "output_dir": str(output), "evaluation": eval_plan,
            "evaluation_input": str(output / "evaluation.jsonl")}


def _archive_root(path):
    path = Path(path)
    return path / "output" if not (path / "run.json").is_file() and (path / "output" / "run.json").is_file() else path


def verified_archive(bundle, path):
    root = _archive_root(path)
    declared = read_json(root / "run.json")
    base = declared.get("base_only") is True
    run = training.verify_training_artifacts(bundle, root, base_only=base)
    files = training.read_artifact_manifest(root)["files"]
    return root, run, digest(files), training.adapter_digest(files) if not base else None


def score_saved_archive(store, protocol, bundle, path, *, activation=None, activation_record=None):
    root, run, archive_id, adapter_id = verified_archive(bundle, path)
    info = run.get("evaluation")
    if info is None:
        raise ValueError("归档缺少逐题生成，请先在冻结题集上执行推理。")
    split = info["split"]
    rows = _frozen_eval(store, protocol, split)
    if info["snapshot_sha256"] != digest(rows) or info["settings"] != protocol["generation"]:
        raise ValueError("归档推理的冻结输入或生成设置与协议不一致。")
    model = {
        "base_model": run["base_model"], "adapter_sha256": adapter_id,
        "bundle_sha256": None if run["base_only"] else run["bundle_sha256"],
        "training_manifest_sha256": (
            run["training_source"]["artifact_manifest_sha256"] if run["mode"] == "adapter_eval" else
            training.sha256_file(root / "artifact_manifest.json") if run["mode"] == "train" else None
        ),
    }
    if split == "model_test":
        checked = verify_activation(store, protocol["protocol_id"], activation, activation_record=activation_record)
        if model not in checked["models"].values():
            raise ValueError("该模型身份未登记在开发集锁定记录中。")
    bundle_data = training.read_training_bundle(bundle)
    frozen = training.verify_evaluation_plan(
        Path(bundle) / "evaluation_plan.json", rows, bundle_data, info["settings"]["max_new_tokens"],
        mode=run["mode"], training_manifest_sha256=model["training_manifest_sha256"],
    )
    if frozen is not None and (
        frozen["protocol_id"] != protocol["protocol_id"] or info.get("protocol_id") != protocol["protocol_id"]
        or info.get("plan_sha256") != digest(frozen)
        or (split == "model_test" and (info.get("activation_id") != checked["activation_id"]
                                      or frozen.get("activation_id") != checked["activation_id"]))
    ):
        raise ValueError("逐题生成归档与冻结评测协议或模型锁定记录不匹配。")
    predictions = [
        {
            "sample_id": row["sample_id"], "input_sha256": row["input_hash"],
            "response": row.get("response") if row["status"] == "completed" else None,
            "error": (row.get("error") or "生成失败") if row["status"] == "failed" else None,
            "finish_reason": row.get("finish_reason"),
            "prompt_tokens_sha256": row.get("prompt_tokens_sha256"),
        }
        for row in training.read_jsonl(root / "predictions.jsonl")
    ]
    archive = {
        "archive_id": archive_id, "split": split, "adapter_sha256": adapter_id, "model_identity": model,
        "generation_identity": {"input": digest(rows), "settings": info["settings"], "tokenizer": run["tokenizer"],
                                "eos_token_ids": info["eos_token_ids"],
                                "sources": run["environment"]["sources_sha256"],
                                "packages": run["environment"]["package_versions"]},
        "training": {key: run[key] for key in (
            "dataset_id", "snapshot_sha256", "config_sha256", "optimizer_steps", "supervised_tokens",
        )} | {"lora_initialization_sha256": run.get("lora_initialization_sha256")},
        "run_id": run["run_id"], "mode": run["mode"],
        "prompt_index_sha256": info["prompt_index_sha256"],
        "consumption_sha256": digest(training.read_jsonl(root / "consumption.jsonl")) if run["mode"] == "train" else None,
        "timing": {
            key: run.get(key) for key in (
                "started_at", "finished_at", "training_elapsed_seconds", "supervised_tokens_per_second",
                "training_peak_allocated_gpu_bytes", "training_peak_reserved_gpu_bytes",
            )
        } | {"generation_elapsed_seconds": info.get("generation_elapsed_seconds")},
    }
    archive["autodl"] = _autodl_cost(root)
    return sft_compare.score_archive(rows, sft_data.read_protocol_gold(store, protocol["protocol_id"], split),
                                     predictions, archive=archive, protocol=protocol,
                                     cache_dir=store.root / "sft" / "judge_responses")


def _autodl_cost(root):
    if root.name != "output" or root.parent.name != "archive":
        return None
    journal = root.parent.parent / "task.json"
    if not journal.is_file():
        return None
    task = read_json(journal)
    if (task.get("archive", {}).get("artifact_manifest_sha256") !=
            training.sha256_file(root / "artifact_manifest.json")):
        raise ValueError("AutoDL 任务记录与运行归档指纹不匹配。")
    return {key: task.get(key) for key in (
        "instance_uuid", "observed_open_window_seconds", "estimated_compute_cny", "shutdown_status",
    )}


def trace_archive(store, protocol, bundle, path, *, training_archive=None, sample_id=None):
    root, run, archive_id, adapter_id = verified_archive(bundle, path)
    identity = {"archive_id": archive_id, "run_id": run["run_id"], "mode": run["mode"],
                "adapter_sha256": adapter_id, "evaluation": run.get("evaluation")}
    if run["mode"] == "base":
        return identity
    source_root, source = root, run
    if run["mode"] == "adapter_eval":
        if training_archive is None:
            raise ValueError("请提供 adapter-only 推理所载入的原训练归档。")
        source_root, source, _, source_adapter = verified_archive(bundle, training_archive)
        reference = {
            "run_id": source["run_id"], "bundle_sha256": source["bundle_sha256"],
            "adapter_sha256": source_adapter,
            "artifact_manifest_sha256": training.sha256_file(source_root / "artifact_manifest.json"),
        }
        if source["mode"] != "train" or any(run["training_source"].get(key) != value for key, value in reference.items()):
            raise ValueError("提供的训练归档与推理所用的适配器来源不符。")
    dataset = store.get_dataset(source["dataset_id"])
    parent = protocol["datasets"]["train"]["dataset_id"]
    if dataset["snapshot_hash"] != source["snapshot_sha256"] or (
            dataset["dataset_id"] != parent and parent not in dataset["parents"]
    ):
        raise ValueError("运行的训练快照与冻结协议不符。")
    receipts = training.read_jsonl(source_root / "consumption.jsonl")
    records = {row["sample_id"]: row for row in store.read_records(source["dataset_id"])}
    rows = [row for row in receipts if sample_id is None or row["sample_id"] == sample_id]
    if sample_id is not None and sample_id not in records:
        raise ValueError(f"训练快照中找不到样本 {sample_id}。")
    if any(row["sample_id"] not in records or digest(records[row["sample_id"]]) != row["source_record_sha256"]
           for row in rows):
        raise ValueError("消费回执和训练快照逐条指纹不一致。")
    publications = [row for row in sft_repair.list_training_publications(store, protocol["protocol_id"])
                    if row["child_dataset_id"] == dataset["dataset_id"]]
    return {
        **identity, "source_training_run_id": source["run_id"], "train_dataset_id": dataset["dataset_id"],
        "parent_ids": dataset["parents"], "snapshot_sha256": dataset["snapshot_hash"],
        "optimizer_steps": source["optimizer_steps"], "supervised_tokens": source["supervised_tokens"],
        "sample": records[sample_id] if sample_id else None, "consumption": rows, "repair_publications": publications,
    }


def comparison_training_evidence(store, protocol, reports, *, selection=None, publications=None):
    training_archives = {group: reports[group]["archive"] for group in GROUPS}
    if selection is not None:
        return selection["training_evidence"]
    parent = protocol["datasets"]["train"]
    baseline = training_archives["original"]["training"]
    if baseline["dataset_id"] != parent["dataset_id"] or baseline["snapshot_sha256"] != parent["snapshot_hash"]:
        raise ValueError("原始训练组需要使用冻结的父快照。")
    if any(training_archives[group]["mode"] != "train" for group in GROUPS[1:]):
        raise ValueError("开发集的三组 SFT 需要带实际优化器记录的训练归档。")
    if any(training_archives[group]["training"][field] != baseline[field]
           for group in GROUPS[2:] for field in ("config_sha256", "optimizer_steps", "lora_initialization_sha256")):
        raise ValueError("三组训练的配置、LoRA 初始化或实际优化器步数不同。")
    if len({training_archives[group]["run_id"] for group in GROUPS}) != len(GROUPS):
        raise ValueError("四个对照组需要独立运行。")
    registered = sft_repair.list_training_publications(store, protocol["protocol_id"])
    chosen = {}
    for group in GROUPS[2:]:
        reference = (publications or {}).get(group)
        info = training_archives[group]["training"]
        matches = [row for row in registered if row["strategy"] == group
                   and row["child_dataset_id"] == info["dataset_id"] and row["child_snapshot_sha256"] == info["snapshot_sha256"]
                   and row["consumption_sha256"] == training_archives["original"]["consumption_sha256"]
                   and (reference is None or row["publication_id"] == reference)]
        if len(matches) != 1:
            raise ValueError(f"{group} 需要与原始训练消费和子快照匹配的唯一修复发布，可显式指定发布 ID。")
        chosen[group] = {key: matches[0][key] for key in (
            "publication_id", "repair_id", "diagnosis_id", "budget", "reviewed_count", "patch_count", "outcome",
        )}
    if any(chosen["general_quality"][field] != chosen["diagnosis"][field]
           for field in ("budget", "reviewed_count", "diagnosis_id")):
        raise ValueError("两组修复需要相同的诊断来源、审核预算与实际审核数。")
    return {
        "training": {group: {**training_archives[group]["training"], "run_id": training_archives[group]["run_id"],
                             "timing": training_archives[group]["timing"],
                             "autodl": training_archives[group]["autodl"]} for group in GROUPS},
        "repairs": chosen,
    }
