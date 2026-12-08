"""Build and freeze the formal 256/80/100 TAT-QA SFT protocol with blind controlled defects.

Follows the controlled label-corruption paradigm established in training-data attribution
studies (Koh & Liang, ICML 2017; Ghorbani & Zou, ICML 2019; Pruthi et al., NeurIPS 2020):
the clean official TAT-QA splits are isolated by table/context group and excluded from all
historical runs, then deterministic, domain-grounded supervision defects are injected solely
into the training split while keeping the corruption manifest strictly outside the experiment
store and invisible to diagnosis and ranking.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from thesis_system import PROJECT_ROOT, sft_runner
from thesis_system.engine import tatqa
from thesis_system.engine.contracts import canonical_json, digest
from thesis_system.sft import data as sft_data
from thesis_system.sft import operations
from thesis_system.sft import repair as sft_repair
from thesis_system.sft import training as sft_training
from thesis_system.storage.store import Store, atomic_write, jsonl


CORRUPTION_VERSION = "tatqa-controlled-corruption/1"
DEFAULT_COUNTS = {"train": 256, "dev": 80, "test": 100}
DEFAULT_DEFECTS = {"unit_confusion_percent": 12, "unit_confusion_monetary": 8, "year_column": 16, "non_target_unparseable": 16}
DEFAULT_TRAIN_OVERRIDES = {
    "num_train_epochs": 3.0,
    "max_steps": -1,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 16,
    "cutoff_len": 2048,
    "learning_rate": 0.0001,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.03,
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "seed": 17,
    "data_seed": 17,
}


def _select_clean_splits(cache_dir: Path, counts: dict[str, int]):
    exclude_paths = [PROJECT_ROOT / path for path in sft_data.HISTORICAL_INPUTS if (PROJECT_ROOT / path).is_file()]
    history, historical_sources = sft_data._read_history(exclude_paths)
    official_dev = sft_data._public_source(cache_dir, "dev")
    preview_history = [
        {"product_id": "tatqa-" + doc["table"]["uid"], "context": tatqa._context(doc)}
        for doc in sft_data._preview_documents(official_dev)
    ]
    blocked = sft_data._ContextIndex(sft_data._context_signatures([*history, *preview_history]))
    splits, oracles = {}, {}
    for split, source_name in (("test", "test_gold"), ("dev", "dev"), ("train", "train")):
        docs = sft_data._public_source(cache_dir, source_name)
        splits[split], oracles[split] = sft_data._choose_tatqa(docs, split, counts[split], blocked)
        for signature in sft_data._context_signatures(splits[split]):
            blocked.add(signature)
    sft_data.check_split_isolation(splits, history=history)
    return splits, oracles, historical_sources, sorted(row["product_id"] for row in preview_history)


def _deterministic_rank(bucket: str, sample_id: str) -> str:
    return digest([CORRUPTION_VERSION, bucket, sample_id])


def _inject_controlled_defects(train_records: list[dict], train_oracles: list[dict], targets: dict[str, int]):
    """Inject deterministic, material-grounded supervision defects blind to dev/test splits."""
    by_id = {row["sample_id"]: row for row in train_records}
    gold_by_id = {row["sample_id"]: row for row in train_oracles}

    percent_pool, monetary_pool, year_pool, non_target_pool = [], [], [], []
    for sid, rec in sorted(by_id.items()):
        g = gold_by_id[sid]
        labels = set(g.get("target_errors", []))
        if "year_column" in labels and g.get("year_alternatives"):
            alt = g["year_alternatives"][0]
            yc_cand = {**rec, "answer": sft_data._format_answer(alt["value"], alt["scale"], g["evidence_ids"])}
            yc_audit = sft_repair._audit(yc_cand, g, {})
            if yc_audit["status"] == "verified_defect" and "year_column" in yc_audit["target_errors"]:
                year_pool.append(sid)
            if "unit_confusion" in labels and g["scale"] != "percent":
                uc_cand = {**rec, "answer": sft_data._format_answer(g["value"], "percent", g["evidence_ids"])}
                uc_audit = sft_repair._audit(uc_cand, g, {})
                if uc_audit["status"] == "verified_defect" and "unit_confusion" in uc_audit["target_errors"]:
                    monetary_pool.append(sid)
        elif "unit_confusion" in labels:
            wrong_scale = "million" if g["scale"] == "percent" else "percent"
            uc_cand = {**rec, "answer": sft_data._format_answer(g["value"], wrong_scale, g["evidence_ids"])}
            uc_audit = sft_repair._audit(uc_cand, g, {})
            if uc_audit["status"] == "verified_defect" and "unit_confusion" in uc_audit["target_errors"]:
                (percent_pool if g["scale"] == "percent" else monetary_pool).append(sid)
        elif not labels:
            non_target_pool.append(sid)

    selected: dict[str, str] = {}
    def pick(pool: list[str], bucket: str, n: int):
        available = [sid for sid in pool if sid not in selected]
        available.sort(key=lambda sid: _deterministic_rank(bucket, sid))
        if len(available) < n:
            raise ValueError(f"受控缺陷池 {bucket} 可用条数 {len(available)} 少于目标 {n}。")
        for sid in available[:n]:
            selected[sid] = bucket

    pick(percent_pool, "unit_confusion_percent", targets["unit_confusion_percent"])
    pick(monetary_pool, "unit_confusion_monetary", targets["unit_confusion_monetary"])
    pick(year_pool, "year_column", targets["year_column"])
    pick(non_target_pool, "non_target_unparseable", targets["non_target_unparseable"])

    corrupted_records = []
    manifest_entries = []
    for rec in train_records:
        sid = rec["sample_id"]
        bucket = selected.get(sid)
        if bucket is None:
            corrupted_records.append(rec)
            continue
        g = gold_by_id[sid]
        citations = " ".join(f"[{eid}]" for eid in g["evidence_ids"])
        if bucket == "unit_confusion_percent":
            new_answer = sft_data._format_answer(g["value"], "million", g["evidence_ids"])
            detail = {"expected_scale": "percent", "injected_scale": "million"}
        elif bucket == "unit_confusion_monetary":
            new_answer = sft_data._format_answer(g["value"], "percent", g["evidence_ids"])
            detail = {"expected_scale": g["scale"], "injected_scale": "percent"}
        elif bucket == "year_column":
            alt = g["year_alternatives"][0]
            new_answer = sft_data._format_answer(alt["value"], alt["scale"], g["evidence_ids"])
            detail = {
                "expected_value": g["value"], "expected_scale": g["scale"],
                "injected_value": alt["value"], "injected_scale": alt["scale"],
                "substituted_year": alt["year"], "reason": alt["reason"],
            }
        else:
            new_answer = f"Refer to the reported financial material for the exact figure.\nEvidence: {citations}"
            detail = {"expected_value": g["value"], "expected_scale": g["scale"], "noise_kind": "unparseable_prose"}
        updated = {**rec, "answer": new_answer}
        audit_check = sft_repair._audit(updated, g, {})
        corrupted_records.append(updated)
        manifest_entries.append({
            "sample_id": sid,
            "product_id": rec["product_id"],
            "defect_bucket": bucket,
            "clean_answer": rec["answer"],
            "corrupted_answer": new_answer,
            "clean_record_sha256": digest(rec),
            "corrupted_record_sha256": digest(updated),
            "expected_audit_status": audit_check["status"],
            "expected_target_errors": audit_check.get("target_errors", []),
            "detail": detail,
        })

    return corrupted_records, manifest_entries


def _split_breakdown(oracles: list[dict]) -> dict[str, int]:
    return {
        "total": len(oracles),
        "unit_confusion": sum("unit_confusion" in g.get("target_errors", []) for g in oracles),
        "year_column": sum("year_column" in g.get("target_errors", []) for g in oracles),
        "both_targets": sum(len(g.get("target_errors", [])) == 2 for g in oracles),
        "non_target": sum(not g.get("target_errors") for g in oracles),
    }


def _write_json(path: Path, value: object) -> None:
    atomic_write(path, (canonical_json(value) + "\n").encode("utf-8"))


def build_formal_protocol(
    out_dir: Path,
    *,
    cache_dir: Path,
    counts: dict[str, int] | None = None,
    defects: dict[str, int] | None = None,
    train_overrides: dict | None = None,
    run_mask_check: bool = True,
) -> dict:
    counts = dict(DEFAULT_COUNTS if counts is None else counts)
    defects = dict(DEFAULT_DEFECTS if defects is None else defects)
    overrides = dict(DEFAULT_TRAIN_OVERRIDES if train_overrides is None else train_overrides)
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    splits, oracles, historical_sources, excluded_previews = _select_clean_splits(cache_dir, counts)
    corrupted_train, corruption_entries = _inject_controlled_defects(splits["train"], oracles["train"], defects)

    store = Store(out_dir / "state")
    blobs = {
        "train": jsonl(corrupted_train),
        "dev": jsonl(splits["dev"]),
        "test": jsonl(splits["test"]),
        "dev_gold": jsonl(oracles["dev"]),
        "test_gold": jsonl(oracles["test"]),
        "train_gold": jsonl(oracles["train"]),
    }
    source_meta = {
        "kind": "controlled_corruption",
        "base_dataset": "TAT-QA",
        "revision": tatqa.REVISION,
        "license": tatqa.ATTRIBUTION["license"],
        "license_url": tatqa.ATTRIBUTION["license_url"],
        "files": [sft_data._source_description(split) for split in sft_data.TATQA_FILES],
        "corruption_version": CORRUPTION_VERSION,
        "corruption_summary": dict(Counter(entry["defect_bucket"] for entry in corruption_entries)),
        "excluded_history": historical_sources,
        "excluded_preview_contexts_count": len(excluded_previews),
    }
    options = operations.freeze_options(
        scenario="英文财报有据数值问答（受控缺陷注入正式对照）",
        primary_target="unit_confusion",
        max_non_target_drop=0.05,
        judge="numeric_only",
        base_model=sft_training.PILOT_MODEL_ID,
        revision=sft_training.PILOT_MODEL_REVISION,
        template="qwen3",
        max_new_tokens=384,
        bf16=True,
    )
    protocol = operations.freeze_uploads(store, blobs, source=source_meta, **options)

    # Verify full audit outcomes on the frozen corrupted training snapshot.
    frozen_train = store.read_records(protocol["datasets"]["train"]["dataset_id"])
    frozen_gold = {row["sample_id"]: row for row in sft_data.read_training_gold(store, protocol["protocol_id"])}
    audit_outcomes = Counter()
    quality_tiers = Counter()
    for rec in frozen_train:
        audit_res = sft_repair._audit(rec, frozen_gold.get(rec["sample_id"]), {})
        audit_outcomes[audit_res["status"]] += 1
        parsed, not_conflict, _ = sft_repair._quality_rank(rec)
        tier = "tier1_unparseable" if not parsed else ("tier2_unit_conflict" if not not_conflict else "tier3_other")
        quality_tiers[tier] += 1

    # Export immutable dev-stage training bundle for the original arm.
    bundle_dir = out_dir / "bundles" / "original-dev"
    if not bundle_dir.exists():
        overrides_path = out_dir / "train_overrides.json"
        _write_json(overrides_path, overrides)
        bundle_info = operations.export_protocol_bundle(
            store, protocol, bundle_dir, split="feedback", config=overrides_path,
        )
    else:
        bundle_info = sft_training.read_training_bundle(bundle_dir)["plan"]

    mask_summary = None
    if run_mask_check:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            sft_training.PILOT_MODEL_ID,
            revision=sft_training.PILOT_MODEL_REVISION,
            local_files_only=True,
            trust_remote_code=False,
        )
        mask_result = sft_runner.check_training_masks(bundle_dir, tokenizer=tokenizer)
        rows = mask_result.pop("records")
        masks_dir = out_dir / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)
        atomic_write(masks_dir / "preprocessing.jsonl", jsonl(rows))
        _write_json(masks_dir / "mask_check.json", mask_result)
        lengths = [row["input_tokens"] for row in rows if row["status"] == "accepted"]
        sups = [row["supervised_tokens"] for row in rows if row["status"] == "accepted"]
        mask_summary = {
            **mask_result,
            "max_input_tokens": max(lengths),
            "median_input_tokens": sorted(lengths)[len(lengths) // 2],
            "max_supervised_tokens": max(sups),
            "median_supervised_tokens": sorted(sups)[len(sups) // 2],
            "planned_optimizer_steps": sft_training.optimizer_steps(
                sft_training.read_training_bundle(bundle_dir)["config"], mask_result["accepted"],
            ),
        }

    # Store blind corruption ground truth strictly OUTSIDE the experiment store.
    blind_dir = out_dir / "blind_ground_truth"
    blind_dir.mkdir(parents=True, exist_ok=True)
    corruption_manifest = {
        "corruption_version": CORRUPTION_VERSION,
        "protocol_id": protocol["protocol_id"],
        "train_dataset_id": protocol["datasets"]["train"]["dataset_id"],
        "total_train": len(corrupted_train),
        "corrupted_count": len(corruption_entries),
        "corruption_rate": round(len(corruption_entries) / len(corrupted_train), 6),
        "counts_by_bucket": dict(Counter(entry["defect_bucket"] for entry in corruption_entries)),
        "entries": corruption_entries,
    }
    _write_json(blind_dir / "corruption_manifest.json", corruption_manifest)
    _write_json(out_dir / "protocol.json", protocol)

    summary = {
        "protocol_id": protocol["protocol_id"],
        "scenario": protocol["scenario"],
        "base_model": protocol["generation"]["base_model"],
        "scoring": protocol["scoring"],
        "splits": {name: _split_breakdown(oracles[name]) for name in ("train", "dev", "test")},
        "corruption": {
            "version": CORRUPTION_VERSION,
            "corrupted_count": len(corruption_entries),
            "total_train": len(corrupted_train),
            "corruption_rate": corruption_manifest["corruption_rate"],
            "counts_by_bucket": corruption_manifest["counts_by_bucket"],
            "audit_outcomes_on_full_train": dict(audit_outcomes),
            "general_quality_tiers_on_full_train": dict(quality_tiers),
            "manifest_path": str((blind_dir / "corruption_manifest.json").relative_to(PROJECT_ROOT)),
        },
        "bundle": {
            "path": str(bundle_dir.relative_to(PROJECT_ROOT)),
            "bundle_sha256": bundle_info["bundle_sha256"],
            "config_sha256": bundle_info["config_sha256"],
            "train_overrides": overrides,
        },
        "mask_check": mask_summary,
    }
    _write_json(out_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / ".thesis" / "sft-formal")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / ".thesis" / "sft-training-preflight" / "sources")
    args = parser.parse_args()
    summary = build_formal_protocol(args.out_dir, cache_dir=args.cache_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
