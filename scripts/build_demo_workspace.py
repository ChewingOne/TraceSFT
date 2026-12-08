"""Build a self-contained SYNTHETIC OFFLINE TUTORIAL workspace (8/4/4, B=4, 6 steps) for zero-GPU UI walkthroughs.

NOTE: This script generates a lightweight synthetic tutorial workspace (8 train / 4 dev / 4 holdout rows,
placeholder adapter files, synthetic predictions) so reviewers can click through every TraceSFT UI tab,
6-hop lineage trace, live tamper sandbox, and offline evidence projector in ~1 second without a GPU.

To independently verify the REAL formal 4-arm Qwen3-4B TAT-QA paper results (256/80/100, B=32, 48 steps,
holdout 22/35/42/38, steps [13, 25, 38]), run:
    python scripts/verify_formal_results.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from thesis_system import sft_cli, training
from thesis_system.contracts import digest
from thesis_system.sft import operations
from thesis_system.sft_compare import GROUPS
from thesis_system.sft_experiment_worker import run_experiment_worker
from thesis_system.sft_experiments import ExperimentService
from thesis_system.store import Store, jsonl


def _sample(sample_id: str, split: str, question: str, context_text: str, *, answer: str | None = None) -> dict:
    row = {
        "sample_id": sample_id,
        "product_id": f"filing-{sample_id}",
        "split": split,
        "question": question,
        "context": [{"evidence_id": f"ev-{sample_id}", "text": context_text}],
        "source": {"kind": "upload", "dataset": "tatqa-offline-demo", "revision": "1"},
        "task": "grounded_numeric",
    }
    return {**row, "answer": answer} if answer is not None else row


def _gold(
    row: dict,
    value: str,
    *,
    scale: str = "percent",
    answer_type: str = "arithmetic",
    unit_applicable: bool = True,
    derivation: str | None = None,
) -> dict:
    record = {
        "sample_id": row["sample_id"],
        "input_hash": digest({k: v for k, v in row.items() if k != "answer"}),
        "value": value,
        "scale": scale,
        "answer_type": answer_type,
        "unit_confusion_applicable": unit_applicable,
    }
    if derivation:
        record.update(derivation=derivation, evidence_ids=[row["context"][0]["evidence_id"]])
    return record


def _build_verified_archive(
    bundle_dir: Path,
    output_dir: Path,
    responses: dict[str, str],
    *,
    run_id: str,
    mode: str,
    source_archive: Path | None = None,
) -> Path:
    """Create a cryptographically verified archive matching production schema."""
    data = training.read_training_bundle(bundle_dir)
    plan, config = data["plan"], data["config"]
    eval_plan = training.read_json(bundle_dir / "evaluation_plan.json")
    items = training.read_jsonl(bundle_dir / "evaluation.jsonl")
    predictions = [
        {
            "sample_id": item["sample_id"],
            "input_hash": digest(item),
            "input_sha256": digest(item),
            "status": "completed",
            "finish_reason": "stop",
            "response": responses[item["sample_id"]],
        }
        for item in items
    ]
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    (output_dir / "predictions.jsonl").write_bytes(jsonl(predictions))

    run = {
        key: plan[key]
        for key in (
            "bundle_sha256",
            "dataset_id",
            "snapshot_sha256",
            "base_model",
            "template",
            "config_sha256",
            "traceable_runner",
            "prompt_version",
        )
    }
    run.update(
        run_id=run_id,
        status="completed",
        base_only=(mode == "base"),
        mode=mode,
        exit_code=0,
        lora_initialization_sha256="1" * 64 if mode == "train" else None,
        final_adapter_weights_sha256=digest(run_id) if mode == "train" else None,
        optimizer_steps=0,
        supervised_tokens=0,
        adapter_reloaded=(mode != "base"),
        tokenizer={"fingerprint": "2" * 64},
        environment={
            "sources_sha256": {"runner": "3" * 64},
            "package_versions": {"tracesft_offline_demo": "0.1.0"},
        },
        evaluation={
            "settings": eval_plan["settings"],
            "split": eval_plan["split"],
            "snapshot_sha256": digest(items),
            "plan_sha256": digest(eval_plan),
            "protocol_id": eval_plan["protocol_id"],
            "activation_id": eval_plan.get("activation_id"),
            "completed": len(items),
            "failed": 0,
            "record_count": len(items),
            "eos_token_ids": [151645],
            "prompt_index_sha256": "6" * 64,
            "input_index_sha256": digest([[row["sample_id"], row["input_hash"]] for row in predictions]),
        },
    )

    if mode == "train":
        adapter_dir = output_dir / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "base_model_name_or_path": plan["base_model"]["id"],
                    "revision": plan["base_model"]["revision"],
                    "r": 16,
                    "lora_alpha": 32,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (adapter_dir / "adapter_model.safetensors").write_text(f"tracesft-demo-adapter:{run_id}\n", encoding="utf-8")
        (adapter_dir / "tokenizer_config.json").write_text('{"tokenizer_class": "Qwen2Tokenizer"}', encoding="utf-8")

        receipts = []
        for idx, item in enumerate(data["planned_inputs"]):
            ans_tok = 29 if item["sample_id"].startswith("tutorial-unit-01") else (14 + (idx % 5) * 3)
            prompt_tok = 180 + idx * 11
            receipts.append(
                {
                    **item,
                    "prompt_tokens": prompt_tok,
                    "answer_tokens": ans_tok,
                    "input_tokens": prompt_tok + ans_tok + 1,
                    "masked_tokens": prompt_tok,
                    "truncated_tokens": 0,
                    "supervised_tokens": ans_tok + 1,
                    "status": "accepted",
                    "input_ids_sha256": digest(f"in:{item['sample_id']}"),
                    "labels_sha256": digest(f"lbl:{item['sample_id']}"),
                }
            )
        receipts_by_id = {item["sample_id"]: item for item in receipts}
        steps = []
        for step_no, (epoch, sample_ids) in enumerate(training.optimizer_windows(list(receipts_by_id), config), 1):
            consumed = [
                {
                    "sample_id": sid,
                    "source_record_sha256": receipts_by_id[sid]["source_record_sha256"],
                    "supervised_tokens": receipts_by_id[sid]["supervised_tokens"],
                    "optimizer_step": step_no,
                }
                for sid in sample_ids
            ]
            steps.append(
                {
                    "optimizer_step": step_no,
                    "samples": consumed,
                    "supervised_tokens": sum(r["supervised_tokens"] for r in consumed),
                    "epoch": epoch,
                    "learning_rate": round(0.0002 * (1.0 - 0.1 * step_no), 6),
                    "loss": round(1.85 - 0.19 * step_no, 4),
                    "gradient_norm": round(0.95 - 0.08 * step_no, 4),
                }
            )
        consumption = [row for step in steps for row in step["samples"]]
        (output_dir / "preprocessing.jsonl").write_bytes(jsonl(receipts))
        (output_dir / "steps.jsonl").write_bytes(jsonl(steps))
        (output_dir / "consumption.jsonl").write_bytes(jsonl(consumption))
        run.update(
            optimizer_steps=len(steps),
            supervised_tokens=sum(row["supervised_tokens"] for row in consumption),
            training_elapsed_seconds=42.5,
        )

    elif mode == "adapter_eval":
        assert source_archive is not None
        source_run = training.read_json(source_archive / "run.json")
        source_files = training.read_artifact_manifest(source_archive)["files"]
        shutil.copytree(source_archive / "adapter", output_dir / "adapter")
        run["training_source"] = {
            "run_id": source_run["run_id"],
            "bundle_sha256": source_run["bundle_sha256"],
            "artifact_manifest_sha256": training.sha256_file(source_archive / "artifact_manifest.json"),
            "adapter_sha256": training.adapter_digest(source_files),
            **{
                k: source_run[k]
                for k in (
                    "optimizer_steps",
                    "supervised_tokens",
                    "lora_initialization_sha256",
                    "training_elapsed_seconds",
                )
            },
        }

    (output_dir / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    training.write_artifact_manifest(output_dir)
    return output_dir


def build_demo_workspace(state_dir: Path, *, force: bool = True) -> Path:
    state_dir = state_dir.resolve()
    if force and state_dir.exists():
        shutil.rmtree(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    archives_dir = state_dir / "demo_archives"
    archives_dir.mkdir(parents=True, exist_ok=True)

    store = Store(state_dir)
    service = ExperimentService(store)

    # 8 isolated training rows with diverse defect classes:
    # - 3 unit-confusion rows (with deterministic arithmetic derivations -> 40-digit AST auto-replay)
    # - 2 format-noise rows (picked first by Static Quality Tier 1)
    # - 1 hidden year-column error (syntactically valid percentage, invisible to Static Quality, found by BM25 Diagnosis)
    # - 2 clean control rows
    train_rows = [
        _sample(
            "tutorial-unit-01-lease",
            "train",
            "What was the percentage increase in total operating lease liabilities from 2018 to 2019?",
            "Consolidated balance sheet note: total operating lease liabilities rose from 169.5 million in fiscal 2018 to 251.9 million in fiscal 2019 across warehouse hubs.",
            answer="Final answer: 48.61 million",
        ),
        _sample(
            "tutorial-unit-02-opmargin",
            "train",
            "What percentage of consolidated net revenue was operating income in 2019?",
            "Annual segment disclosure: consolidated net revenue reached 80 million dollars while operating income totaled 20 million dollars before tax.",
            answer="Final answer: 25 million",
        ),
        _sample(
            "tutorial-unit-03-grosspct",
            "train",
            "What percentage of software subscription revenue was gross profit?",
            "Cloud division summary: software subscription revenue stood at 150 thousand and gross profit equaled 45 thousand during the fourth quarter.",
            answer="Final answer: 30 thousand",
        ),
        _sample(
            "tutorial-fmt-04-unparseable",
            "train",
            "What was the effective corporate tax rate reported in the footnote?",
            "Tax reconciliation schedule: domestic statutory rate adjustments produced an effective corporate tax rate of 18.5 percent for the calendar year.",
            answer="Final answer: roughly eighteen and a half pct [see note]",
        ),
        _sample(
            "tutorial-fmt-05-malformed",
            "train",
            "What was the dividend payout ratio on common stock?",
            "Shareholder equity schedule: cash dividends declared represented 22.4 percent of net earnings attributable to common stockholders.",
            answer="Final answer: N/A refer to equity footnote B",
        ),
        _sample(
            "tutorial-year-06-hidden",
            "train",
            "What percentage of research expenditure was capitalized in 2019?",
            "R&D footnote table: capitalized engineering ratio was 14.2 percent in 2018 and rose to 18.6 percent in 2019 for aerospace avionics leases.",
            answer="Final answer: 14.2%",
        ),
        _sample(
            "tutorial-clean-07-ebitda",
            "train",
            "What was the adjusted EBITDA margin for industrial automation?",
            "Industrial automation segment posted adjusted EBITDA of 25 million on 200 million net billing, yielding a 12.5 percent margin.",
            answer="Final answer: 12.5%",
        ),
        _sample(
            "tutorial-clean-08-facilities",
            "train",
            "How many regional distribution centers operated at year end?",
            "Logistics footprint note: the retail network maintained 42 regional distribution centers across North America and Western Europe.",
            answer="Final answer: 42",
        ),
    ]
    train_gold = [
        _gold(train_rows[0], "48.61", scale="percent", derivation="(251.9 - 169.5) / 169.5"),
        _gold(train_rows[1], "25", scale="percent", derivation="20 / 80 * 100"),
        _gold(train_rows[2], "30", scale="percent", derivation="45 / 150 * 100"),
        _gold(train_rows[3], "18.5", scale="percent"),
        _gold(train_rows[4], "22.4", scale="percent"),
        _gold(train_rows[5], "18.6", scale="percent"),
        _gold(train_rows[6], "12.5", scale="percent", derivation="25 / 200 * 100"),
        _gold(train_rows[7], "42", scale="", answer_type="count", unit_applicable=False),
    ]

    # 4 isolated dev (feedback) rows sharing lexical terms with unit/year-column train records
    dev_rows = [
        _sample(
            "dev-lease-pct-01",
            "feedback",
            "What was the percentage change in operating lease liabilities across warehouse hubs?",
            "Property lease footnote: warehouse lease obligations expanded from 100 million to 140 million after fleet renewal.",
        ),
        _sample(
            "dev-opmargin-pct-02",
            "feedback",
            "What percentage of consolidated net revenue was operating income?",
            "Quarterly earnings release: consolidated net revenue hit 400 million and operating income reached 100 million.",
        ),
        _sample(
            "dev-rd-year-03",
            "feedback",
            "What percentage of research expenditure was capitalized in 2019?",
            "Avionics engineering schedule: capitalized research expenditure accounted for 16.0 percent in 2018 and 21.5 percent in 2019.",
        ),
        _sample(
            "dev-count-nontarget-04",
            "feedback",
            "How many commercial aircraft were delivered during the quarter?",
            "Fleet expansion report: the carrier accepted delivery of 60 narrow-body commercial aircraft.",
        ),
    ]
    dev_gold = [
        _gold(dev_rows[0], "40", scale="percent"),
        _gold(dev_rows[1], "25", scale="percent"),
        _gold(dev_rows[2], "21.5", scale="percent"),
        _gold(dev_rows[3], "60", scale="", answer_type="count", unit_applicable=False),
    ]

    # 4 isolated synthetic holdout (model_test) rows for UI walkthrough (distinct IDs from formal TAT-QA study)
    test_rows = [
        _sample(
            "tutorial-holdout-pct-01",
            "model_test",
            "What was the percentage change in long-term deferred revenue?",
            "Deferred obligations note: long-term deferred revenue moved from 100 million to 99 million year over year.",
        ),
        _sample(
            "tutorial-holdout-scale-02",
            "model_test",
            "What was the change in foreign currency translation loss (in millions)?",
            "Comprehensive income statement: foreign currency translation adjustment declined by 0.7 million dollars in Q4.",
        ),
        _sample(
            "tutorial-holdout-margin-03",
            "model_test",
            "What percentage of hardware revenue was service margin?",
            "Enterprise services table: service margin stood at 50 million against 200 million in enterprise hardware billing.",
        ),
        _sample(
            "tutorial-holdout-count-04",
            "model_test",
            "How many manufacturing plants received ISO certification?",
            "Compliance audit summary: exactly 18 manufacturing plants completed annual ISO-9001 certification.",
        ),
    ]
    test_gold = [
        _gold(test_rows[0], "-1", scale="percent"),
        _gold(test_rows[1], "-0.7", scale="million", answer_type="arithmetic", unit_applicable=True),
        _gold(test_rows[2], "25", scale="percent"),
        _gold(test_rows[3], "18", scale="", answer_type="count", unit_applicable=False),
    ]

    protocol = sft_cli.freeze_uploads(
        store,
        {
            "train": jsonl(train_rows),
            "dev": jsonl(dev_rows),
            "test": jsonl(test_rows),
            "dev_gold": dev_gold,
            "test_gold": test_gold,
            "train_gold": train_gold,
        },
        source={"kind": "upload", "dataset": "tracesft-synthetic-tutorial", "revision": "1"},
        **sft_cli.freeze_options(scenario="Synthetic Financial QA Tutorial (8/4/4, Offline UI Walkthrough)", max_new_tokens=32),
    )

    exp_id = service.create_experiment(
        "TraceSFT Synthetic Offline Tutorial (8/4/4, B=4, 6 Steps)",
        "Lightweight synthetic tutorial workspace for zero-GPU UI interaction. See formal_audit_bundle/ for the 256/80/100 TAT-QA study.",
        protocol["protocol_id"],
    )["experiment_id"]

    def run_stage(action: str, *, group: str | None = None, split: str = "feedback", options: dict | None = None) -> dict:
        queued = service.queue_stage(exp_id, action, group=group, split=split, options=options)
        run_experiment_worker(service, once=True)
        job = next(j for j in service.get_experiment(exp_id)["jobs"] if j["job_id"] == queued["job_id"])
        if job["status"] != "completed":
            raise RuntimeError(f"Stage {action} ({group}/{split}) failed: {job['error']}")
        return job["result"]

    def score_arm(
        group: str,
        bundle_result: dict,
        split: str,
        responses: dict[str, str],
        *,
        source_archive: Path | None = None,
    ) -> Path:
        mode = "base" if group == "base" else ("adapter_eval" if source_archive else "train")
        arch_dir = archives_dir / f"{split}-{group}"
        _build_verified_archive(
            Path(bundle_result["bundle"]),
            arch_dir,
            responses,
            run_id=f"run-{split}-{group}",
            mode=mode,
            source_archive=source_archive,
        )
        run_stage(
            "score",
            group=group,
            split=split,
            options={"bundle_path": bundle_result["bundle"], "archive_path": str(arch_dir)},
        )
        return arch_dir

    # 6 optimizer steps across 3 epochs (window size = 2 * 2 = 4 over 8 samples -> 2 steps/epoch)
    train_overrides = {
        "overrides": {
            "max_steps": 6,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 2,
            "data_seed": 17,
        }
    }

    dev_responses = {
        "base": {
            "dev-lease-pct-01": "Final answer: 40 million",
            "dev-opmargin-pct-02": "Final answer: 25 million",
            "dev-rd-year-03": "Final answer: 16.0 million",
            "dev-count-nontarget-04": "Final answer: 60",
        },
        "original": {
            "dev-lease-pct-01": "Final answer: 40 million",
            "dev-opmargin-pct-02": "Final answer: 25 million",
            "dev-rd-year-03": "Final answer: 16.0%",
            "dev-count-nontarget-04": "Final answer: 60",
        },
        "general_quality": {
            "dev-lease-pct-01": "Final answer: 40%",
            "dev-opmargin-pct-02": "Final answer: 25 million",
            "dev-rd-year-03": "Final answer: 16.0%",
            "dev-count-nontarget-04": "Final answer: 60",
        },
        "diagnosis": {
            "dev-lease-pct-01": "Final answer: 40%",
            "dev-opmargin-pct-02": "Final answer: 25%",
            "dev-rd-year-03": "Final answer: 21.5%",
            "dev-count-nontarget-04": "Final answer: 60",
        },
    }

    train_archives: dict[str, Path] = {}
    for arm in ("base", "original"):
        bundle_res = run_stage("bundle", group=arm, split="feedback", options=train_overrides)
        train_archives[arm] = score_arm(arm, bundle_res, "feedback", dev_responses[arm])

    run_stage("diagnose")

    # Shared budget B = 4 across Static Quality vs. Diagnosis-Guided repair
    for strategy in ("general_quality", "diagnosis"):
        run_stage("plan_repair", options={"strategy": strategy, "budget": 4})
        run_stage("publish_repair", options={"strategy": strategy})
        bundle_res = run_stage("bundle", group=strategy, split="feedback", options=train_overrides)
        train_archives[strategy] = score_arm(strategy, bundle_res, "feedback", dev_responses[strategy])

    run_stage("compare", split="feedback")
    selection = run_stage("select")

    test_responses = {
        "base": {
            "tutorial-holdout-pct-01": "Final answer: -1.0 million",
            "tutorial-holdout-scale-02": "Final answer: -0.7",
            "tutorial-holdout-margin-03": "Final answer: 25 million",
            "tutorial-holdout-count-04": "Final answer: 18",
        },
        "original": {
            "tutorial-holdout-pct-01": "Final answer: -1.0",
            "tutorial-holdout-scale-02": "Final answer: -0.7",
            "tutorial-holdout-margin-03": "Final answer: 25%",
            "tutorial-holdout-count-04": "Final answer: 18",
        },
        "general_quality": {
            "tutorial-holdout-pct-01": "Final answer: -1.0",
            "tutorial-holdout-scale-02": "Final answer: -0.7",
            "tutorial-holdout-margin-03": "Final answer: 25%",
            "tutorial-holdout-count-04": "Final answer: 18",
        },
        "diagnosis": {
            "tutorial-holdout-pct-01": "Final answer: -1%",
            "tutorial-holdout-scale-02": "Final answer: -0.7 million",
            "tutorial-holdout-margin-03": "Final answer: 25%",
            "tutorial-holdout-count-04": "Final answer: 18",
        },
    }

    for arm in GROUPS:
        bundle_res = run_stage("bundle", group=arm, split="model_test")
        score_arm(
            arm,
            bundle_res,
            "model_test",
            test_responses[arm],
            source_archive=train_archives[arm] if arm != "base" else None,
        )

    run_stage("compare", split="model_test")

    # Sanity-verify 6-hop reverse lineage on patched synthetic tutorial record
    exp = service.get_experiment(exp_id)
    test_bundle = next(a for a in reversed(exp["artifacts"]) if a["kind"] == "bundle" and a["group"] == "diagnosis" and a["split"] == "model_test")
    traced = operations.trace_archive(
        store,
        protocol,
        Path(test_bundle["path"]),
        archives_dir / "model_test-diagnosis",
        training_archive=train_archives["diagnosis"],
        sample_id="tutorial-unit-01-lease",
    )
    steps_hit = [row["optimizer_step"] for row in traced["consumption"]]

    print(f"Built verified TraceSFT synthetic tutorial workspace at: {state_dir}")
    print(f"  Experiment ID   : {exp_id}")
    print(f"  Activation Lock : {selection['activation_id'][:16]}... (selected={selection['selected_group']})")
    print(f"  Jobs / Artifacts: {len(exp['jobs'])} jobs, {len(exp['artifacts'])} verified artifacts")
    print(f"  6-Hop Trace OK  : tutorial-unit-01-lease -> steps {steps_hit} ({sum(r['supervised_tokens'] for r in traced['consumption'])} tok)")
    return state_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state-dir",
        type=Path,
        default=REPO_ROOT / "demo_workspace",
        help="Destination directory for the offline TraceSFT SQLite + archive workspace.",
    )
    args = parser.parse_args()
    build_demo_workspace(args.state_dir)


if __name__ == "__main__":
    main()
