"""Exercise the SFT CLI with locally constructed archives and the production verifier."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from thesis_system import training
from thesis_system.contracts import digest
from thesis_system.store import jsonl

from tests.test_sft_data import gold, sample


def fixture_archive(bundle, output, responses, *, run_id, mode, source=None):
    data = training.read_training_bundle(bundle)
    plan, config = data["plan"], data["config"]
    eval_plan = training.read_json(bundle / "evaluation_plan.json")
    items = training.read_jsonl(bundle / "evaluation.jsonl")
    predictions = [
        {"sample_id": item["sample_id"], "input_hash": digest(item), "input_sha256": digest(item),
         "status": "completed", "finish_reason": "stop", "response": responses[item["sample_id"]]}
        for item in items
    ]
    output.mkdir()
    (output / "predictions.jsonl").write_bytes(jsonl(predictions))
    run = {key: plan[key] for key in ("bundle_sha256", "dataset_id", "snapshot_sha256", "base_model",
                                      "template", "config_sha256", "traceable_runner", "prompt_version")}
    run.update(
        run_id=run_id, status="completed", base_only=mode == "base", mode=mode, exit_code=0,
        lora_initialization_sha256="1" * 64 if mode == "train" else None,
        final_adapter_weights_sha256=digest(run_id) if mode == "train" else None,
        optimizer_steps=0, supervised_tokens=0, adapter_reloaded=mode != "base",
        tokenizer={"fingerprint": "2" * 64}, environment={"sources_sha256": {"runner": "3" * 64}, "package_versions": {"fixture": "1"}},
        evaluation={
            "settings": eval_plan["settings"], "split": eval_plan["split"], "snapshot_sha256": digest(items),
            "plan_sha256": digest(eval_plan), "protocol_id": eval_plan["protocol_id"],
            "activation_id": eval_plan.get("activation_id"),
            "completed": len(items), "failed": 0, "record_count": len(items),
            "eos_token_ids": [8], "prompt_index_sha256": "6" * 64,
            "input_index_sha256": digest([[row["sample_id"], row["input_hash"]] for row in predictions]),
        },
    )
    if mode == "train":
        adapter = output / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": plan["base_model"]["id"], "revision": plan["base_model"]["revision"],
        }), encoding="utf-8")
        (adapter / "adapter_model.safetensors").write_text(run_id, encoding="utf-8")
        (adapter / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        receipts = [
            {**item, "prompt_tokens": 16, "answer_tokens": 6, "input_tokens": 23, "masked_tokens": 16,
             "truncated_tokens": 0, "supervised_tokens": 7, "status": "accepted",
             "input_ids_sha256": "4" * 64, "labels_sha256": "5" * 64}
            for item in data["planned_inputs"]
        ]
        receipts_by_id = {item["sample_id"]: item for item in receipts}
        steps = []
        for number, (epoch, ids) in enumerate(training.optimizer_windows(list(receipts_by_id), config), 1):
            consumed = [
                {key: receipts_by_id[sample_id][key] for key in ("sample_id", "source_record_sha256", "supervised_tokens")}
                | {"optimizer_step": number}
                for sample_id in ids
            ]
            steps.append({
                "optimizer_step": number, "samples": consumed, "supervised_tokens": 7 * len(consumed),
                "epoch": epoch, "learning_rate": 0.0001, "loss": 1.5, "gradient_norm": 0.5,
            })
        consumption = [row for step in steps for row in step["samples"]]
        (output / "preprocessing.jsonl").write_bytes(jsonl(receipts))
        (output / "steps.jsonl").write_bytes(jsonl(steps))
        (output / "consumption.jsonl").write_bytes(jsonl(consumption))
        run.update(optimizer_steps=len(steps), supervised_tokens=sum(row["supervised_tokens"] for row in consumption),
                   training_elapsed_seconds=1.0)
    if mode == "adapter_eval":
        source_run = training.read_json(source / "run.json")
        source_files = training.read_artifact_manifest(source)["files"]
        shutil.copytree(source / "adapter", output / "adapter")
        run["training_source"] = {
            "run_id": source_run["run_id"], "bundle_sha256": source_run["bundle_sha256"],
            "artifact_manifest_sha256": training.sha256_file(source / "artifact_manifest.json"),
            "adapter_sha256": training.adapter_digest(source_files),
            **{key: source_run[key] for key in ("optimizer_steps", "supervised_tokens", "lora_initialization_sha256",
                                                "training_elapsed_seconds")},
        }
    (output / "run.json").write_text(json.dumps(run), encoding="utf-8")
    training.write_artifact_manifest(output)


class SFTPipelineTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.state = self.root / "state"

    def cli(self, *args, error=None):
        call = subprocess.run([sys.executable, "-m", "thesis_system", "--state-dir", str(self.state), "sft",
                               *(str(arg) for arg in args)], capture_output=True, text=True, check=False)
        if error is not None:
            self.assertNotEqual(call.returncode, 0)
            self.assertIn(error, call.stderr)
            return None
        self.assertEqual(call.returncode, 0, f"{' '.join(map(str, args))}\n{call.stderr}")
        return json.loads(call.stdout)

    def file(self, name, rows):
        path = self.root / name
        path.write_bytes(jsonl(rows))
        return path

    def test_repair_budget_model_selection_and_final_adapter_provenance(self):
        train = sample("train", "train", "Net sales were 80 million. Operating income was 20 million.",
                       answer="Final answer: 25 million")
        dev = sample("dev-target", "feedback", "The company reported sales of 400 and operating profits of 100.")
        other_dev = sample("dev-other", "feedback", "The shipping business operated a fleet of 60 tractor units.")
        test = sample("test-target", "model_test", "Margin equals operating income over sales. Entries are 50 and 200.")
        other_test = sample("test-other", "model_test", "There were 60 component models in the warehouse inventory.")
        non_target_dev = {**gold(other_dev, "60"), "scale": "", "answer_type": "count", "unit_confusion_applicable": False}
        non_target_test = {**gold(other_test, "60"), "scale": "", "answer_type": "count", "unit_confusion_applicable": False}
        metadata = self.root / "source.json"
        metadata.write_text('{"kind":"upload","name":"local pipeline fixture"}', encoding="utf-8")
        protocol = self.cli(
            "freeze", "--train", self.file("train.jsonl", [train]), "--dev", self.file("dev.jsonl", [dev, other_dev]),
            "--test", self.file("test.jsonl", [test, other_test]), "--train-gold",
            self.file("train-gold.jsonl", [gold(train, derivation="20 / 80 * 100")]),
            "--dev-gold", self.file("dev-gold.jsonl", [gold(dev), non_target_dev]),
            "--test-gold", self.file("test-gold.jsonl", [gold(test), non_target_test]),
            "--source-metadata", metadata, "--target", "unit_confusion", "--max-new-tokens", 16,
        )
        protocol_id = protocol["protocol_id"]
        opts = self.root / "train.json"
        opts.write_text('{"max_steps":1,"gradient_accumulation_steps":1}', encoding="utf-8")
        original = self.root / "original-bundle"
        self.cli("bundle", protocol_id, self.root / "premature-final", "--split", "model_test",
                 error="开发集模型锁定记录")
        self.cli("bundle", protocol_id, original, "--config", opts)
        self.assertFalse((original / "private_oracle").exists())
        outputs = {"dev-other": "Final answer: 60", "dev-target": "Final answer: 25 million"}
        train_archives, bundle_paths, report_paths = {}, {}, {}
        for group, mode in (("base", "base"), ("original", "train")):
            archive, report = self.root / f"{group}-dev", self.root / f"{group}-dev.json"
            fixture_archive(original, archive, outputs, run_id=group + "-dev", mode=mode)
            self.cli("score", protocol_id, archive, "--bundle", original, "--out", report)
            train_archives[group], bundle_paths[group], report_paths[group] = archive, original, report
        diagnosis = self.root / "diagnosis.json"
        self.cli("diagnose", protocol_id, report_paths["original"], train_archives["original"], "--bundle", original,
                 "--out", diagnosis)
        diagnosed = training.read_json(diagnosis)
        self.assertEqual([item["sample_id"] for item in diagnosed["usage"]], ["train"])
        self.assertEqual(diagnosed["findings"][0]["target_errors"], ["unit_confusion"])

        for strategy in ("general_quality", "diagnosis"):
            patch_plan = self.root / f"{strategy}-repairs.json"
            self.cli("plan-repair", protocol_id, "--strategy", strategy, "--budget", 1, "--diagnosis", diagnosis,
                     "--out", patch_plan)
            publication = self.cli("publish-repair", protocol_id, patch_plan)
            self.assertEqual(publication["reviewed_count"], 1)
            self.assertEqual(publication["patch_count"], 1)
            bundle, archive, report = (self.root / f"{strategy}-{suffix}" for suffix in ("bundle", "dev", "dev.json"))
            self.cli("bundle", protocol_id, bundle, "--config", opts, "--dataset-id", publication["child_dataset_id"])
            response = outputs | {"dev-target": "Final answer: 25%"} if strategy == "diagnosis" else outputs
            fixture_archive(bundle, archive, response, run_id=strategy + "-dev", mode="train")
            self.cli("score", protocol_id, archive, "--bundle", bundle, "--out", report)
            train_archives[strategy], bundle_paths[strategy], report_paths[strategy] = archive, bundle, report

        selection_path = self.root / "selection.json"
        selector = ["select"]
        for group, path in report_paths.items():
            selector.extend(["--" + group.replace("_", "-"), path])
        selection = self.cli(*selector, "--out", selection_path)
        self.assertEqual(selection["selected_group"], "diagnosis")
        self.assertEqual(selection["training_evidence"]["repairs"]["diagnosis"]["budget"], 1)

        final_paths = {}
        for group, dev_bundle in bundle_paths.items():
            archive = self.root / f"{group}-final"
            report = self.root / f"{group}-final.json"
            dataset_id = training.read_training_bundle(dev_bundle)["plan"]["dataset_id"]
            bundle = self.root / f"{group}-final-bundle"
            self.cli("bundle", protocol_id, bundle, "--config", opts, "--split", "model_test", "--dataset-id", dataset_id,
                     "--activation", selection_path)
            self.assertEqual(training.read_training_bundle(bundle)["plan"]["bundle_sha256"],
                             training.read_training_bundle(dev_bundle)["plan"]["bundle_sha256"])
            final_response = "Final answer: 25%" if group == "diagnosis" else "Final answer: 25 million"
            fixture_archive(bundle, archive, {"test-other": "Final answer: 60", "test-target": final_response},
                            run_id=group + "-final", mode="base" if group == "base" else "adapter_eval",
                            source=train_archives[group])
            self.cli("score", protocol_id, archive, "--bundle", bundle, "--activation", selection_path, "--out", report)
            final_paths[group] = report
            if group == "diagnosis":
                trace = self.cli("trace", protocol_id, archive, "--bundle", bundle, "--training-archive",
                                 train_archives[group], "--sample-id", "train")
                self.assertEqual(trace["source_training_run_id"], "diagnosis-dev")
                self.assertEqual(trace["sample"]["answer"], "Final answer: 25%\nEvidence: [evidence-train]")
                self.assertEqual(len(trace["repair_publications"]), 2)
                self.cli("trace", protocol_id, archive, "--bundle", bundle, "--training-archive",
                         train_archives["general_quality"], error="适配器来源不符")
        compare = ["compare"]
        for group, path in final_paths.items():
            compare.extend(["--" + group.replace("_", "-"), path])
        report = self.cli(*compare, "--activation", selection_path, "--out", self.root / "result.json")
        self.assertEqual(report["pair_count"], 2)
        self.assertEqual(report["diagnosis_minus_general_quality"]["target_error_rate"]["unit_confusion"], -1.0)


if __name__ == "__main__":
    unittest.main()
