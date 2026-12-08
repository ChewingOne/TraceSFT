import tempfile
import unittest
from pathlib import Path

from thesis_system import sft_compare, sft_data, sft_repair, training
from thesis_system.contracts import canonical_json, digest
from thesis_system.store import Store, jsonl


def sample(sample_id, split, context, *, answer=None):
    row = {
        "sample_id": sample_id, "product_id": f"report-{sample_id}", "split": split,
        "question": "What percentage of net sales was operating income?",
        "context": [{"evidence_id": f"evidence-{sample_id}", "text": context}],
        "source": {"kind": "upload", "dataset": "fixture", "revision": "1"},
        "task": "grounded_numeric",
    }
    return {**row, "answer": answer} if answer is not None else row


def gold(row, value="25", *, derivation=None):
    record = {
        "sample_id": row["sample_id"], "input_hash": digest({key: value for key, value in row.items() if key != "answer"}),
        "value": value, "scale": "percent", "answer_type": "arithmetic", "unit_confusion_applicable": True,
    }
    if derivation:
        record.update(derivation=derivation, evidence_ids=[row["context"][0]["evidence_id"]])
    return record


class SFTDataTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.store = Store(self.path / "state")
        self.used = sample("used", "train", "Net sales were 80 million. Operating income was 20 million.",
                           answer="Final answer: 25 million")
        self.unused = sample("unused", "train", "Operating income equaled 50 million against net sales of 200 million.",
                             answer="Final answer: 25 million")
        self.dev = sample("dev", "feedback", "The company reported operating income of 100 and sales of 400.")
        self.test = sample("test", "model_test", "Operating income: 50. Net sales: 100.")
        self.ids = {
            split + "_id": self.store.register_bytes(jsonl(records), role)["dataset_id"]
            for split, records, role in (
                ("train", [self.used, self.unused], "sft_train"),
                ("dev", [self.dev], "eval_input"), ("test", [self.test], "eval_input"),
            )
        }

    def freeze(self):
        generation = training.generation_settings({
            "base_model": {"id": training.BASE_MODEL_ID, "revision": training.BASE_MODEL_REVISION},
            "template": "qwen3", "prompt_version": training.SFT_PROMPT_VERSION,
        }, 24)
        return sft_data.freeze_protocol(
            self.store, **self.ids, scenario="英文财报", targets={"unit_confusion": sft_data.TARGETS["unit_confusion"]},
            generation=generation, dev_gold=[gold(self.dev)], test_gold=[gold(self.test, "50")],
            train_gold=[gold(self.used, derivation="20 / 80 * 100"), gold(self.unused, derivation="50 / 200 * 100")],
        )

    def test_private_labels_and_split_overlap(self):
        protocol = self.freeze()
        protocol_id = protocol["protocol_id"]
        self.assertEqual(sft_data.list_protocols(self.store), [protocol])
        self.assertEqual(sft_data.read_protocol_gold(self.store, protocol_id, "model_test"), [gold(self.test, "50")])
        self.assertEqual(self.freeze(), protocol)
        copied = sample("overlap", "model_test", self.dev["context"][0]["text"].upper())
        with self.assertRaisesRegex(ValueError, "normalized_context"):
            sft_data.check_split_isolation({"dev": [self.dev], "test": [copied]})
        dev = sample("shingles-a", "feedback", " ".join(f"token{number}" for number in range(50)))
        test = sample("shingles-b", "model_test", " ".join(f"token{number}" for number in range(49)) + " new")
        with self.assertRaisesRegex(ValueError, "near_duplicate_context"):
            sft_data.check_split_isolation({"dev": [dev], "test": [test]})
        path = self.store.root / "sft" / "private_oracle" / protocol_id / "test.jsonl"
        path.write_bytes(jsonl([gold(self.test, "51")]))
        with self.assertRaisesRegex(ValueError, "指纹"):
            sft_data.read_protocol_gold(self.store, protocol_id, "model_test")

    def test_diagnose_and_repair_only_actually_consumed_rows(self):
        protocol = self.freeze()
        protocol_id = protocol["protocol_id"]
        bundle, output = self.path / "bundle", self.path / "output"
        dataset = self.store.get_dataset(self.ids["train_id"])
        records = self.store.read_records(dataset["dataset_id"])
        plan = training.export_training_bundle(records, dataset, bundle, config_overrides={"max_steps": 1, "gradient_accumulation_steps": 1, "data_seed": 1})
        (bundle / "evaluation.jsonl").write_bytes(jsonl([self.dev]))
        output.mkdir()
        adapter = output / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text(canonical_json({
            "base_model_name_or_path": plan["base_model"]["id"], "revision": plan["base_model"]["revision"],
        }), encoding="utf-8")
        (adapter / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (adapter / "adapter_model.safetensors").write_bytes(b"fixture")
        response = "Final answer: 25 million"
        input_hash = digest(self.dev)
        prediction = {"sample_id": "dev", "input_hash": input_hash, "input_sha256": input_hash,
                      "status": "completed", "response": response, "finish_reason": "stop"}
        (output / "predictions.jsonl").write_bytes(jsonl([prediction]))
        preprocessing = [
            {**record, "prompt_tokens": 16, "answer_tokens": 6, "input_tokens": 23, "masked_tokens": 16,
             "truncated_tokens": 0, "supervised_tokens": 7, "status": "accepted"}
            for record in training.read_jsonl(bundle / "planned_inputs.jsonl")
        ]
        (output / "preprocessing.jsonl").write_bytes(jsonl(preprocessing))
        consumption = {"sample_id": "used", "optimizer_step": 1, "source_record_sha256": digest(self.used),
                       "supervised_tokens": 7}
        (output / "consumption.jsonl").write_bytes(jsonl([consumption]))
        (output / "steps.jsonl").write_bytes(jsonl([{
            "optimizer_step": 1, "epoch": 1, "samples": [consumption], "supervised_tokens": 7,
            "loss": 1, "learning_rate": 0.001, "gradient_norm": 0.5,
        }]))
        run = {
            **{key: plan[key] for key in ("bundle_sha256", "dataset_id", "snapshot_sha256", "base_model",
                                          "template", "config_sha256")},
            "status": "completed", "exit_code": 0, "optimizer_steps": 1, "supervised_tokens": 7,
            "adapter_reloaded": True, "base_only": False, "mode": "train",
            "lora_initialization_sha256": "1" * 64, "final_adapter_weights_sha256": "2" * 64,
            "evaluation": {
                "snapshot_sha256": digest([self.dev]), "settings": protocol["generation"],
                "split": "feedback", "completed": 1, "failed": 0, "record_count": 1,
                "input_index_sha256": digest([["dev", input_hash]]),
            },
        }
        (output / "run.json").write_text(canonical_json(run), encoding="utf-8")
        training.write_artifact_manifest(output)
        archive_id = digest(training.read_artifact_manifest(output)["files"])
        score = sft_compare.score_archive(
            [self.dev], [gold(self.dev)],
            [{"sample_id": "dev", "input_sha256": input_hash, "response": response, "finish_reason": "stop"}],
            archive={"archive_id": archive_id, "split": "feedback"}, protocol=protocol,
        )
        diagnosis = sft_repair.diagnose_training(
            self.store, protocol_id=protocol_id, report=score, bundle=bundle, archive=output,
        )
        self.assertEqual([item["sample_id"] for item in diagnosis["usage"]], ["used"])
        self.assertEqual([item["sample_id"] for item in diagnosis["findings"][0]["candidates"]], ["used"])
        plans = [
            sft_repair.plan_training_repair(self.store, protocol_id=protocol_id, diagnosis=diagnosis,
                                            strategy=strategy, budget=2)
            for strategy in sft_repair.STRATEGIES
        ]
        for plan in plans:
            self.assertEqual(plan["reviewed_count"], 1)
            self.assertEqual(plan["patches"][0]["verification"]["method"], "replay_published_arithmetic")
            self.assertEqual(plan["patches"][0]["sample_id"], "used")
        self.assertEqual(plans[1]["reviews"][0]["matching_target_errors"], ["unit_confusion"])
        published = sft_repair.publish_training_repair(self.store, protocol_id=protocol_id, plan=plans[1])
        self.assertEqual(self.store.get_dataset(published["child_dataset_id"])["parents"], [self.ids["train_id"]])
        rows = {item["sample_id"]: item for item in self.store.read_records(published["child_dataset_id"])}
        self.assertEqual(rows["unused"], self.unused)
        self.assertIn("Final answer: 25%", rows["used"]["answer"])
        self.assertEqual(sft_repair.list_training_publications(self.store, protocol_id), [published])
        no_change = sft_repair.publish_training_repair(
            self.store, protocol_id=protocol_id, plan=plans[0], review={"reject": ["used"]},
        )
        self.assertEqual(no_change["outcome"], "no_changes")
        self.assertEqual(no_change["child_dataset_id"], self.ids["train_id"])
        self.assertEqual(self.store.get_dataset(self.ids["train_id"])["parents"], [])
        self.assertEqual({row["publication_id"] for row in sft_repair.list_training_publications(self.store, protocol_id)},
                         {published["publication_id"], no_change["publication_id"]})

    def test_audit_extracts_sentence_terminal_numbers_without_matching_versions(self):
        terminal = sample("term", "train", "The device tested 80 units and accepted 20.",
                          answer="Final answer: 25 million")
        terminal["question"] = "What percentage of units passed?"
        terminal_ref = gold(terminal, "25", derivation="20 / 80 * 100")
        audit_terminal = sft_repair._audit(terminal, terminal_ref, {})
        self.assertEqual(audit_terminal["status"], "verified_defect")
        self.assertEqual(audit_terminal["patch"]["verification"]["method"], "replay_published_arithmetic")

        decimal_terminal = sample("decterm", "train", "Sales were 80.0 and operating income was 20.0.",
                                  answer="Final answer: 25 million")
        decimal_ref = gold(decimal_terminal, "25", derivation="20.0 / 80.0 * 100")
        audit_decimal = sft_repair._audit(decimal_terminal, decimal_ref, {})
        self.assertEqual(audit_decimal["status"], "verified_defect")

        self.assertEqual(
            sft_repair._NUMBER.findall("Total 1,234.56. Delta -20. Ratio 20.5.3 v20 20kg 20.a 20..5 (80)."),
            ["1,234.56", "-20", "80"],
        )

    def test_audit_verifies_tatqa_ratio_percent_derivation_without_explicit_hundred(self):
        ratio = sample("ratio", "train", "Audit fees were 4,605,495 in 2018 and 4,703,830 in 2019.",
                       answer="Final answer: 2.14 million")
        ratio["question"] = "What is the percentage change in the audit fees from 2018 to 2019?"
        ratio_ref = gold(ratio, "2.14", derivation="(4,703,830-4,605,495)/4,605,495")
        audit_ratio = sft_repair._audit(ratio, ratio_ref, {})
        self.assertEqual(audit_ratio["status"], "verified_defect")
        self.assertTrue(audit_ratio["patch"]["verification"]["percent_ratio_scaled"])

        # Never double-scale formulas that already applied an implicit * 100 conversion.
        double_scaled_ref = gold(ratio, "214", derivation="(4,703,830-4,605,495)/4,605,495 * 100")
        audit_double = sft_repair._audit(ratio, double_scaled_ref, {})
        self.assertEqual(audit_double["status"], "manual_review")


if __name__ == "__main__":
    unittest.main()
