import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from thesis_system import sft_runner, training
from thesis_system.contracts import digest
from thesis_system.finance import generate_demo
from thesis_system.store import Store, jsonl


class TokenizerFixture:
    eos_token_id = 8
    all_special_ids = (8,)

    def encode(self, text, *, add_special_tokens):
        return [ord(char) for char in text]


class TrainingTraceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        store = Store(self.root / "state")
        samples = generate_demo()["train"][:4]
        for index, sample in enumerate(samples):
            sample["answer"] = "x" * (10 if index == 0 else 2)
        dataset = store.register_bytes(jsonl(samples), "sft_train")
        self.bundle = self.root / "bundle"
        self.plan = training.export_training_bundle(
            store.read_records(dataset["dataset_id"]), dataset, self.bundle,
            base_model_id=training.PILOT_MODEL_ID, base_model_revision=training.PILOT_MODEL_REVISION,
            config_overrides={"cutoff_len": 8, "max_steps": 3, "gradient_accumulation_steps": 2},
        )

    def test_bundle_rejects_changed_sharegpt(self):
        self.assertEqual(training.read_training_bundle(self.bundle)["config"]["max_steps"], 3)
        data = self.bundle / "sft.json"
        data.write_bytes(data.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            training.read_training_bundle(self.bundle)

    def test_mask_and_actual_optimizer_receipts(self):
        data = training.read_training_bundle(self.bundle)
        with patch.object(sft_runner, "_prompt_ids", return_value=[3, 4, 5]):
            prepared, receipts = sft_runner._prepare_examples(data, TokenizerFixture())
        dropped = [row for row in receipts if row["status"] == "dropped"]
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0]["reason"], "exceeds_cutoff_preserving_full_prompt_and_answer")
        self.assertEqual(prepared[0]["labels"], [-100, -100, -100, 120, 120, 8])
        steps = []
        for number, (epoch, examples) in enumerate(training.optimizer_windows(prepared, data["config"]), 1):
            consumed = [dict((key, row["receipt"][key]) for key in (
                "sample_id", "source_record_sha256", "supervised_tokens",
            )) | {"optimizer_step": number} for row in examples]
            steps.append({"optimizer_step": number, "epoch": epoch, "samples": consumed, "loss": 1.5,
                          "gradient_norm": 0.17, "learning_rate": 0.0001, "supervised_tokens": 3 * len(consumed)})
        self.assertEqual([len(step["samples"]) for step in steps], [2, 1, 2])
        output = self.root / "output"
        (output / "adapter").mkdir(parents=True)
        run = {key: self.plan[key] for key in ("bundle_sha256", "dataset_id", "snapshot_sha256", "base_model",
                                               "template", "config_sha256")}
        run.update(status="completed", exit_code=0, mode="train", base_only=False, adapter_reloaded=True,
                   optimizer_steps=3, supervised_tokens=15)
        (output / "run.json").write_text(json.dumps(run), encoding="utf-8")
        (output / "adapter" / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": training.PILOT_MODEL_ID, "revision": training.PILOT_MODEL_REVISION,
        }), encoding="utf-8")
        (output / "adapter" / "adapter_model.safetensors").write_bytes(b"fixture weights")
        (output / "adapter" / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (output / "preprocessing.jsonl").write_bytes(jsonl(receipts))
        (output / "steps.jsonl").write_bytes(jsonl(steps))
        (output / "consumption.jsonl").write_bytes(jsonl(row for step in steps for row in step["samples"]))
        training.write_artifact_manifest(output)
        self.assertEqual(training.verify_training_artifacts(self.bundle, output)["supervised_tokens"], 15)
        steps[0]["samples"].reverse()
        (output / "steps.jsonl").write_bytes(jsonl(steps))
        (output / "consumption.jsonl").write_bytes(jsonl(row for step in steps for row in step["samples"]))
        training.write_artifact_manifest(output)
        with self.assertRaisesRegex(ValueError, "第 1 步"):
            training.verify_training_artifacts(self.bundle, output)

    def test_single_update_gets_positive_learning_rate(self):
        self.assertEqual(sft_runner._scheduler_multiplier(0, schedule="cosine", steps=1, warmup=0), 1)
        self.assertEqual(sft_runner._scheduler_multiplier(1, schedule="cosine", steps=1, warmup=0), 0)

    def test_first_step_stop_prevents_second_optimizer_update(self):
        data = training.read_training_bundle(self.bundle)
        with patch.object(sft_runner, "_prompt_ids", return_value=[3, 4, 5]):
            prepared, _ = sft_runner._prepare_examples(data, TokenizerFixture())
        parameter = SimpleNamespace(requires_grad=True, device=SimpleNamespace(type="cuda"))
        model, torch = MagicMock(), Mock()
        model.parameters.side_effect = lambda: iter([parameter])
        model.return_value.loss.detach.return_value = 0.5
        torch.nn.utils.clip_grad_norm_.return_value = 0.25
        torch.optim.AdamW.return_value.param_groups = [{"lr": 0.0001}]
        tokenizer = SimpleNamespace(pad_token_id=0)
        with patch.object(sft_runner, "_batches", return_value=[({}, 6)]), patch("builtins.print"):
            result = sft_runner._optimize(torch, model, tokenizer, prepared, data["config"], self.root,
                                          stop_after_first_step=True)
        torch.optim.AdamW.return_value.step.assert_called_once()
        torch.cuda.synchronize.assert_called_once()
        self.assertEqual(result["optimizer_steps"], 1)
        steps = training.read_jsonl(self.root / "steps.jsonl")
        self.assertEqual([step["optimizer_step"] for step in steps], [1])
        self.assertEqual(training.read_jsonl(self.root / "consumption.jsonl"), steps[0]["samples"])

    def test_evaluation_isolated_from_training_group(self):
        data = training.read_training_bundle(self.bundle)
        sample = generate_demo()["eval"][0]
        sample["product_id"] = data["planned_inputs"][0]["product_id"]
        with self.assertRaisesRegex(ValueError, "重叠"):
            sft_runner.check_evaluation_isolation([sample], data)


if __name__ == "__main__":
    unittest.main()
