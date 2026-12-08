import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from thesis_system.contracts import digest
from thesis_system.deepseek_judge import DeepSeekAPIError
from thesis_system.evaluation import JUDGE_PROMPT_VERSION
from thesis_system.studies import deepseek_judge_e6 as replication
from thesis_system.studies import deepseek_judge_study as study
from thesis_system.tatqa import SCORER_VERSION


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def archive(directory, source="E1"):
    runtime, gold = directory / "runtime/eval.jsonl", directory / "private_oracle/numeric_gold.jsonl"
    runtime.parent.mkdir()
    gold.parent.mkdir()
    samples, labels, rules, hybrid = [], [], [], []
    for number in (1, 2, 3):
        sample = {"sample_id": f"s{number}", "product_id": f"c{number}", "split": "model_test",
                  "source": {"kind": "public", "dataset": "TAT-QA", "revision": "test"},
                  "task": "count", "question": f"Question {number}?",
                  "context": [{"evidence_id": f"e{number}", "text": "Document content."}]}
        samples.append(sample)
        binding = {"sample_id": sample["sample_id"], "input_hash": digest(sample)}
        labels.append({**binding, "value": "3", "answer_type": "count", "scale": ""})
        gate = number > 1
        response = "Final answer: 3" if number == 3 else "Final answer: 17"
        result = {"response": response, "provider_metrics": {"finish_reason": "stop"},
                  "verdict": {"status": "unresolved" if gate else "fail", "checks": {}}}
        rules.append({**binding, "status": "completed", "result": result})
        old = {**result, "verdict": {"status": "pass" if gate else "fail"}}
        if gate:
            old["judge_raw"] = "old judge"
        hybrid.append({**binding, "status": "completed", "result": old})
    for file, rows in [(runtime, samples), (gold, labels)]:
        file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = {"judge_prompt_version": JUDGE_PROMPT_VERSION, "judge_max_tokens": 512, "prediction_run_id": "source"}
    for name, rows in [("rules", rules), ("hybrid", hybrid)]:
        run_id = "source" if source == "E6" and name == "rules" else name
        write_json(directory / f"{name}-run.json",
                   {"run": {"dataset_id": "ds", "run_id": run_id, "config": config}, "items": rows})
    write_json(directory / "protocol.json", {
        "study": source, "dataset_id": "ds", "source_run_id": "source", "scorer_version": SCORER_VERSION,
        "sample_count": 3, "runtime_file_sha256": study.file_hash(runtime), "runtime_sha256": study.file_hash(runtime),
        "gold_file_sha256": study.file_hash(gold), "gold_sha256": study.file_hash(gold),
    })
    return gold


def fake_reply():
    return {"response": '{"accuracy":"fail","grounding":"pass","line":"L1","reason":"check"}',
            "finish_reason": "stop", "reported_model": "deepseek-test", "response_id": "test",
            "prompt_tokens": 25, "generation_tokens": 10, "latency_ms": 1}


class DeepSeekStudyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.source = Path(temp.name)
        self.output = self.source / "out"
        self.client = Mock()
        self.factory = Mock(return_value=self.client)

    def run_e1(self, phase):
        return study.run_study(self.source, self.output, "deepseek-test", phase=phase,
                               workers=1, make_client=self.factory)

    def test_transport_stop_resume_no_gold_until_complete_and_preserve_failures(self):
        gold = archive(self.source)
        saved = gold.read_bytes()
        gold.unlink()
        self.assertEqual(self.run_e1("prepare")["judge_required"], 2)
        self.client.generate_messages.side_effect = [fake_reply(), DeepSeekAPIError("private detail", status_code=503)]
        with self.assertRaises(DeepSeekAPIError):
            self.run_e1("judge")
        self.assertFalse((self.output / "summary.json").exists())
        attempt = next((self.output / "failed-attempts").glob("*.json")).read_text()
        self.assertIn("503", attempt)
        self.assertNotIn("private detail", attempt)
        with self.assertRaisesRegex(ValueError, "尚有未归档"):
            self.run_e1("score")
        self.client.generate_messages.side_effect = [{**fake_reply(), "response": "invalid json"}]
        self.run_e1("judge")
        self.assertEqual(self.client.generate_messages.call_count, 3)
        gold.write_bytes(saved)
        outcome = self.run_e1("score")
        self.assertEqual(outcome["previous_false_passes"], {"total": 1, "now": {"fail": 1}})
        self.assertEqual(outcome["metrics"]["deepseek"]["states"]["technical_error"], 1)
        self.assertEqual(outcome["cost"]["failed_api_attempts"], 1)
        self.assertEqual(outcome["cost"]["returned_judge_responses"], 2)
        self.run_e1("all")
        self.assertEqual(self.client.generate_messages.call_count, 3)
        messages = self.client.generate_messages.call_args_list[0].args[0]
        self.assertNotIn("old judge", str(messages))
        self.assertNotIn("numeric_status", str(messages))

    def test_checkpoint_tamper_and_different_protocol_rejected_before_reuse(self):
        archive(self.source)
        self.client.generate_messages.return_value = fake_reply()
        self.run_e1("judge")
        with self.assertRaisesRegex(ValueError, "不同协议"):
            study.run_study(self.source, self.output, "deepseek-other", phase="prepare")
        path = self.output / "checkpoints/s2.json"
        row = json.loads(path.read_bytes())
        row["observation"]["state"] = "pass"
        write_json(path, row)
        with self.assertRaisesRegex(ValueError, "散列"):
            self.run_e1("score")

    def test_replication_uses_original_e6_hybrid_verdict_without_difference_overlay(self):
        archive(self.source, "E6")
        self.client.generate_messages.return_value = fake_reply()
        summary = replication.run_study(self.source, self.source, self.output, "deepseek-test",
                                        make_client=self.factory)
        self.assertEqual(summary["source"], "E6")
        self.assertFalse(summary["monetary_overlay_applied"])
        self.assertEqual(summary["metrics"]["local"]["numeric_false_pass"], 1)
        self.assertEqual(summary["metrics"]["deepseek"]["numeric_false_fail"], 1)
        self.assertEqual(summary["cost"]["new_answer_calls"], 0)
