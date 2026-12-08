import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from thesis_system import deepseek_judge, execution
from thesis_system.deepseek_judge import DeepSeekAPIError, DeepSeekJudge
from thesis_system.experiments import compare_pairs
from thesis_system.store import Store, jsonl
from thesis_system.studies.import_deepseek_workbench import import_batch
from thesis_system.worker import run_worker


def sample(number):
    return {
        "sample_id": f"q{number}", "product_id": f"p{number}", "split": "transfer",
        "source": {"kind": "public", "dataset": "TAT-QA", "revision": "test"}, "task": "count",
        "question": "How many?", "context": [{"evidence_id": f"e{number}", "text": "There are two."}],
    }


class RemoteJudgeTests(unittest.TestCase):
    def test_actual_e7_archive_is_reconstructed_offline_and_verified_on_reimport(self):
        if not Path(".thesis/deepseek-judge-e6/summary.json").is_file():
            self.skipTest("E7 research archive unavailable")
        with tempfile.TemporaryDirectory() as temp, patch.object(deepseek_judge, "DeepSeekJudge",
                                                               side_effect=AssertionError("network judge requested")):
            receipt = import_batch("e6", Path(temp))
            store = Store(Path(temp) / "e6")
            pair = compare_pairs(store, receipt["local_judge_run_id"], receipt["run_id"])
            cost = pair["metrics"]["candidate_cost"]
            self.assertEqual(pair["alignment"]["paired_samples"], 40)
            self.assertEqual((cost["new_judge_calls"], cost["judge_outputs_reused"]), (0, 40))
            self.assertEqual(receipt, import_batch("e6", Path(temp)))
            with self.assertRaises(ValueError):
                store.resume_run(receipt["run_id"])

    def test_transport_sends_only_fixed_request_and_retains_provider_metadata(self):
        payload = {
            "model": "deepseek-test", "id": "completion-1",
            "choices": [{"message": {"content": "fixture"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 19, "completion_tokens": 5, "prompt_cache_hit_tokens": 2},
        }
        response = io.BytesIO(json.dumps(payload).encode())
        response.headers = {"x-request-id": "req-1"}
        with patch.dict(os.environ, DEEPSEEK_API_KEY="unit-test-only"), patch.object(deepseek_judge, "build_opener") as opener:
            opener.return_value.open.return_value = response
            judge = DeepSeekJudge("deepseek-test")
            messages = [{"role": "user", "content": "fixture input"}]
            result = judge.generate_messages(messages, max_tokens=512)
            req = opener.return_value.open.call_args.args[0]
            self.assertEqual(req.full_url, deepseek_judge.ENDPOINT)
            self.assertEqual(json.loads(req.data), {"model": "deepseek-test", "messages": messages, "max_tokens": 512,
                                                   "temperature": 0, "thinking": {"type": "disabled"}, "stream": False})
            self.assertEqual(result["request_id"], "req-1")
            self.assertEqual(result["response_id"], "completion-1")
            self.assertEqual(result["usage"], payload["usage"])
            self.assertIsNone(opener.call_args.args[0].redirect_request(None))
            opener.return_value.open.side_effect = HTTPError(req.full_url, 402, "billing", {}, io.BytesIO(b"sensitive"))
            with self.assertRaises(DeepSeekAPIError) as caught:
                judge.generate_messages(messages, max_tokens=512)
            self.assertEqual(caught.exception.status_code, 402)
            self.assertNotIn("sensitive", str(caught.exception))

    def test_remote_replay_skips_local_model_reuses_answers_and_separates_technical_failures(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp))
            records = [sample(i) for i in range(3)]
            dataset = store.register_bytes(jsonl(records), "eval_input")
            config = {"provider": "mlx-smoke", "split": "transfer", "judge_mode": "rules"}
            with patch.object(execution, "_versions", return_value={}):
                local = store.create_run(dataset["dataset_id"], config)
            self.assertNotIn("judge_backend", local["config"])
            self.assertEqual(store.claim_run()["run_id"], local["run_id"])
            for i, row in enumerate(records):
                answer = f"2 [e{i}]" if i < 2 else "2 [absent]"
                store.start_item(local["run_id"], row["sample_id"])
                store.save_prediction(local["run_id"], row["sample_id"], {"response": answer, "finish_reason": "stop"})
                store.finish_item(local["run_id"], row["sample_id"], result={"response": answer, "verdict": {"status": "unresolved"}})
            store.finish_run(local["run_id"])
            with patch.object(execution, "_provider", side_effect=AssertionError("unexpected local generation")), patch.object(
                execution, "_versions", side_effect=AssertionError("unexpected MLX dependency lookup")
            ), patch.object(deepseek_judge, "DeepSeekJudge") as client:
                remote = store.create_replay(local["run_id"], "hybrid", judge_backend="deepseek")
                self.assertIsNone(store.claim_run())
                self.assertNotEqual(local["config"]["implementation_hash"], remote["config"]["implementation_hash"])
                self.assertEqual(remote["config"]["judge_model"], deepseek_judge.DEFAULT_MODEL)
                verdict = json.dumps({"accuracy": "pass", "grounding": "pass", "line": "L1", "reason": "Two."})
                client.return_value.generate_messages.side_effect = [
                    {"response": verdict, "finish_reason": "stop", "response_id": "a"},
                    {"response": "invalid", "finish_reason": "stop", "response_id": "b"},
                    {"response": verdict, "finish_reason": "stop", "response_id": "c"},
                ]
                self.assertEqual(run_worker(store)[0]["status"], "failed")
                items = store.list_items(remote["run_id"])
                self.assertEqual(items[0]["result"]["verdict"]["status"], "pass")
                self.assertEqual(items[1]["status"], "failed")
                self.assertEqual(items[1]["result"]["judge_metrics"]["response_id"], "b")
                self.assertEqual(items[2]["result"]["verdict"]["status"], "fail")
                self.assertNotIn("judge_raw", items[2]["result"])
                store.resume_run(remote["run_id"])
                self.assertEqual(run_worker(store)[0]["status"], "completed")
                self.assertEqual(client.return_value.generate_messages.call_count, 3)
                self.assertEqual(store.list_items(remote["run_id"])[1]["attempts"], 2)
                self.assertEqual(store.create_replay(local["run_id"], "hybrid", judge_backend="deepseek")["run_id"], remote["run_id"])
