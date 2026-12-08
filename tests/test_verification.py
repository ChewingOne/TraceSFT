import json
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from thesis_system.execution import summarize
from thesis_system.experiments import compare_pairs
from thesis_system.store import Store, jsonl
from thesis_system.verification import create_verification, eligible_verification_source, process_verification


def _sample(i):
    return {
        "sample_id": f"sample-{i}", "product_id": f"product-{i}", "split": "transfer",
        "source": {"kind": "public", "dataset": "TAT-QA", "revision": "test"}, "task": "grounded_numeric",
        "question": "What was the change in revenue from 2018 to 2019?",
        "context": [{"evidence_id": f"table-{i}", "text": "Table (TSV)\n(in millions)\t2019\t2018\nRevenue\t22\t20\n"}],
    }


def _claim(store, run_id):
    # Simulate the dispatcher claiming this specific job so backend tests do not depend on queue ordering.
    with closing(store._connect()) as db, db:
        claimed = db.execute("UPDATE runs SET status = 'running' WHERE run_id = ? AND status = 'queued'", (run_id,))
        assert claimed.rowcount == 1


def _run_without_provider(store, run_id):
    with patch("thesis_system.execution._provider", side_effect=AssertionError("model provider called")), patch(
        "thesis_system.execution._versions", side_effect=AssertionError("MLX runtime checked")
    ):
        create = store.get_run(run_id)
        assert create["status"] == "queued"
        _claim(store, run_id)
        process_verification(store, run_id)
        return store.finish_run(run_id)


class ArchivedVerificationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = Store(Path(temporary.name) / "state")
        self.samples = [_sample(i) for i in range(3)]

    def _hybrid(self, mode="hybrid", *, root=None):
        dataset = self.store.register_bytes(jsonl(self.samples), "eval_input")
        with patch("thesis_system.execution._versions", return_value={}):
            if root is not None:
                return self.store.create_replay(root, mode)["run_id"]
            return self.store.create_run(dataset["dataset_id"], {
                "provider": "mlx-smoke", "split": "transfer", "judge_mode": mode,
            })["run_id"]

    def _finish_item(self, run, i, *, answer=None, state="pass", error=None, raw="judge text", replay=False):
        sample = self.samples[i]
        sample_id = sample["sample_id"]
        self.store.start_item(run, sample_id)
        result = None
        if answer is not None:
            response = f"Final answer: {answer}\nEvidence: [table-{i}]"
            metrics = {"generation_tokens": 8, "finish_reason": "stop"}
            if not replay:
                self.store.save_prediction(run, sample_id, {"response": response, **metrics})
            result = {
                "response": response, "provider_metrics": metrics, "judge_raw": raw,
                "judge_metrics": {"generation_tokens": 12},
                "verdict": {"status": state, "reason": "Archived decision", "evidence_ids": [f"table-{i}"],
                            "method": "hybrid_model_judge", "dimensions": {"accuracy": {"status": state}}},
            }
        self.store.finish_item(run, sample_id, result=result, error=error)

    def test_frozen_source_survives_retry_and_technical_errors_are_preserved(self):
        source = self._hybrid()
        _claim(self.store, source)
        self._finish_item(source, 0, answer="22 million")
        self._finish_item(source, 1, answer="2 million", state="unresolved", error="invalid judge JSON", raw="invalid JSON")
        self._finish_item(source, 2, error="generation failed")
        self.assertEqual(self.store.finish_run(source)["status"], "failed")

        with patch("thesis_system.execution._versions", side_effect=AssertionError("MLX runtime checked")):
            run = create_verification(self.store, source)
            self.assertEqual(create_verification(self.store, source)["run_id"], run["run_id"])
        run_id = run["run_id"]
        self.assertEqual(run["config"]["evaluation_source_run_id"], source)
        self.assertEqual(run["config"]["prediction_run_id"], source)
        self.assertTrue(eligible_verification_source(self.store.get_run(source)))
        self.store.resume_run(source)
        _claim(self.store, source)
        self._finish_item(source, 1, answer="2 million", replay=True)
        self._finish_item(source, 2, answer="2 million")
        self.store.finish_run(source)
        new_run = create_verification(self.store, source)
        self.assertNotEqual(new_run["run_id"], run_id)
        self.assertNotEqual(new_run["config"]["evaluation_source_sha256"], run["config"]["evaluation_source_sha256"])

        self.assertEqual(_run_without_provider(self.store, run_id)["status"], "failed")
        report = summarize(self.store, run_id)
        self.assertEqual(report["metrics"]["archived_responses"], 2)
        self.assertEqual(report["metrics"]["technical_errors"], 2)
        wrong, malformed, missing = report["items"]
        self.assertEqual(wrong["result"]["verdict"]["status"], "fail")
        self.assertEqual(wrong["result"]["base_verdict"]["status"], "pass")
        self.assertEqual(wrong["result"]["verification"]["trace"]["difference"], "2")
        self.assertEqual(wrong["result"]["verification"]["input_hash"], wrong["input_hash"])
        self.assertEqual(wrong["result"]["verification"]["response_hash"],
                         sha256(wrong["result"]["response"].encode()).hexdigest())
        self.assertEqual(malformed["error"], "invalid judge JSON")
        self.assertEqual(malformed["result"]["judge_raw"], "invalid JSON")
        self.assertEqual(malformed["result"]["verification"]["state"], "technical_error")
        self.assertFalse(malformed["result"]["verification"]["triggered"])
        self.assertEqual(missing["error"], "generation failed")
        self.assertIsNone(missing["result"])
        with self.assertRaisesRegex(ValueError, "来源裁判结果.*发生了变化"):
            compare_pairs(self.store, source, run_id)

        self.store.resume_run(run_id)
        _run_without_provider(self.store, run_id)
        self.assertEqual([item["attempts"] for item in self.store.list_items(run_id)], [1, 2, 2])
        self.assertEqual(_run_without_provider(self.store, new_run["run_id"])["status"], "completed")

    def test_rejects_unfinished_rules_and_unregistered_stage(self):
        source = self._hybrid()
        self.assertFalse(eligible_verification_source(self.store.get_run(source)))
        with self.assertRaisesRegex(ValueError, "所有样本"):
            create_verification(self.store, source)
        with self.assertRaisesRegex(ValueError, "未知复核阶段"):
            create_verification(self.store, source, "monetary-difference/17")
        _claim(self.store, source)
        self._finish_item(source, 0, answer="2 million")
        self.store.finish_run(source, error="interrupted")
        with self.assertRaisesRegex(ValueError, "所有样本"):
            create_verification(self.store, source)

        rules = self._hybrid("rules")
        _claim(self.store, rules)
        for i in range(3):
            self._finish_item(rules, i, answer="2 million", state="unresolved")
        self.store.finish_run(rules)
        with self.assertRaisesRegex(ValueError, "混合评测"):
            create_verification(self.store, rules)

    def test_concurrent_enqueue_copies_one_snapshot_bound_to_prediction_origin(self):
        original = self._hybrid("rules")
        _claim(self.store, original)
        for i in range(3):
            self._finish_item(original, i, answer="2 million", state="unresolved")
        self.store.finish_run(original)
        source = self._hybrid(root=original)
        _claim(self.store, source)
        for i in range(3):
            self._finish_item(source, i, answer="2 million", replay=True)
        self.store.finish_run(source)
        with ThreadPoolExecutor(3) as workers:
            runs = list(workers.map(lambda _: create_verification(self.store, source), range(3)))
        self.assertEqual(len({run["run_id"] for run in runs}), 1)
        self.assertEqual(runs[0]["config"]["prediction_run_id"], original)
        with closing(self.store._connect()) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM verification_sources").fetchone()[0], 1)
            self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())

    def test_changed_snapshot_is_rejected_before_processing(self):
        source = self._hybrid()
        _claim(self.store, source)
        for i in range(3):
            self._finish_item(source, i, answer="2 million")
        self.store.finish_run(source)
        run_id = create_verification(self.store, source)["run_id"]
        with closing(self.store._connect()) as db, db:
            db.execute("UPDATE verification_sources SET payload = json_set(payload, '$.items[0].result.judge_raw', 'edited')")
        _claim(self.store, run_id)
        with self.assertRaisesRegex(ValueError, "快照指纹不符"):
            process_verification(self.store, run_id)
        self.assertEqual([item["attempts"] for item in self.store.list_items(run_id)], [0, 0, 0])

    def test_e6_archive_matches_original_overlay_and_has_zero_model_calls(self):
        archive = Path(__file__).resolve().parents[1] / ".thesis" / "holdout-40-run"
        if not (archive / "overlay-verdicts.json").is_file() or not (archive / "state" / "state.sqlite3").is_file():
            self.skipTest("E6 research archive unavailable")
        expected = json.loads((archive / "overlay-verdicts.json").read_bytes())
        shutil.copytree(archive / "state", self.store.root, dirs_exist_ok=True)
        store = Store(self.store.root)
        source = expected["hybrid_run_id"]
        with patch("thesis_system.execution._provider", side_effect=AssertionError("model provider called")), patch(
            "thesis_system.execution._versions", side_effect=AssertionError("MLX runtime checked")
        ):
            derived = create_verification(store, source)
            _run_without_provider(store, derived["run_id"])
        rows = store.list_items(derived["run_id"])
        base = store.list_items(source)
        self.assertEqual(len(rows), 40)
        for old, original, new in zip(expected["items"], base, rows, strict=True):
            with self.subTest(sample=old["sample_id"]):
                self.assertEqual(new["sample_id"], old["sample_id"])
                self.assertEqual(new["input_hash"], old["input_hash"])
                self.assertEqual(new["result"]["response"], original["result"]["response"])
                self.assertEqual(new["result"]["judge_raw"], original["result"]["judge_raw"])
                self.assertEqual(new["result"]["base_verdict"], original["result"]["verdict"])
                self.assertEqual(new["result"]["verdict"]["status"], old["hybrid_difference"])
                audit = new["result"]["verification"]
                self.assertEqual({key: audit[key] for key in old["verification"]}, old["verification"])
                self.assertEqual(audit["response_hash"], old["response_hash"])
                self.assertEqual((audit["new_generation_calls"], audit["new_judge_calls"]), (0, 0))
