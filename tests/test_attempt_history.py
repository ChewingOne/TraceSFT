import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from thesis_system import execution
from thesis_system.contracts import canonical_json
from thesis_system.store import Store, jsonl
from thesis_system.studies import recovery_study as recovery


class AttemptHistoryTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = Store(self.root)

    def _run(self):
        sample = {
            "sample_id": "s1", "product_id": "p1", "split": "transfer", "question": "How many?",
            "context": [{"evidence_id": "e1", "text": "Count: 2"}], "task": "grounded_numeric",
            "source": {"kind": "public", "dataset": "TAT-QA", "revision": "test"},
        }
        dataset = self.store.register_bytes(jsonl([sample]), "eval_input")
        with patch.object(execution, "_versions", return_value={}):
            run = self.store.create_run(dataset["dataset_id"], {
                "provider": "mlx-smoke", "judge_mode": "hybrid", "split": "transfer",
            })
        return run["run_id"]

    def test_invalid_judge_retry_keeps_both_attempts_and_exact_recorded_calls(self):
        run_id = self._run()
        model = CountingModel()
        with patch.object(execution, "_provider", return_value=model):
            execution.run_worker(self.store)
            self.store.resume_run(run_id)
            execution.run_worker(self.store)

        info = Store(self.root).list_attempts(run_id, "s1")
        failed, completed = info["attempts"]
        self.assertEqual((info["recorded_attempts"], info["legacy_attempts"]), (2, 0))
        self.assertEqual((failed["status"], completed["status"]), ("failed", "completed"))
        self.assertEqual([event["kind"] for event in failed["events"]], ["started", "answer_saved", "failed"])
        self.assertEqual([event["kind"] for event in completed["events"]], ["started", "answer_available", "completed"])
        self.assertIn("JSON", failed["error"])
        self.assertEqual(failed["generation"]["metrics"]["generation_tokens"], 5)
        self.assertEqual(completed["generation"]["status"], "reused")
        self.assertEqual([row["judge"]["metrics"]["generation_tokens"] for row in info["attempts"]], [2, 3])
        self.assertEqual(failed["judge"]["raw"], "malformed JSON")
        self.assertEqual(failed["events"][-1]["details"]["judge"]["raw"], "malformed JSON")
        self.assertEqual(completed["verdict"], {"status": "pass", "method": "hybrid_model_judge"})
        self.assertEqual(model.counts, {stage: sum(row[stage]["known_calls"] for row in info["attempts"])
                                        for stage in ("generation", "judge")})
        self.assertIsNone(self.store.list_items(run_id)[0]["error"])

    def test_hard_exit_is_marked_on_recovery_and_unknown_calls_stay_unknown(self):
        for fault, generation_state in (
            ("before_prediction_commit", "unknown"), ("before_verdict_commit", "recorded"),
        ):
            with self.subTest(fault=fault):
                folder = self.root / fault
                store = Store(folder)
                _, run = recovery._prepare(store, recovery._samples(4))
                run_id = run["run_id"]
                trace = folder / "trace.jsonl"
                child = subprocess.run(
                    [sys.executable, "-B", "-m", "thesis_system.studies.recovery_study", "--child",
                     str(folder), str(trace), fault],
                    timeout=20, check=False, capture_output=True,
                )
                self.assertEqual(child.returncode, recovery.ABRUPT_EXIT, child.stderr.decode())
                self.assertEqual(store.list_attempts(run_id, recovery.TARGET)["attempts"][0]["status"], "running")
                store.resume_run(run_id)
                store.resume_run(run_id)
                recovery._execute(store, recovery._Journal(trace), "resume")

                first, second = store.list_attempts(run_id, recovery.TARGET)["attempts"]
                self.assertEqual((first["status"], second["status"]), ("interrupted", "completed"))
                self.assertEqual(first["events"][-1]["details"]["reason"], "resume")
                self.assertIsNotNone(first["ended_at"])
                self.assertEqual(first["generation"]["status"], generation_state)
                self.assertEqual(first["judge"], {"status": "unknown", "known_calls": None, "metrics": {}})
                self.assertEqual(first["generation"]["known_calls"], None if generation_state == "unknown" else 1)
                self.assertEqual(second["generation"]["status"], "recorded" if generation_state == "unknown" else "reused")
                self.assertEqual(second["judge"]["known_calls"], 1)
                self.assertEqual(store.list_attempts(run_id)["recorded_attempts"], 5)

    def test_legacy_migration_keeps_existing_reports_and_does_not_guess_history(self):
        run_id = self._run()
        model = CountingModel()
        with patch.object(execution, "_provider", return_value=model):
            execution.run_worker(self.store)
        before = canonical_json(execution.summarize(self.store, run_id))
        with closing(self.store._connect()) as db, db:
            db.execute("DROP TABLE run_attempt_events")
            db.execute("PRAGMA user_version = 0")

        migrated = Store(self.root)
        self.assertEqual(before, canonical_json(execution.summarize(migrated, run_id)))
        self.assertEqual(migrated.list_attempts(run_id)["legacy_attempts"], 1)
        self.assertEqual(migrated.list_attempts(run_id)["attempts"], [])
        migrated.resume_run(run_id)
        with patch.object(execution, "_provider", return_value=model):
            execution.run_worker(migrated)
        history = Store(self.root).list_attempts(run_id, "s1")
        self.assertEqual(history["legacy_attempts"], 1)
        self.assertEqual(history["attempts"][0]["attempt"], 2)
        self.assertEqual(history["attempts"][0]["generation"]["status"], "reused")
        with closing(migrated._connect()) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 1)
            self.assertIsNone(db.execute("PRAGMA foreign_key_check").fetchone())

    def test_event_failure_rolls_back_its_execution_checkpoint(self):
        run_id = self._run()
        self.store.claim_run()
        self.store.start_item(run_id, "s1")
        with closing(self.store._connect()) as db, db:
            db.execute(
                "CREATE TRIGGER block_answer AFTER INSERT ON run_attempt_events WHEN NEW.kind = 'answer_saved' "
                "BEGIN SELECT RAISE(ABORT, 'injected event failure'); END"
            )
        prediction = {"response": "Final answer: 2"}
        with self.assertRaisesRegex(sqlite3.IntegrityError, "injected event failure"):
            self.store.save_prediction(run_id, "s1", prediction)
        self.assertIsNone(self.store.read_prediction(run_id, "s1"))
        with closing(self.store._connect()) as db, db:
            db.execute("DROP TRIGGER block_answer")
        self.store.save_prediction(run_id, "s1", prediction)
        attempt, = self.store.list_attempts(run_id, "s1")["attempts"]
        self.assertEqual(attempt["answer"]["status"], "saved")

    def test_ordinary_worker_leaves_verification_for_the_dispatcher(self):
        run_id = self._run()
        with closing(self.store._connect()) as db, db:
            db.execute("UPDATE runs SET config = json_set(config, '$.verification', json('{}')) WHERE run_id = ?", (run_id,))
        self.assertIsNone(self.store.claim_run())
        self.assertEqual(self.store.claim_run(include_verification=True)["run_id"], run_id)


class CountingModel:
    def __init__(self):
        self.counts = {"generation": 0, "judge": 0}

    def __call__(self, sample):
        self.counts["generation"] += 1
        return {"response": "Final answer: 2", "finish_reason": "stop", "generation_tokens": 5}

    def generate_messages(self, messages, *, max_tokens):
        self.counts["judge"] += 1
        reply = canonical_json({"accuracy": "pass", "grounding": "pass", "line": "L1", "reason": "count matches"})
        if self.counts["judge"] == 1:
            reply = "malformed JSON"
        return {"response": reply, "finish_reason": "stop", "generation_tokens": self.counts["judge"] + 1}
