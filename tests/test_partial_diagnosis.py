import tempfile
import unittest
from contextlib import closing
from hashlib import sha256
from unittest.mock import patch

from thesis_system.contracts import canonical_json, digest
from thesis_system.diagnosis import fixture_defect_response, make_reference_fixture
from thesis_system.evaluation import FINANCE, rule_verdict
from thesis_system.execution import run_worker
from thesis_system.finance import expected_answer, generate_demo
from thesis_system.store import Store, jsonl
from thesis_system.workflow import Workflow


class PartialDiagnosisTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = Store(temporary.name)
        self.workflow = Workflow(self.store)
        self.samples = {record["sample_id"]: record for record in generate_demo()["eval"] if record["split"] == "tune"}
        self.reference_id = self.store.register_bytes(jsonl(make_reference_fixture()), "reference_qa")["dataset_id"]

    def _run(self, split="tune"):
        records = [{**sample, "split": split} for sample in reversed(self.samples.values())]
        dataset_id = self.store.register_bytes(jsonl(records), "eval_input")["dataset_id"]
        run = self.store.create_run(dataset_id, {"provider": "fixture-defect", "split": split})
        return run, [item["sample_id"] for item in self.store.list_items(run["run_id"])]

    def _finish(self, run_id, sample_id, *, valid_answer=False, error=None):
        sample = self.samples[sample_id]
        response = expected_answer(sample) if valid_answer else fixture_defect_response(sample)
        self.store.start_item(run_id, sample_id)
        self.store.save_prediction(run_id, sample_id, {"response": response})
        verdict = rule_verdict(FINANCE, sample, response)
        self.store.finish_item(run_id, sample_id, result={"response": response, "verdict": verdict}, error=error)
        return response, verdict

    def test_diagnoses_nine_completed_items_and_versions_report_after_retry(self):
        run, ids = self._run()
        run_id = run["run_id"]
        self.assertFalse(self.workflow.can_diagnose(run))
        self.store.claim_run()
        response, verdict = self._finish(run_id, ids[0], valid_answer=True)
        for sample_id in ids[1:9]:
            self._finish(run_id, sample_id)
        self._finish(run_id, ids[-1], error="Judge output was invalid")
        self.assertTrue(self.workflow.can_diagnose(self.store.finish_run(run_id)))
        self.assertIsNotNone(self.store.read_prediction(run_id, ids[-1]))

        report = self.workflow.create_diagnosis(run_id, self.reference_id, top_k=5)
        self.assertEqual(self.workflow.create_diagnosis(run_id, self.reference_id, top_k=5), report)
        metrics = report["metrics"]
        self.assertEqual((metrics["total_items"], metrics["completed_items"], metrics["passed_items"]), (10, 9, 1))
        self.assertEqual((metrics["excluded_technical_errors"], metrics["excluded_unfinished_items"]), (1, 0))
        self.assertEqual([finding["evaluated_sample_id"] for finding in report["findings"]], ids[1:9])
        snapshot = report["input_snapshot"]
        self.assertEqual(snapshot["run_status"], "failed")
        self.assertEqual([item["sample_id"] for item in snapshot["completed_items"]], ids[:9])
        self.assertEqual(snapshot["excluded_items"], [
            {"sample_id": ids[-1], "input_hash": digest(self.samples[ids[-1]]), "status": "failed"},
        ])
        self.assertEqual(snapshot["completed_items"][0], {
            "sample_id": ids[0], "input_hash": digest(self.samples[ids[0]]),
            "response_sha256": sha256(response.encode()).hexdigest(), "verdict_sha256": digest(verdict),
        })
        self.assertEqual(snapshot["sha256"], digest({key: value for key, value in snapshot.items() if key != "sha256"}))

        self.assertEqual(self.store.resume_run(run_id)["status"], "queued")
        self.assertEqual(run_worker(self.store)[0]["status"], "completed")
        updated = self.workflow.create_diagnosis(run_id, self.reference_id, top_k=5)
        self.assertNotEqual(updated["diagnosis_id"], report["diagnosis_id"])
        self.assertEqual(updated["input_snapshot"]["completed_items"][:9], snapshot["completed_items"])
        self.assertEqual(updated["input_snapshot"]["excluded_items"], [])
        self.assertEqual(updated["metrics"]["completed_items"], 10)
        self.assertEqual(self.workflow.get_diagnosis(report["diagnosis_id"]), report)

    def test_interrupted_failed_run_reports_unfinished_and_active_run_is_rejected(self):
        run, ids = self._run()
        run_id = run["run_id"]
        self.store.claim_run()
        self._finish(run_id, ids[0])
        self.store.start_item(run_id, ids[1])
        with self.assertRaisesRegex(ValueError, "已结束"):
            self.workflow.create_diagnosis(run_id, self.reference_id)

        self.store.finish_run(run_id, error="interrupted")
        report = self.workflow.create_diagnosis(run_id, self.reference_id)
        self.assertEqual(report["metrics"]["excluded_unfinished_items"], 9)
        self.assertEqual(report["metrics"]["excluded_technical_errors"], 0)
        self.assertEqual([item["status"] for item in report["input_snapshot"]["excluded_items"]],
                         ["running"] + ["pending"] * 8)

    def test_no_completed_or_final_test_is_rejected(self):
        run, ids = self._run()
        run_id = run["run_id"]
        with self.assertRaisesRegex(ValueError, "已结束"):
            self.workflow.create_diagnosis(run_id, self.reference_id)
        self.store.claim_run()
        for sample_id in ids:
            self._finish(run_id, sample_id, error="technical failure")
        self.assertFalse(self.workflow.can_diagnose(self.store.finish_run(run_id)))
        with self.assertRaisesRegex(ValueError, "至少有一条样本完成"):
            self.workflow.create_diagnosis(run_id, self.reference_id)

        final, _ = self._run("model_test")
        finished = run_worker(self.store)[0]
        self.assertEqual(finished["status"], "completed")
        self.assertFalse(self.workflow.can_diagnose(finished))
        with self.assertRaisesRegex(ValueError, "最终测试切分"):
            self.workflow.create_diagnosis(final["run_id"], self.reference_id)

    def test_old_diagnosis_and_repair_remain_usable(self):
        run, _ = self._run()
        run_worker(self.store)
        report = self.workflow.create_diagnosis(run["run_id"], self.reference_id, top_k=5)
        old_hash = "8538c7f9eb8d8913befd7bc700f57758bbbde73e776f211969e6c0e3c0de4de6"
        old_id = "diag_" + digest([run["fingerprint"], self.reference_id, 5, old_hash])
        old_report = {key: report[key] for key in ("run_id", "reference_id", "reference_kind", "profile", "top_k", "findings")}
        old_metrics = ("diagnosed_items", "supported", "insufficient_evidence", "candidate_statuses")
        old_report.update(diagnosis_id=old_id, engine_hash=old_hash,
                          metrics={key: report["metrics"][key] for key in old_metrics})
        with closing(self.store._connect()) as db, db:
            db.execute("INSERT INTO diagnoses (diagnosis_id, run_id, reference_id, payload) VALUES (?, ?, ?, ?)",
                       (old_id, run["run_id"], self.reference_id, canonical_json(old_report)))
        self.assertEqual(self.workflow.get_diagnosis(old_id), old_report)
        repair = self.workflow.create_repair(old_id, "diagnosis", budget=5)
        self.assertEqual(repair["engine_hash"], old_hash)
        published = self.workflow.commit_repair(repair["repair_id"])
        self.assertEqual(published["status"], "committed")
        self.assertEqual(self.store.get_dataset(published["child_dataset_id"])["parents"], [self.reference_id])

    def test_public_report_explains_why_retrieval_cannot_confirm_a_defect(self):
        sample = {
            "sample_id": "public-test", "product_id": "public-table", "split": "transfer", "question": "How many?",
            "context": [{"evidence_id": "public-line", "text": "Count: 2"}],
            "source": {"kind": "public", "dataset": "TAT-QA", "revision": "test"}, "task": "grounded_numeric",
        }
        reference = {**sample, "sample_id": "reference-test", "product_id": "reference-table", "split": "reference",
                     "context": [{"evidence_id": "reference-line", "text": "Count: 4"}], "answer": "Final answer: 4"}
        dataset_id = self.store.register_bytes(jsonl([sample]), "eval_input")["dataset_id"]
        reference_id = self.store.register_bytes(jsonl([reference]), "reference_qa")["dataset_id"]
        with patch("thesis_system.execution._versions", return_value={}), patch(
            "thesis_system.execution._provider", return_value=lambda _: {"response": "Final answer: 7"},
        ):
            run = self.store.create_run(dataset_id, {"provider": "mlx-smoke", "split": "transfer"})
            run_worker(self.store)
        report = self.workflow.create_diagnosis(run["run_id"], reference_id)
        self.assertIn("缺少独立核验数值缺陷", report["scope_note"])
        self.assertEqual(report["metrics"]["supported"], 0)
        findings = report["findings"]
        self.assertEqual(findings[0]["candidates"][0]["status"], "unsupported")
        repair = self.workflow.create_repair(report["diagnosis_id"], "diagnosis", budget=5)
        self.assertEqual(repair["metrics"]["effective_budget"], 0)
