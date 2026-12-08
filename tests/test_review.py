import tempfile
import unittest
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from thesis_system.finance import generate_demo
from thesis_system.review import ReviewService
from thesis_system.store import Store, jsonl


class ManualReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = Store(self.root)
        records = [row for row in generate_demo()["eval"] if row["split"] == "tune"][:6]
        dataset_id = self.store.register_bytes(jsonl(records), "eval_input")["dataset_id"]
        self.run_id = self.store.create_run(dataset_id, {"provider": "rules", "split": "tune"})["run_id"]
        self.assertEqual(self.store.claim_run()["run_id"], self.run_id)
        self.sample_ids = [row["sample_id"] for row in self.store.list_items(self.run_id)]
        self.reviews = ReviewService(self.store)

    def _finish(self, index, status, response="Archived answer"):
        sample_id = self.sample_ids[index]
        self.store.start_item(self.run_id, sample_id)
        verdict = "unresolved" if status == "technical_error" else status
        self.store.finish_item(
            self.run_id, sample_id,
            result={"response": response, "verdict": {"status": verdict}, "provider_metrics": {}},
            error="Judge error" if status == "technical_error" else None,
        )
        return sample_id

    def test_latest_review_and_history_stay_bound_to_input_and_response(self):
        sample_id = self._finish(0, "pass", "归档回答\n")
        first = self.reviews.save_review(self.run_id, sample_id, "unresolved", "待核验", "A")
        self.assertEqual(first["response_hash"], sha256("归档回答\n".encode()).hexdigest())
        self.assertEqual(first["input_hash"], self.store.list_items(self.run_id)[0]["input_hash"])
        second = self.reviews.save_review(
            self.run_id, sample_id, "fail", "资料给出了不同数值", "B", expected_response_hash=first["response_hash"],
        )
        reopened = ReviewService(Store(self.root))
        self.assertEqual(reopened.list_reviews(self.run_id), [second])
        self.assertEqual(reopened.history(self.run_id, sample_id), [first, second])

        with closing(self.store._connect()) as db, db:
            db.execute(
                "UPDATE run_items SET input_hash = 'incorrect' WHERE run_id = ? AND sample_id = ?",
                (self.run_id, sample_id),
            )
        self.assertEqual(reopened.list_reviews(self.run_id), [])
        self.assertEqual(reopened.history(self.run_id, sample_id), [first, second])
        with self.assertRaisesRegex(ValueError, "指纹"):
            reopened.save_review(self.run_id, sample_id, "fail", "保留早前复核")

    def test_review_validates_status_fields_and_stale_response(self):
        sample_id = self._finish(0, "pass")
        for status, reason, reviewer in (("ok", "reason", "A"), ("pass", " ", "A"), ("pass", "reason", " ")):
            with self.subTest(status=status, reason=reason, reviewer=reviewer), self.assertRaises(ValueError):
                self.reviews.save_review(self.run_id, sample_id, status, reason, reviewer)
        with self.assertRaisesRegex(ValueError, "更新"):
            self.reviews.save_review(self.run_id, sample_id, "pass", "reason", expected_response_hash="old")
        with self.assertRaisesRegex(ValueError, "归档回答"):
            self.reviews.save_review(self.run_id, self.sample_ids[1], "pass", "reason")
        self.assertEqual(self.reviews.list_reviews(self.run_id), [])

    def test_rates_exclude_pending_unresolved_and_technical_cases_from_agreement(self):
        status_pairs = [("pass", "pass"), ("fail", "pass"), ("pass", "fail"),
                        ("unresolved", "fail"), ("technical_error", "unresolved")]
        for index, (machine, human) in enumerate(status_pairs):
            sample_id = self._finish(index, machine)
            self.reviews.save_review(self.run_id, sample_id, human, "Human review")

        report = self.reviews.compare(self.run_id)
        metrics = report["metrics"]
        self.assertEqual(metrics["total_samples"], 6)
        self.assertEqual(metrics["eligible_responses"], 5)
        self.assertEqual(metrics["reviewed_samples"], 5)
        self.assertEqual(metrics["review_coverage"], 1)
        self.assertEqual(metrics["review_coverage_total"], 5 / 6)
        self.assertEqual(metrics["joint_decided"], 3)
        self.assertEqual(metrics["agreement_rate"], 1 / 3)
        self.assertEqual((metrics["false_pass"], metrics["false_pass_denominator"], metrics["false_pass_rate"]), (1, 1, 1))
        self.assertEqual((metrics["false_fail"], metrics["false_fail_denominator"], metrics["false_fail_rate"]), (1, 2, 0.5))
        self.assertEqual(report["items"][4]["machine_status"], "technical_error")
        self.assertEqual(report["items"][5]["outcome"], "ineligible")


if __name__ == "__main__":
    unittest.main()
