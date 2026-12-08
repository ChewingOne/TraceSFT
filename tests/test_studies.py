import unittest
from unittest.mock import patch

from thesis_system.contracts import digest
from thesis_system.studies.evaluation_study import _metrics
from thesis_system.tatqa import build_held_out_fixture


def _candidate(context_id, question_id, answer_type="count"):
    question = {"uid": question_id, "question": "How many?", "answer": 3, "scale": "", "answer_type": answer_type}
    evidence = [{"evidence_id": f"{context_id}-table", "text": "Recorded count: 3"}]
    return context_id, question, evidence


class FrozenStudyTests(unittest.TestCase):
    def test_selection_excludes_demo_context_and_hides_gold(self):
        shared = _candidate("demo", "demo-question")
        count = _candidate("count", "count-question")
        arithmetic = _candidate("arithmetic", "arithmetic-question", "arithmetic")
        candidates = {"count": [shared, count], "arithmetic": [count, arithmetic]}
        demo = {"eval": [{"product_id": "tatqa-demo"}], "reference": []}
        with patch("thesis_system.tatqa._candidates", return_value=candidates), patch(
            "thesis_system.tatqa.build_fixture", return_value=demo,
        ):
            batch = build_held_out_fixture(b"", arithmetic=1, count=1)
        self.assertEqual({row["product_id"] for row in batch["eval"]}, {"tatqa-count", "tatqa-arithmetic"})
        for runtime, gold in zip(batch["eval"], batch["oracle"]):
            self.assertEqual(runtime["split"], "model_test")
            self.assertNotIn("answer", runtime)
            self.assertEqual(gold["input_hash"], digest(runtime))

    def test_metric_denominators_distinguish_known_errors_from_abstention(self):
        cases = [
            {"numeric_status": "fail", "rules": "fail"},
            {"numeric_status": "fail", "rules": "pass"},
            {"numeric_status": "fail", "rules": "unresolved"},
            {"numeric_status": "pass", "rules": "technical_error"},
            {"numeric_status": "unresolved", "rules": "fail"},
        ]
        result = _metrics(cases, "rules")
        self.assertEqual(result["decision_coverage"], 3 / 5)
        self.assertEqual(result["error_precision"], 1.0)
        self.assertEqual(result["error_recall"], 1 / 3)
        self.assertEqual(result["false_pass_rate_among_numeric_errors"], 1 / 3)
        self.assertEqual(result["joint_decided"], 2)


if __name__ == "__main__":
    unittest.main()
