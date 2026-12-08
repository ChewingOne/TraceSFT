import copy
import tempfile
import unittest
from pathlib import Path

from thesis_system.contracts import digest
from thesis_system.sft_compare import GROUPS, compare_reports, score_archive, scoring_identity, select_models


class SFTComparisonTests(unittest.TestCase):
    def setUp(self):
        self.protocol = {
            "protocol_id": "sft-fixture", "target_errors": ["unit_confusion", "year_column"],
            "primary_target": "unit_confusion", "max_non_target_drop": 0,
            "judge": {"backend": "numeric_only"}, "scoring": scoring_identity(),
        }

    def reports(self, split="feedback"):
        rows = [
            {"sample_id": "amount", "split": split, "context": [{"evidence_id": "table", "text": "2022 50; 2023 80"}],
             "question": "What was the amount in 2023?"},
            {"sample_id": "count", "split": split, "context": [{"evidence_id": "list", "text": "A, B"}],
             "question": "How many entries?"},
        ]
        gold = [
            {"sample_id": "amount", "input_hash": digest(rows[0]), "value": "80", "scale": "million",
             "answer_type": "arithmetic", "year_alternatives": [
                 {"value": "50", "scale": "million", "evidence_id": "table", "reason": "2022 column"}]},
            {"sample_id": "count", "input_hash": digest(rows[1]), "value": "2", "scale": "", "answer_type": "count"},
        ]
        results = {}
        for group, answer in zip(GROUPS, ("50 million", "80%", "80%", "80 million"), strict=True):
            predictions = [{
                "sample_id": row["sample_id"], "input_sha256": digest(row),
                "response": "Final answer: " + value, "finish_reason": "stop",
            } for row, value in zip(rows, (answer, "2"), strict=True)]
            archive = {
                "archive_id": f"{group}-{split}", "split": split,
                "adapter_sha256": None if group == "base" else group,
                "generation_identity": {"input": split, "decoding": "greedy"},
                "model_identity": group,
            }
            results[group] = score_archive(rows, gold, predictions, archive=archive, protocol=self.protocol)
        return results

    def test_independent_replies_pair_and_final_requires_the_locked_models(self):
        dev = self.reports()
        result = compare_reports(dev)
        self.assertEqual(result["pair_count"], 2)
        self.assertEqual(result["numeric_transitions"], {"fail -> pass": 1, "pass -> pass": 1})
        self.assertEqual(result["group_metrics"]["base"]["target_errors"]["year_column"]["rate"], 1)
        self.assertEqual(result["group_metrics"]["diagnosis"]["target_errors"]["unit_confusion"]["rate"], 0)
        self.assertNotEqual(result["items"][0]["groups"]["base"]["response"], result["items"][0]["groups"]["diagnosis"]["response"])
        lock = select_models(dev, self.protocol, {"review_budget": 2})
        self.assertEqual(lock["selected_group"], "diagnosis")
        final = self.reports("model_test")
        with self.assertRaisesRegex(ValueError, "选择记录"):
            compare_reports(final)
        self.assertEqual(compare_reports(final, activation=lock)["activation_id"], lock["activation_id"])
        mismatched = copy.deepcopy(final["diagnosis"])
        mismatched["archive"]["model_identity"] = "other-adapter"
        mismatched["report_id"] = digest({key: value for key, value in mismatched.items() if key != "report_id"})
        with self.assertRaisesRegex(ValueError, "模型组身份"):
            compare_reports({**final, "diagnosis": mismatched}, activation=lock)

    def test_gold_is_never_sent_to_judge_and_returned_calls_can_be_reused(self):
        class Judge:
            def __init__(self):
                self.calls = []

            def generate_messages(self, messages, *, max_tokens):
                self.calls.append(messages)
                return {"response": '{"accuracy":"pass","grounding":"pass","line":"L1","reason":"found"}',
                        "finish_reason": "stop", "prompt_tokens": 5, "generation_tokens": 6,
                        "response_id": "fixture", "reported_model": "test"}

        sample = {"sample_id": "amount", "split": "feedback",
                  "context": [{"evidence_id": "table", "text": "Annual report"}], "question": "How much?"}
        oracle = [{"sample_id": "amount", "input_hash": digest(sample), "value": "73", "scale": "million",
                   "answer_type": "arithmetic"}]
        replies = [{"sample_id": "amount", "input_sha256": digest(sample), "response": "Final answer: 3 million"}]
        protocol = {**self.protocol, "judge": {"backend": "deepseek", "model": "deepseek-v4-pro", "max_tokens": 384}}
        archive = {"archive_id": "fixture", "split": "feedback"}
        with tempfile.TemporaryDirectory() as root:
            judge = Judge()
            report = score_archive([sample], oracle, replies, archive=archive, protocol=protocol,
                                   judge=judge, cache_dir=Path(root))
            resumed = score_archive([sample], oracle, replies, archive=archive, protocol=protocol, cache_dir=Path(root))
        self.assertEqual(report, resumed)
        self.assertEqual(len(judge.calls), 1)
        self.assertNotIn("73", str(judge.calls))
        self.assertEqual(report["metrics"]["judge"]["false_pass"], 1)

    def test_select_models_uses_exact_rational_threshold_at_boundary(self):
        protocol = {**self.protocol, "max_non_target_drop": 0.05}

        def run_case(non_target_count, *, baseline_misses, candidate_misses):
            target = {
                "sample_id": "target", "split": "feedback",
                "context": [{"evidence_id": "e0", "text": "Tested 80 units and accepted 20."}],
                "question": "What percentage of units passed?",
            }
            counts = [
                {"sample_id": f"c{i}", "split": "feedback",
                 "context": [{"evidence_id": f"ec{i}", "text": f"Station {i} logged 7 cycles."}],
                 "question": "How many cycles?"}
                for i in range(non_target_count)
            ]
            rows = [target, *counts]
            labels = [
                {"sample_id": "target", "input_hash": digest(target), "value": "25", "scale": "percent",
                 "answer_type": "arithmetic", "unit_confusion_applicable": True},
                *[
                    {"sample_id": row["sample_id"], "input_hash": digest(row), "value": "7", "scale": "",
                     "answer_type": "count", "unit_confusion_applicable": False}
                    for row in counts
                ],
            ]
            reports = {}
            for group in GROUPS:
                misses = candidate_misses if group == "diagnosis" else baseline_misses
                bad = {row["sample_id"] for row in counts[:misses]}
                replies = []
                for row in rows:
                    if row["sample_id"] == "target":
                        value = "25%" if group == "diagnosis" else "25 million"
                    else:
                        value = "6" if row["sample_id"] in bad else "7"
                    replies.append({
                        "sample_id": row["sample_id"], "input_sha256": digest(row),
                        "response": "Final answer: " + value, "finish_reason": "stop",
                    })
                archive = {
                    "archive_id": f"{group}-{non_target_count}", "split": "feedback",
                    "adapter_sha256": None if group == "base" else group,
                    "generation_identity": {"input": digest(rows), "decoding": "greedy"},
                    "model_identity": group,
                }
                reports[group] = score_archive(rows, labels, replies, archive=archive, protocol=protocol)
            return select_models(reports, protocol, {"source": "boundary-test"})

        # 1/19 > 0.05 -> diagnosis excluded; 20/20->19/20 and 19/20->18/20 both equal 1/20 == 0.05 -> both eligible.
        over_limit = run_case(19, baseline_misses=0, candidate_misses=1)
        exact_from_full = run_case(20, baseline_misses=0, candidate_misses=1)
        exact_from_nineteen = run_case(20, baseline_misses=1, candidate_misses=2)
        under_limit = run_case(21, baseline_misses=0, candidate_misses=1)
        self.assertNotIn("diagnosis", over_limit["eligible_order"])
        self.assertEqual(exact_from_full["selected_group"], "diagnosis")
        self.assertEqual(exact_from_nineteen["selected_group"], "diagnosis")
        self.assertEqual(exact_from_full["eligible_order"], exact_from_nineteen["eligible_order"])
        self.assertEqual(under_limit["selected_group"], "diagnosis")


if __name__ == "__main__":
    unittest.main()
