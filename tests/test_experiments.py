import tempfile
import unittest
from unittest.mock import patch

from thesis_system.experiments import compare_pairs
from thesis_system.finance import generate_demo
from thesis_system.review import ReviewService
from thesis_system.store import Store, jsonl


class PairedExperimentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = Store(temporary.name)
        self.samples = generate_demo()["eval"][:4]
        self.dataset = self.store.register_bytes(jsonl(self.samples), "eval_input")
        dependencies = patch("thesis_system.execution._versions", return_value={})
        dependencies.start()
        self.addCleanup(dependencies.stop)

    def create_run(self, judge_mode, dataset=None):
        return self.store.create_run((dataset or self.dataset)["dataset_id"], {
            "provider": "mlx-smoke", "split": "tune", "judge_mode": judge_mode,
        })

    def finish(self, run, states, *, replay=False, first_suffix="", with_judge=False):
        run_id = run["run_id"]
        with self.store.worker_lock():
            self.assertEqual(self.store.claim_run()["run_id"], run_id)
            for i, (item, state) in enumerate(zip(self.store.list_items(run_id), states)):
                sample_id = item["sample_id"]
                metrics = {"generation_tokens": 5, "latency_ms": 3.0, "finish_reason": "stop"}
                response = f"Answer {i}" + (first_suffix if i == 0 else "")
                self.store.start_item(run_id, sample_id)
                if not replay:
                    self.store.save_prediction(run_id, sample_id, {"response": response, **metrics})
                if replay:
                    self.assertEqual(self.store.read_prediction(run_id, sample_id)["response"], response)
                result = {
                    "response": response,
                    "provider_metrics": metrics,
                    "verdict": {"status": "unresolved" if state == "technical_error" else state, "reason": state},
                }
                if with_judge:
                    result.update(judge_raw="mock", judge_metrics={"generation_tokens": 7, "latency_ms": 2.0})
                error = "invalid JSON" if state == "technical_error" else None
                self.store.finish_item(run_id, sample_id, result=result, error=error)
            self.store.finish_run(run_id)

    def test_transitions_and_review_use_same_answer_and_report_cost_scope(self):
        base = self.create_run("rules")
        self.finish(base, ["fail", "pass", "unresolved", "pass"])
        replay = self.store.create_replay(base["run_id"], "hybrid")
        self.finish(replay, ["pass", "technical_error", "unresolved", "pass"], replay=True, with_judge=True)
        review = ReviewService(self.store)
        first, _, third, fourth = self.store.list_items(base["run_id"])
        review.save_review(base["run_id"], first["sample_id"], "fail", "资料不支持这个答案。")
        review.save_review(base["run_id"], third["sample_id"], "pass", "首份人工复核。")
        review.save_review(replay["run_id"], third["sample_id"], "fail", "第二份人工复核。")
        review.save_review(replay["run_id"], fourth["sample_id"], "unresolved", "缺少判断依据。")

        result = compare_pairs(self.store, base["run_id"], replay["run_id"])
        self.assertTrue(result["alignment"]["candidate_replays_base"])
        self.assertEqual(result["alignment"]["common_prediction_source"], base["run_id"])
        self.assertEqual(result["metrics"]["changed"], 2)
        self.assertEqual(result["metrics"]["joint_decision_agreement"], 0.5)
        self.assertEqual(result["metrics"]["candidate_states"]["technical_error"], 1)
        self.assertEqual(sum(transition["count"] for transition in result["transitions"]), 4)
        self.assertEqual(result["metrics"]["review"]["covered"], 3)
        self.assertEqual(result["metrics"]["review"]["decisive"], 1)
        self.assertEqual(result["metrics"]["review"]["conflicts"], 1)
        self.assertEqual(result["metrics"]["review"]["candidate"]["false_pass"], 1)
        self.assertEqual(result["metrics"]["review"]["base"]["agreement"], 1.0)
        self.assertEqual(result["items"][1]["candidate"]["reason"], "invalid JSON")
        self.assertEqual(result["metrics"]["candidate_cost"]["new_generation_tokens_known"], 0)
        self.assertEqual(result["metrics"]["candidate_cost"]["generation_tokens"]["sum"], 20)
        self.assertEqual(result["metrics"]["candidate_cost"]["judge_output_tokens"]["sum"], 28)

    def test_rejects_mismatched_response_even_when_only_whitespace_changes(self):
        base = self.create_run("rules")
        self.finish(base, ["pass"] * 4)
        candidate = self.create_run("hybrid")
        self.finish(candidate, ["pass"] * 4, first_suffix=" ")
        with self.assertRaisesRegex(ValueError, "归档回答不同"):
            compare_pairs(self.store, base["run_id"], candidate["run_id"])

    def test_common_source_review_applies_to_both_replays(self):
        source = self.create_run("rules")
        self.finish(source, ["unresolved"] * 4)
        sample = self.store.list_items(source["run_id"])[0]
        ReviewService(self.store).save_review(source["run_id"], sample["sample_id"], "fail", "原回答口径错误。")
        rules = self.store.create_replay(source["run_id"], "rules")
        self.finish(rules, ["unresolved"] * 4, replay=True)
        hybrid = self.store.create_replay(source["run_id"], "hybrid")
        self.finish(hybrid, ["pass"] * 4, replay=True, with_judge=True)

        report = compare_pairs(self.store, rules["run_id"], hybrid["run_id"])
        self.assertEqual(report["alignment"]["common_prediction_source"], source["run_id"])
        self.assertEqual(report["metrics"]["review"]["covered"], 1)
        self.assertEqual(report["metrics"]["review"]["candidate"]["false_pass"], 1)

    def test_rejects_changed_input_with_same_sample_ids_and_responses(self):
        base = self.create_run("rules")
        self.finish(base, ["pass"] * 4)
        revised = [dict(sample) for sample in self.samples]
        revised[0]["question"] += " 请结合资料核实。"
        newer = self.store.register_bytes(jsonl(revised), "eval_input")
        candidate = self.create_run("hybrid", dataset=newer)
        self.finish(candidate, ["pass"] * 4)
        with self.assertRaisesRegex(ValueError, "输入指纹"):
            compare_pairs(self.store, base["run_id"], candidate["run_id"])


if __name__ == "__main__":
    unittest.main()
