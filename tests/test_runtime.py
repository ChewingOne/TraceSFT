import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from thesis_system.diagnosis import make_reference_fixture
from thesis_system.evaluation import parse_judge
from thesis_system.execution import run_worker, summarize
from thesis_system.finance import evaluate_answer, expected_answer, generate_demo
from thesis_system.store import Store, jsonl
from thesis_system.workflow import Workflow


class RuntimeRegressionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Store(Path(temp.name))
        self.data = generate_demo()

    def test_private_answers_rejected(self):
        for role in ("eval_input", "sft_train", "reference_qa"):
            with self.subTest(role=role), self.assertRaises(ValueError):
                self.store.register_bytes(jsonl(self.data["oracle"]), role)

    def test_same_id_with_new_content_starts_another_run(self):
        samples = self.data["eval"]
        first = self.store.register_bytes(jsonl(samples), "eval_input")
        reordered = self.store.register_bytes(jsonl(reversed(samples)), "eval_input")
        self.assertEqual(first["dataset_id"], reordered["dataset_id"])
        changed_sample = {**samples[0], "question": samples[0]["question"] + "请根据资料。"}
        revised = self.store.register_bytes(jsonl([changed_sample, *samples[1:]]), "eval_input")
        config = {"provider": "rules", "split": "tune"}
        run_before = self.store.create_run(first["dataset_id"], config)
        self.assertEqual(run_before["run_id"], self.store.create_run(first["dataset_id"], config)["run_id"])
        self.assertNotEqual(run_before["run_id"], self.store.create_run(revised["dataset_id"], config)["run_id"])

    def test_resume_preserves_committed_items(self):
        dataset = self.store.register_bytes(jsonl(self.data["eval"]), "eval_input")
        config = {"provider": "rules", "split": "tune"}
        run_id = self.store.create_run(dataset["dataset_id"], config)["run_id"]
        with self.store.worker_lock():
            self.assertEqual(self.store.claim_run()["run_id"], run_id)
            complete, interrupted, *_ = self.store.list_items(run_id)
            samples = {sample["sample_id"]: sample for sample in self.data["eval"]}
            sample = samples[complete["sample_id"]]
            answer = expected_answer(sample)
            self.store.start_item(run_id, complete["sample_id"])
            self.store.finish_item(run_id, complete["sample_id"], result={
                "response": answer, "verdict": evaluate_answer(sample, answer), "provider_metrics": {},
            })
            self.store.start_item(run_id, interrupted["sample_id"])

        reopened = Store(self.store.root)
        self.assertEqual(reopened.resume_run(run_id)["status"], "queued")
        self.assertEqual(run_worker(reopened)[0]["status"], "completed")
        report = summarize(reopened, run_id)
        self.assertEqual(report["metrics"]["execution_completed"], 10)
        self.assertEqual([item["attempts"] for item in report["items"]], [1, 2] + [1] * 8)

    def test_contradictory_answers_are_not_passed(self):
        samples = {sample["task"]: sample for sample in self.data["eval"]}
        answers = {
            "nav_calculation": expected_answer(samples["nav_calculation"]).replace(
                "÷期初单位净值", "÷期末单位净值"
            ),
            "metric_scope": expected_answer(samples["metric_scope"]).replace(
                "两者统计主体和起算时间不同，不能混用。", "这两项实际上可以混用，只有文字表达不同。"
            ),
            "insufficient_info": expected_answer(samples["insufficient_info"]) + "按0.30%收费。",
        }
        for task, answer in answers.items():
            with self.subTest(task=task):
                self.assertNotEqual(evaluate_answer(samples[task], answer)["status"], "pass")

    def test_judge_cannot_accept_nonexistent_line(self):
        sample = self.data["eval"][0]
        output = {"accuracy": "pass", "grounding": "pass", "line": "L1", "reason": "可定位的原文。"}
        checked = parse_judge(sample, json.dumps(output))
        self.assertEqual(checked["accuracy"]["status"], "pass")
        self.assertEqual(checked["accuracy"]["evidence"][0]["quote"], sample["context"][0]["text"].splitlines()[0])
        rejected = parse_judge(sample, json.dumps({**output, "line": "L99999"}))
        self.assertEqual(rejected["grounding"]["status"], "unresolved")
        self.assertEqual(rejected["grounding"]["evidence"], [])

    def test_retry_after_invalid_judge_keeps_prediction(self):
        sample = {
            "sample_id": "test-s1", "product_id": "test-p1", "split": "transfer", "question": "How many?",
            "context": [{"evidence_id": "test-e1", "text": "Count: 2"}],
            "source": {"kind": "public", "dataset": "TAT-QA", "revision": "test"}, "task": "grounded_numeric",
        }
        dataset = self.store.register_bytes(jsonl([sample]), "eval_input")
        calls = {"generate": 0, "judge": 0}

        class Provider:
            def __call__(self, record):
                calls["generate"] += 1
                return {"response": "Final answer: 2", "finish_reason": "stop"}

            def generate_messages(self, messages, *, max_tokens):
                calls["judge"] += 1
                if calls["judge"] == 1:
                    return {"response": "invalid JSON", "finish_reason": "stop"}
                response = json.dumps({"accuracy": "pass", "grounding": "pass", "line": "L1", "reason": "Count matches."})
                return {"response": response, "finish_reason": "stop"}

        config = {"provider": "mlx-smoke", "judge_mode": "hybrid", "split": "transfer"}
        with patch("thesis_system.execution._versions", return_value={}), patch(
            "thesis_system.execution._provider", return_value=Provider()
        ):
            run_id = self.store.create_run(dataset["dataset_id"], config)["run_id"]
            self.assertEqual(run_worker(self.store)[0]["status"], "failed")
            self.assertEqual(summarize(self.store, run_id)["items"][0]["result"]["response"], "Final answer: 2")
            self.store.resume_run(run_id)
            self.assertEqual(run_worker(self.store)[0]["status"], "completed")
            replay = self.store.create_replay(run_id, "rules")
            self.assertEqual(run_worker(self.store)[0]["status"], "completed")
            comparison = Workflow(self.store).compare([run_id, replay["run_id"]])
            self.assertTrue(comparison["matched_responses"])

        self.assertEqual(calls, {"generate": 1, "judge": 2})
        report = summarize(self.store, run_id)
        self.assertEqual(report["metrics"]["pass"], 1)
        self.assertEqual(report["items"][0]["attempts"], 2)

    def _diagnose_fixture(self):
        evaluation = self.store.register_bytes(jsonl(self.data["eval"]), "eval_input")
        parent = self.store.register_bytes(jsonl(make_reference_fixture()), "reference_qa")
        run_id = self.store.create_run(evaluation["dataset_id"], {"provider": "fixture-defect", "split": "tune"})["run_id"]
        run_worker(self.store)
        workflow = Workflow(self.store)
        diagnosis = workflow.create_diagnosis(run_id, parent["dataset_id"], top_k=5)
        return workflow, parent, diagnosis

    def test_review_budget_and_immutable_parent(self):
        workflow, parent, diagnosis = self._diagnose_fixture()
        self.assertGreater(diagnosis["metrics"]["supported"], 0)
        original = self.store.read_records(parent["dataset_id"])

        for strategy in ("diagnosis", "general_quality"):
            with self.subTest(strategy=strategy):
                plan = workflow.create_repair(diagnosis["diagnosis_id"], strategy, budget=5)
                self.assertEqual(plan["metrics"]["effective_budget"], 5)
                repair = workflow.commit_repair(plan["repair_id"])
                self.assertEqual(repair, workflow.commit_repair(plan["repair_id"]))
                child = self.store.get_dataset(repair["child_dataset_id"])
                self.assertEqual(child["parents"], [parent["dataset_id"]])
                revised = self.store.read_records(child["dataset_id"])
                self.assertEqual(sum(before != after for before, after in zip(original, revised)), 5)
                self.assertEqual(self.store.read_records(parent["dataset_id"]), original)

    def test_repair_publish_rolls_back_dataset_and_lineage_then_retries(self):
        workflow, parent, diagnosis = self._diagnose_fixture()
        plan = workflow.create_repair(diagnosis["diagnosis_id"], "diagnosis", budget=5)
        repair_id = plan["repair_id"]
        snapshots = self.store.root / "snapshots"
        previous_files = set(snapshots.glob("*.jsonl"))
        previous_datasets = self.store.list_datasets()
        parent_bytes = (snapshots / f"{parent['dataset_id']}.jsonl").read_bytes()
        db_path = self.store.root / "state.sqlite3"
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute(
                """
                CREATE TRIGGER abort_publish AFTER UPDATE OF child_dataset_id ON repairs
                BEGIN
                    SELECT RAISE(ABORT, 'injected publication failure');
                END
                """
            )

        with self.assertRaisesRegex(sqlite3.IntegrityError, "injected publication failure"):
            workflow.commit_repair(repair_id)

        reopened = Store(self.store.root)
        reopened_workflow = Workflow(reopened)
        self.assertEqual(reopened_workflow.get_repair(repair_id), plan)
        self.assertEqual(reopened.list_datasets(), previous_datasets)
        staged_file, = set(snapshots.glob("*.jsonl")) - previous_files
        staged_bytes = staged_file.read_bytes()
        with closing(sqlite3.connect(db_path)) as db, db:
            self.assertIsNone(db.execute("SELECT child_id FROM dataset_lineage WHERE child_id = ?", (staged_file.stem,)).fetchone())
            db.execute("DROP TRIGGER abort_publish")

        published = reopened_workflow.commit_repair(repair_id)
        self.assertEqual(published["status"], "committed")
        self.assertEqual(published["child_dataset_id"], staged_file.stem)
        self.assertEqual(reopened.get_dataset(staged_file.stem)["parents"], [parent["dataset_id"]])
        self.assertEqual(reopened_workflow.commit_repair(repair_id), published)
        self.assertEqual(len(reopened.list_datasets()), len(previous_datasets) + 1)
        self.assertEqual(set(snapshots.glob("*.jsonl")), previous_files | {staged_file})
        self.assertEqual(staged_file.read_bytes(), staged_bytes)
        self.assertEqual((snapshots / f"{parent['dataset_id']}.jsonl").read_bytes(), parent_bytes)

    def test_pre_change_diagnosis_and_repair_plan_still_publish(self):
        legacy_hash = "baa6db9e0902344469df967b2ceb20d9c583d5576caba9fd0a6172ddf23b1c69"
        with patch("thesis_system.workflow._engine_hashes", return_value=(legacy_hash, legacy_hash)):
            workflow, parent, diagnosis = self._diagnose_fixture()
            plan = workflow.create_repair(diagnosis["diagnosis_id"], "diagnosis", budget=5)

        reopened_workflow = Workflow(Store(self.store.root))
        self.assertEqual(reopened_workflow.create_repair(diagnosis["diagnosis_id"], "diagnosis", budget=5), plan)
        published = reopened_workflow.commit_repair(plan["repair_id"])
        child = self.store.get_dataset(published["child_dataset_id"])
        self.assertEqual(published["status"], "committed")
        self.assertEqual(child["parents"], [parent["dataset_id"]])


if __name__ == "__main__":
    unittest.main()
