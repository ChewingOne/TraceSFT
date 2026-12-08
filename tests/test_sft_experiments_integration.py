"""Reopen a real workspace and exercise the registered SFT workflow offline."""

import json
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

from thesis_system import sft_cli, training
from thesis_system.sft_compare import GROUPS
from thesis_system import sft_experiment_worker
from thesis_system.sft_experiment_worker import run_experiment_worker
from thesis_system.sft_experiments import ExperimentService
from thesis_system.store import Store, jsonl
from tests.test_sft_data import gold, sample
from tests.test_sft_pipeline import fixture_archive


class ExperimentIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        self.store = Store(self.path / "state")
        self.service = ExperimentService(self.store)
        train = sample("train", "train", "Net sales were 80 million. Operating income was 20 million.",
                       answer="Final answer: 25 million")
        dev = sample("dev-target", "feedback", "The company reported sales of 400 and operating profits of 100.")
        other_dev = sample("dev-other", "feedback", "The shipping business operated a fleet of 60 tractor units.")
        test = sample("test-target", "model_test", "Margin equals operating income over sales. Entries are 50 and 200.")
        other_test = sample("test-other", "model_test", "There were 60 component models in the warehouse inventory.")
        other_dev_gold = {**gold(other_dev, "60"), "scale": "", "answer_type": "count", "unit_confusion_applicable": False}
        other_test_gold = {**gold(other_test, "60"), "scale": "", "answer_type": "count", "unit_confusion_applicable": False}
        self.protocol = sft_cli.freeze_uploads(
            self.store, {
                "train": jsonl([train]), "dev": jsonl([dev, other_dev]), "test": jsonl([test, other_test]),
                "dev_gold": [gold(dev), other_dev_gold], "test_gold": [gold(test), other_test_gold],
                "train_gold": [gold(train, derivation="20 / 80 * 100")],
            },
            source={"kind": "upload"},
            **sft_cli.freeze_options(scenario="工作流验收", max_new_tokens=16),
        )
        self.experiment_id = self.service.create_experiment(
            "同预算数据修复", "比较冻结题集上的单位混淆率", self.protocol["protocol_id"],
        )["experiment_id"]

    def _job(self, service, job_id):
        return next(row for row in service.get_experiment(self.experiment_id)["jobs"] if row["job_id"] == job_id)

    def _run_stage(self, action, *, group=None, split="feedback", options=None, service=None):
        service = service or self.service
        queued = service.queue_stage(self.experiment_id, action, group=group, split=split, options=options)
        run_experiment_worker(service, once=True)
        job = self._job(service, queued["job_id"])
        self.assertEqual(job["status"], "completed", job["error"])
        return job["result"]

    def _score(self, group, bundle, split, responses, source=None, service=None):
        output = self.path / f"{split}-{group}"
        mode = "base" if group == "base" else "adapter_eval" if source else "train"
        fixture_archive(Path(bundle["bundle"]), output, responses, run_id=f"{split}-{group}", mode=mode, source=source)
        score = self._run_stage("score", group=group, split=split, service=service, options={
            "bundle_path": bundle["bundle"], "archive_path": output,
        })
        self.assertEqual(score["archive"], str(output.resolve()))
        return output

    def test_persistent_workflow_connects_bundle_scores_repairs_and_final_test(self):
        overrides = {"overrides": {"max_steps": 1, "gradient_accumulation_steps": 1}}
        outputs = {"dev-target": "Final answer: 25 million", "dev-other": "Final answer: 60"}
        sources = {}
        for group in ("base", "original"):
            bundle = self._run_stage("bundle", group=group, options=overrides)
            sources[group] = self._score(group, bundle, "feedback", outputs)
        diagnosis = self._run_stage("diagnose")
        self.assertEqual(diagnosis["findings"], {"requires_evidence_review": 1})
        self.assertEqual(diagnosis["consumed_records"], 1)
        for group in ("general_quality", "diagnosis"):
            patch = self._run_stage("plan_repair", options={"strategy": group, "budget": 1})
            self.assertEqual(patch["proposed_patches"], 1)
            publication = self._run_stage("publish_repair", options={"strategy": group})
            bundle = self._run_stage("bundle", group=group, options=overrides)
            self.assertEqual(bundle["dataset_id"], publication["child_dataset_id"])
            response = outputs | {"dev-target": "Final answer: 25%"} if group == "diagnosis" else outputs
            sources[group] = self._score(group, bundle, "feedback", response)

        selection = self._run_stage("select")
        self.assertEqual(selection["selected_group"], "diagnosis")
        self.assertFalse(sft_cli._selection_path(self.store, self.protocol["protocol_id"]).exists())
        reopened = ExperimentService(Store(self.store.root))
        self.assertEqual(reopened.get_experiment(self.experiment_id)["protocol_id"], self.protocol["protocol_id"])
        for group in GROUPS:
            bundle = self._run_stage("bundle", group=group, split="model_test", service=reopened)
            evaluation = training.read_json(Path(bundle["bundle"]) / "evaluation_plan.json")
            self.assertEqual(evaluation["activation_id"], selection["activation_id"])
            response = "Final answer: 25%" if group == "diagnosis" else "Final answer: 25 million"
            self._score(group, bundle, "model_test", {"test-target": response, "test-other": "Final answer: 60"},
                        source=sources[group] if group != "base" else None, service=reopened)
        comparison = self._run_stage("compare", split="model_test", service=reopened)
        self.assertEqual(comparison["pair_count"], 2)
        self.assertEqual(comparison["diagnosis_minus_general_quality"]["target_error_rate"]["unit_confusion"], -1.0)
        final = reopened.get_experiment(self.experiment_id)
        self.assertEqual(final["status"], "completed")
        self.assertEqual(len([row for row in final["artifacts"] if row["kind"] == "score"]), 8)

    def test_failed_job_queues_one_optional_summary_and_persists_model_response(self):
        self.service.set_auto_assistant(self.experiment_id, True)
        queued = self.service.queue_stage(self.experiment_id, "bundle", group="original",
                                          options={"overrides": {"max_steps": 1}})
        config_path = Path(queued["payload"]["config_path"])
        config_path.write_text(json.dumps({"max_steps": 5}))
        with patch("thesis_system.sft_assistant.ask_assistant") as ask:
            run_experiment_worker(self.service, once=True)
            ask.assert_not_called()
            run = self._job(self.service, queued["job_id"])
            self.assertEqual(run["status"], "failed")
            self.assertIn("输入归档已变更", run["error"])
            review, = [row for row in self.service.get_experiment(self.experiment_id)["jobs"]
                       if row["action"] == "assistant_review"]
            self.assertEqual(review["payload"]["source_job_id"], run["job_id"])
            ask.return_value = {"mode": "status", "answer": "输入配置在执行前发生变化。"}
            run_experiment_worker(self.service, once=True)
            self.assertEqual(ask.call_count, 1)
            self.assertEqual(ask.call_args.kwargs["mode"], "status")

        reopened = ExperimentService(Store(self.store.root))
        saved = reopened.get_experiment(self.experiment_id)
        message, = saved["assistant_messages"]
        self.assertEqual(message["job_id"], review["job_id"])
        self.assertEqual(saved["status"], "failed")
        self.assertEqual(run_experiment_worker(reopened, once=True), [])

    def test_enabled_assistant_reviews_live_alert_without_blocking_active_training(self):
        self._run_stage("bundle", group="original")
        self.service.set_auto_assistant(self.experiment_id, True)
        task = self.service.queue_autodl_config(self.experiment_id, "original", "feedback", {
            "task_id": "fixture-advisory", "region": "westDC3", "gpu_specs": ["4090D"], "image_uuid": "image-0001",
            "min_cuda_version": 124, "remote_python": "/opt/venv/bin/python", "max_hourly_cny": 2,
            "max_open_minutes": 60, "max_total_cny": 1,
        })
        task_id = task["job_id"]
        real_execute = sft_experiment_worker.execute_experiment_job
        claim = self.service.claim_job
        alert_reviewed = Event()
        training_finished = Event()
        while_running = []

        def execute(service, job, **options):
            if job["job_id"] != task_id:
                return real_execute(service, job, **options)
            for alerts in (["budget_near_limit"], [], ["budget_near_limit"]):
                service.update_progress(task_id, {"phase": "training", "optimizer_step": 3, "alerts": alerts})
            self.assertTrue(alert_reviewed.wait(2), [
                (row["action"], row["status"], row["error"])
                for row in service.get_experiment(self.experiment_id)["jobs"]
            ])
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                if service.get_experiment(self.experiment_id)["assistant_messages"]:
                    break
                time.sleep(0.01)
            else:
                self.fail("assistant response was not persisted while the training job was active")
            training_finished.set()
            return {}

        def fake_assistant(question, *, mode, evidence, provider=None):
            if "开机预算接近上限" in question:
                while_running.append(self._job(self.service, task_id)["status"])
                alert_reviewed.set()
            return {"mode": mode, "answer": "已读取对应任务的观测证据。"}

        def claim_until_finished(experiment_id=None, *, assistant_only=None):
            if assistant_only is False and training_finished.is_set():
                raise KeyboardInterrupt()
            return claim(experiment_id, assistant_only=assistant_only)

        with patch.object(self.service, "claim_job", side_effect=claim_until_finished), patch(
            "thesis_system.sft_experiment_worker.execute_experiment_job", side_effect=execute,
        ), patch("thesis_system.sft_assistant.ask_assistant", side_effect=fake_assistant):
            with self.assertRaises(KeyboardInterrupt):
                run_experiment_worker(self.service, poll_seconds=0.01)
        self.assertEqual(while_running, ["running"])
        final = self.service.get_experiment(self.experiment_id)
        alert_job, = [job for job in final["jobs"] if job["payload"].get("source_alert") == "budget_near_limit"]
        self.assertEqual(alert_job["status"], "completed")
        self.assertEqual(self._job(self.service, task_id)["status"], "completed")

    def test_assistant_evidence_prioritizes_mode_relevant_dev_artifacts_over_late_holdout_runs(self):
        experiment = {
            "experiment_id": self.experiment_id,
            "title": "Long lifecycle experiment",
            "objective": "Verify mode-aware recall without holdout leakage",
            "status": "completed",
            "protocol_id": None,
            "jobs": [
                {"job_id": "sfxj_" + "1" * 64, "action": "diagnose", "group": "original", "split": "feedback",
                 "status": "completed", "payload": {}, "progress": {}, "result": {}, "error": None},
                {"job_id": "sfxj_" + "2" * 64, "action": "plan_repair", "group": "diagnosis", "split": "feedback",
                 "status": "completed", "payload": {"budget": 32}, "progress": {}, "result": {}, "error": None},
                {"job_id": "sfxj_" + "3" * 64, "action": "publish_repair", "group": "diagnosis", "split": "feedback",
                 "status": "completed", "payload": {}, "progress": {}, "result": {}, "error": None},
                *[
                    {"job_id": f"sfxj_{i:064x}", "action": "autodl", "group": "original", "split": "model_test",
                     "status": "completed", "payload": {"task_id": f"test-{i}"}, "progress": {}, "result": {}, "error": None}
                    for i in range(10, 26)
                ],
            ],
            "artifacts": [
                {"artifact_id": "sfxa_diag", "job_id": "sfxj_" + "1" * 64, "kind": "diagnosis", "group": "original",
                 "split": "feedback", "summary": {"diagnosis_id": "sftd_1"}},
                {"artifact_id": "sfxa_plan", "job_id": "sfxj_" + "2" * 64, "kind": "repair_plan", "group": "diagnosis",
                 "split": "feedback", "summary": {"repair_id": "sftr_1", "budget": 32}},
                {"artifact_id": "sfxa_pub", "job_id": "sfxj_" + "3" * 64, "kind": "publication", "group": "diagnosis",
                 "split": "feedback", "summary": {"publication_id": "sftpub_1", "patch_count": 14}},
                *[
                    {"artifact_id": f"sfxa_test_{i}", "job_id": f"sfxj_{i:064x}", "kind": "score", "group": "original",
                     "split": "model_test", "summary": {"report_id": f"rep_{i}"}}
                    for i in range(10, 26)
                ],
            ],
            "events": [],
        }
        for mode in ("diagnosis", "repair"):
            rows = self.service._assistant_evidence(experiment, mode=mode)
            ids = {row["id"] for row in rows}
            self.assertIn("sfxa_diag", ids)
            self.assertIn("sfxa_plan", ids)
            self.assertIn("sfxa_pub", ids)
            self.assertTrue(all(row["data"].get("split") != "model_test" for row in rows))
        results_rows = self.service._assistant_evidence(experiment, mode="results")
        self.assertTrue(any(row["data"].get("split") == "model_test" for row in results_rows))


if __name__ == "__main__":
    unittest.main()
