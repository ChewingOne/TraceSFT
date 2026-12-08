"""Offline workflow coverage using the production archive and protocol validators."""

from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from thesis_system import sft_cli, training
from thesis_system.autodl import read_config
from thesis_system.contracts import digest
from thesis_system.sft_experiment_worker import MonitoringController, run_experiment_worker
from thesis_system.store import Store, jsonl
from tests.test_autodl import FakeAPI, FakeSSH, runner_source_hashes
from tests.test_sft_data import gold, sample
from tests.test_sft_pipeline import fixture_archive


class FixtureService:
    def __init__(self, store, protocol_id, base):
        self.store, self.protocol_id, self.base = store, protocol_id, base
        self.jobs = []
        self.locked = False

    def add(self, action, payload, *, group="original", split="feedback"):
        job = {
            "job_id": f"job-{len(self.jobs)}", "experiment_id": "experiment", "action": action, "group": group,
            "split": split, "payload": payload, "status": "queued", "progress": {},
        }
        self.jobs.append(job)
        return job

    @contextmanager
    def worker_lock(self):
        if self.locked:
            raise RuntimeError("unexpected concurrent worker")
        self.locked = True
        try:
            yield
        finally:
            self.locked = False

    def claim_job(self, experiment_id=None):
        for status in ("running", "queued"):
            for job in self.jobs:
                if job["status"] == status and experiment_id in {None, job["experiment_id"]}:
                    job["status"] = "running"
                    return job
        return None

    def job_dir(self, job_id):
        return self.base / job_id

    def get_experiment(self, experiment_id):
        return {"protocol_id": self.protocol_id}

    def verify_job_inputs(self, job):
        assert job["status"] == "running"

    def update_progress(self, job_id, progress):
        self._job(job_id)["progress"] = progress

    def finish_job(self, job_id, *, status, result=None, error=None):
        job = self._job(job_id)
        job.update(status=status, result=result, error=error)
        return job

    def _job(self, job_id):
        return next(job for job in self.jobs if job["job_id"] == job_id)


class ExperimentWorkerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        store = Store(root / "store")
        train = sample("train", "train", "Net sales were 80 million. Operating income was 20 million.",
                       answer="Final answer: 25 million")
        dev = sample("dev", "feedback", "The company reported sales of 400 and operating profits of 100.")
        test = sample("test", "model_test", "Margin equals operating income over sales. Entries are 50 and 200.")
        blobs = {split: jsonl([row]) for split, row in (("train", train), ("dev", dev), ("test", test))}
        blobs.update(dev_gold=[gold(dev)], test_gold=[gold(test)],
                     train_gold=[gold(train, derivation="20 / 80 * 100")])
        protocol = sft_cli.freeze_uploads(store, blobs, source={"kind": "upload"},
                                          **sft_cli.freeze_options(scenario="worker test", max_new_tokens=16))
        self.service = FixtureService(store, protocol["protocol_id"], root / "jobs")
        bundle = root / "bundle"
        info = sft_cli.export_protocol_bundle(store, protocol, bundle)
        self.config_path = root / "task.json"
        self.config_path.write_text(json.dumps({
            "task_id": "worker-test", "bundle_dir": "bundle", "evaluation_inputs": "bundle/evaluation.jsonl",
            "split": "feedback", "region": "westDC3", "gpu_specs": ["4090D"], "image_uuid": "image-0001",
            "min_cuda_version": 124, "remote_python": "/opt/venv/bin/python", "max_hourly_cny": 2,
            "max_open_minutes": 60, "max_total_cny": 1, "max_new_tokens": 16,
        }))
        self.payload = {
            "config_path": str(self.config_path), "config_sha256": digest(read_config(self.config_path)),
            "bundle_sha256": info["bundle_sha256"], "auto_score": True,
        }
        self.bundle = bundle
        incoming = root / "incoming"
        incoming.mkdir()
        output = incoming / "output"
        fixture_archive(bundle, output, {"dev": "Final answer: 25 million"}, run_id="worker-training", mode="train")
        runner = training.read_json(output / "run.json")
        runner["environment"]["sources_sha256"] = runner_source_hashes()
        sft_cli.write_json(output / "run.json", runner)
        training.write_artifact_manifest(output)
        (incoming / "runner.log").write_text("offline fixture\n")
        (incoming / "exit_code").write_text("0\n")
        self.api = FakeAPI()
        self.ssh = FakeSSH(incoming)
        self.now = 10000

    def _sleep(self, seconds):
        self.now += seconds

    def factory(self, config, **options):
        return MonitoringController(config, api=self.api, ssh_factory=lambda snapshot: self.ssh,
                                    clock=lambda: self.now, sleep=self._sleep, **options)

    def run_once(self):
        [job] = run_experiment_worker(self.service, once=True, controller_factory=self.factory)
        return job

    def test_resume_reuses_remote_run_then_scores_and_diagnoses_locked_bundle(self):
        original = self.service.add("autodl", self.payload)
        self.ssh.interrupt_once = True
        with self.assertRaises(KeyboardInterrupt):
            self.run_once()
        self.assertEqual(original["status"], "running")
        self.assertEqual([action for action, _ in self.api.calls], ["create"])

        result = self.run_once()["result"]
        self.assertEqual(original["status"], "completed")
        self.assertEqual(result["shutdown_status"], "confirmed")
        self.assertEqual(result["metrics"]["numeric"]["incorrect"], 1)
        self.assertEqual([item["kind"] for item in result["artifacts"]], ["archive", "score"])
        self.assertEqual([action for action, _ in self.api.calls], ["create", "power_off"])
        self.assertEqual(self.ssh.launches, 1)
        self.assertTrue((Path(result["bundle"]) / "evaluation.jsonl").is_file())

        diagnosis = self.service.add("diagnose", {
            "bundle": result["bundle"], "archive": result["archive"], "report": result["artifacts"][1]["path"],
        })
        diagnosed = self.run_once()["result"]
        self.assertEqual(diagnosis["status"], "completed")
        self.assertEqual(diagnosed["consumed_records"], 1)
        self.assertEqual(diagnosed["findings"], {"requires_evidence_review": 1})
        self.assertEqual([action for action, _ in self.api.calls], ["create", "power_off"])

    def test_config_change_after_queue_does_not_create_gpu(self):
        job = self.service.add("autodl", self.payload)
        changed = json.loads(self.config_path.read_bytes())
        changed.update(max_total_cny=2)
        self.config_path.write_text(json.dumps(changed))
        self.assertEqual(self.run_once()["status"], "failed")
        self.assertIn("排队时锁定", job["error"])
        self.assertEqual(self.api.calls, [])

    def test_scoring_failure_retains_verified_archive_after_power_off(self):
        self.service.add("autodl", self.payload)
        with patch("thesis_system.sft_cli.score_saved_archive", side_effect=ValueError("fixture scoring error")):
            job = self.run_once()
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["result"]["shutdown_status"], "confirmed")
        self.assertIn("fixture scoring error", job["error"])
        self.assertEqual([item["kind"] for item in job["result"]["artifacts"]], ["archive"])

    def test_progress_records_only_typed_metrics_and_detects_stalled_steps(self):
        raw = (
            'gpu=6342, 24100, 71\nfixture raw log data\n'
            '{"optimizer_step":1,"loss":1.5,"elapsed_seconds":10}\n'
            '{"optimizer_step":2,"loss":1.4,"elapsed_seconds":12}\n'
            '{"optimizer_step":3,"loss":1.3,"elapsed_seconds":14,"response":"untrusted data"}\n'
        )
        calls = []

        class ObservedSSH:
            def command(self, script, operation, timeout):
                calls.append(operation)
                return "running" if operation == "查询远端训练进程" else raw

        reports = []
        controller = self.factory(read_config(self.config_path), report=reports.append, planned_steps=6)
        controller.state = {"phase": "training", "stop_by": 11000}
        ssh = ObservedSSH()
        self.assertEqual(controller._remote_status(ssh), "running")
        controller._remote_status(ssh)
        self.assertEqual(calls.count("采集训练进度"), 1)
        self.assertEqual(reports[-1]["optimizer_step"], 3)
        self.assertEqual(reports[-1]["eta_seconds"], 36)
        self.assertEqual(reports[-1]["gpu_used_mib"], 6342)
        self.assertNotIn("untrusted data", repr(reports[-1]))
        self.now += 310
        controller._remote_status(ssh)
        self.assertIn("no_recent_optimizer_step", reports[-1]["alerts"])

    def test_auto_review_uses_task_stage_and_id_for_resumable_ai_record(self):
        job = self.service.add("assistant_review", {
            "source_job_id": "source", "source_attempt": 1, "source_action": "score", "source_status": "completed",
        })
        responses = []

        def ask(experiment_id, question, *, mode, job_id):
            responses.append((experiment_id, question, mode, job_id))
            return {"message_id": "review"}

        self.service.ask = ask
        self.assertEqual(self.run_once()["result"]["assistant_review_id"], "review")
        self.assertEqual((responses[0][2], responses[0][3]), ("results", job["job_id"]))
        self.assertIn("source", responses[0][1])


if __name__ == "__main__":
    unittest.main()
