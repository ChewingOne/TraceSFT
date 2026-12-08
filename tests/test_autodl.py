import io
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

from thesis_system import sft_runner
from thesis_system.engine import contracts, inference
from thesis_system.sft import training
from thesis_system.autodl import REPORTED_RUNNER_SOURCES, Controller, file_hash, read_config
from thesis_system.autodl_provider import APIError, AutoDLError, AutoDLPro
from thesis_system.contracts import digest
from thesis_system.finance import generate_demo
from thesis_system.store import Store, jsonl
from thesis_system.training import (export_training_bundle, generation_settings, optimizer_windows,
                                    read_training_bundle, write_artifact_manifest)


def runner_source_hashes():
    sources = [Path(module.__file__) for module in (contracts, inference, sft_runner, training)]
    return {source.name: file_hash(source) for source in sources}


class FakeAPI:
    def __init__(self, *, price=1970, create_timeout=False, appears=True):
        self.price = price
        self.create_timeout = create_timeout
        self.appears = appears
        self.row = None
        self.calls = []

    def instances(self):
        return [self.row] if self.row is not None else []

    def create(self, **args):
        self.calls.append(("create", args))
        if self.appears:
            self.row = {"uuid": "pro-0001", "name": args["instance_name"], "status": "running",
                        "gpu_spec_uuid": args["gpu_spec_uuid"], "req_gpu_amount": 1, "charge_type": "payg"}
        if self.create_timeout:
            raise APIError("create", "Timeout", ambiguous=True)
        return self.row["uuid"]

    def status(self, uuid):
        return self.row["status"]

    def snapshot(self, uuid):
        return {"payg_price": self.price, "region_sign": "example-a", "snapshot_gpu_alias_name": "GPU",
                "root_password": "fixture-password", "jupyter_token": "fixture-token"}

    def power_off(self, uuid):
        self.calls.append(("power_off", uuid))
        self.row["status"] = "shutdown"

    def release(self, uuid):
        self.calls.append(("release", uuid))
        self.row = None


class FakeSSH:
    def __init__(self, archive, *, transfer_failure=False, exit_code=0, interrupt_once=False):
        self.archive = archive
        self.transfer_failure = transfer_failure
        self.exit_code = exit_code
        self.interrupt_once = interrupt_once
        self.launched = False
        self.launches = 0
        self.uploads = 0
        self.commands = []

    def command(self, script, operation, timeout=25):
        self.commands.append(script)
        if operation.startswith("核验共享挂载"):
            return "NVIDIA Test GPU, 24100, 575.32\n12.8\n200000"
        if operation == "查询远端训练进程":
            if self.launched and self.interrupt_once:
                self.interrupt_once = False
                raise KeyboardInterrupt
            return str(self.exit_code) if self.launched else "empty"
        if operation == "启动脱离 SSH 的训练进程":
            self.launched = True
            self.launches += 1
        return ""

    def upload(self, *args, **kwargs):
        self.uploads += 1

    def download_archive(self, directory, path, timeout, *, successful):
        if self.transfer_failure:
            raise AutoDLError("模拟下载失败")
        with tarfile.open(path, "w") as archive:
            for name in ("runner.log", "exit_code", "output"):
                archive.add(self.archive / name, arcname=name)


class AutoDLTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        data = generate_demo()
        store = Store(self.root / "dataset")
        training = data["train"][:3]
        dataset = store.register_bytes(jsonl(training), "sft_train")
        self.plan = export_training_bundle(store.read_records(dataset["dataset_id"]), dataset, self.root / "bundle")
        self.rows = [row for row in data["eval"] if row["split"] == "tune"]
        (self.root / "eval.jsonl").write_bytes(jsonl(data["eval"]))
        self.config_path = self.root / "task.json"
        self.config_path.write_text(json.dumps({
            "task_id": "smoke-test", "bundle_dir": "bundle", "evaluation_inputs": "eval.jsonl", "split": "tune",
            "region": "westDC3", "gpu_specs": ["4090D"], "image_uuid": "image-0001", "min_cuda_version": 124,
            "remote_python": "/opt/venv/bin/python", "max_hourly_cny": 2, "max_open_minutes": 60,
            "max_total_cny": 1, "base_only": True,
        }), encoding="utf-8")
        self.config = read_config(self.config_path)
        self.archive = self.root / "mock-remote-archive"
        self._fake_archive()
        self.now = 10000

    def _fake_archive(self):
        output = self.archive / "output"
        output.mkdir(parents=True)
        (self.archive / "runner.log").write_text("fixture generation\n", encoding="utf-8")
        (self.archive / "exit_code").write_text("0\n", encoding="utf-8")
        predictions = [{"sample_id": row["sample_id"], "input_hash": digest(row), "input_sha256": digest(row), "response": "fixture",
                        "status": "completed"} for row in self.rows]
        (output / "predictions.jsonl").write_bytes(jsonl(predictions))
        run = {key: self.plan[key] for key in ("bundle_sha256", "dataset_id", "snapshot_sha256", "base_model",
                                               "template", "config_sha256")}
        run.update(status="completed", exit_code=0, mode="base", base_only=True, optimizer_steps=0, supervised_tokens=0,
                   environment={"sources_sha256": runner_source_hashes()},
                   evaluation={"completed": len(self.rows), "failed": 0, "record_count": len(self.rows),
                               "snapshot_sha256": digest(self.rows), "settings": generation_settings(self.plan, 384), "split": "tune",
                               "input_index_sha256": digest([[row["sample_id"], row["input_hash"]] for row in predictions])})
        (output / "run.json").write_text(json.dumps(run), encoding="utf-8")
        write_artifact_manifest(output)

    def _sleep(self, seconds):
        self.now += seconds

    def _controller(self, api, ssh):
        return Controller(self.config, api=api, ssh_factory=lambda snapshot: ssh, clock=lambda: self.now, sleep=self._sleep)

    def test_standalone_runner_starts_from_the_uploaded_archive(self):
        controller = self._controller(FakeAPI(), FakeSSH(self.archive))
        controller.run()
        extracted = self.root / "uploaded"
        with tarfile.open(controller.directory / "input.tar") as archive:
            archive.extractall(extracted, filter="data")
        result = subprocess.run(
            [sys.executable, "-E", "-S", "-B", "-m", "thesis_system.sft_runner", "--help"],
            cwd=extracted, capture_output=True, text=True, check=True, timeout=15,
        )
        self.assertIn("--bundle", result.stdout)
        self.assertEqual(
            {name: file_hash(extracted / "thesis_system" / name) for name in REPORTED_RUNNER_SOURCES},
            runner_source_hashes(),
        )

    def test_paid_lifecycle_archives_before_release_and_reuses_task(self):
        api = FakeAPI()
        ssh = FakeSSH(self.archive)
        controller = self._controller(api, ssh)
        self.assertEqual(controller.check()["compute_limit_seconds"], 1800)
        self.assertEqual(api.calls, [])
        complete = controller.run()
        self.assertEqual(complete["phase"], "completed")
        self.assertEqual(complete["archive"]["prediction_count"], len(self.rows))
        self.assertEqual(complete["shutdown_status"], "confirmed")
        self.assertEqual(ssh.uploads, 1)
        self.assertTrue(any("--base-only" in script for script in ssh.commands))
        self.assertTrue(any("/usr/bin/shutdown" in args["start_command"] for action, args in api.calls if action == "create"))
        redacted = controller.path.read_text(encoding="utf-8")
        self.assertNotIn("fixture-password", redacted)
        self.assertNotIn("fixture-token", redacted)
        self.assertEqual(self._controller(api, ssh).run(), complete)
        self.assertEqual(controller.release()["phase"], "released")
        self.assertEqual([operation for operation, _ in api.calls], ["create", "power_off", "release"])

    def test_ambiguous_creation_reconciles_without_second_create(self):
        api = FakeAPI(create_timeout=True)
        controller = self._controller(api, FakeSSH(self.archive))
        self.assertEqual(controller.run()["phase"], "completed")
        self.assertEqual([operation for operation, _ in api.calls].count("create"), 1)

    def test_no_duplicate_when_timed_out_instance_is_not_visible(self):
        api = FakeAPI(create_timeout=True, appears=False)
        controller = self._controller(api, FakeSSH(self.archive))
        for _ in range(2):
            with self.assertRaisesRegex(AutoDLError, "创建结果尚未确认"):
                controller.run()
        self.assertEqual(controller.status()["phase"], "creating")
        self.assertEqual([operation for operation, _ in api.calls], ["create"])

    def test_expensive_instance_is_stopped_without_upload(self):
        api = FakeAPI(price=3000)
        ssh = FakeSSH(self.archive)
        controller = self._controller(api, ssh)
        with self.assertRaisesRegex(AutoDLError, "实际小时价"):
            controller.run()
        self.assertEqual(controller.status()["shutdown_status"], "confirmed")
        self.assertEqual([operation for operation, _ in api.calls], ["create", "power_off"])
        self.assertEqual(ssh.uploads, 0)
        self.assertEqual(controller.release()["phase"], "released")

    def test_frozen_evaluation_plan_blocks_inconsistent_inputs_before_creation(self):
        api = FakeAPI()
        controller = self._controller(api, FakeSSH(self.archive))
        path = self.root / "bundle" / "evaluation_plan.json"
        plan = {"split": "tune", "evaluation_sha256": digest(self.rows), "record_count": len(self.rows),
                "settings": generation_settings(self.plan, 384)}
        for bad in ({"evaluation_sha256": "bad"}, {"split": "feedback"}, {"record_count": 0},
                    {"settings": generation_settings(self.plan, 48)}):
            with self.subTest(bad=bad):
                path.write_text(json.dumps({**plan, **bad}), encoding="utf-8")
                with self.assertRaisesRegex(AutoDLError, "与 evaluation_plan.json 不匹配"):
                    controller.run()
        self.assertEqual(api.calls, [])
        path.write_text(json.dumps(plan), encoding="utf-8")
        self.assertEqual(controller.check()["evaluation_plan"], plan)
        archive = self.archive / "output" / "run.json"
        run = json.loads(archive.read_text(encoding="utf-8"))
        run["evaluation"]["plan_sha256"] = digest(plan)
        archive.write_text(json.dumps(run), encoding="utf-8")
        write_artifact_manifest(archive.parent)
        self.assertEqual(controller.run()["phase"], "completed")
        self.assertEqual(json.loads((controller.directory / "locked-input" / "bundle" / path.name).read_text()), plan)

    def test_final_evaluation_rejects_training_and_requires_activation_on_frozen_plan(self):
        api = FakeAPI()
        ssh = FakeSSH(self.archive)
        self.config.update(split="model_test", base_only=False)
        rows = [{**row, "split": "model_test"} for row in self.rows]
        (self.root / "eval.jsonl").write_bytes(jsonl(rows))
        with self.assertRaisesRegex(AutoDLError, "最终测试需要使用基座或已训练并锁定的适配器"):
            self._controller(api, ssh).run()
        self.config["base_only"] = True
        with self.assertRaisesRegex(AutoDLError, "需要开发集选择后导出的 evaluation_plan.json"):
            self._controller(api, ssh).run()
        plan = {"split": "model_test", "evaluation_sha256": digest(rows), "record_count": len(rows),
                "settings": generation_settings(self.plan, 384)}
        path = self.root / "bundle" / "evaluation_plan.json"
        path.write_text(json.dumps(plan), encoding="utf-8")
        with self.assertRaisesRegex(AutoDLError, "缺少开发集模型锁定记录"):
            self._controller(api, ssh).run()
        self.assertEqual(api.calls, [])

    def test_failed_download_stops_instance_and_allows_local_verified_recovery(self):
        api = FakeAPI()
        controller = self._controller(api, FakeSSH(self.archive, transfer_failure=True))
        with self.assertRaisesRegex(AutoDLError, "模拟下载失败"):
            controller.run()
        with self.assertRaisesRegex(AutoDLError, "释放实例需要"):
            controller.release()
        self.assertEqual(controller.recover_archive(self.archive)["phase"], "completed")
        self.assertEqual(controller.release()["phase"], "released")

    def test_reconnect_monitors_the_existing_remote_process(self):
        api = FakeAPI()
        ssh = FakeSSH(self.archive, interrupt_once=True)
        with self.assertRaises(KeyboardInterrupt):
            self._controller(api, ssh).run()
        self.assertEqual([operation for operation, _ in api.calls], ["create"])
        self.assertEqual(self._controller(api, ssh).run()["phase"], "completed")
        self.assertEqual(ssh.uploads, 1)
        self.assertEqual(ssh.launches, 1)

    def test_failed_training_preserves_evidence_and_allows_releasing_instance(self):
        api = FakeAPI()
        (self.archive / "exit_code").write_text("1\n", encoding="ascii")
        controller = self._controller(api, FakeSSH(self.archive, exit_code=1))
        with self.assertRaisesRegex(AutoDLError, "状态 1 退出"):
            controller.run()
        state = controller.status()
        self.assertEqual(state["phase"], "failed")
        self.assertEqual(state["failed_archive"]["exit_code"], 1)
        self.assertIn("runner.log", state["failed_archive"]["sha256"])
        self.assertEqual(controller.release()["phase"], "released")

    def test_first_step_run_archives_partial_evidence_and_confirms_shutdown(self):
        raw = json.loads(self.config_path.read_text())
        self.config_path.write_text(json.dumps({**raw, "stop_after_first_step": True}))
        with self.assertRaisesRegex(AutoDLError, "仅适用于训练"):
            read_config(self.config_path)
        self.config_path.write_text(json.dumps({**raw, "base_only": False, "stop_after_first_step": True}))
        self.config = read_config(self.config_path)
        data = read_training_bundle(self.root / "bundle")
        prep = [{**row, "prompt_tokens": 2, "answer_tokens": 3, "input_tokens": 6, "masked_tokens": 2,
                 "truncated_tokens": 0, "supervised_tokens": 4, "status": "accepted"}
                for row in data["planned_inputs"]]
        by_id = {row["sample_id"]: row for row in prep}
        epoch, sample_ids = next(optimizer_windows(list(by_id), data["config"]))
        used = [{"sample_id": sample_id, "source_record_sha256": by_id[sample_id]["source_record_sha256"],
                 "supervised_tokens": 4, "optimizer_step": 1} for sample_id in sample_ids]
        tokens = sum(row["supervised_tokens"] for row in used)
        steps = [{"optimizer_step": 1, "epoch": epoch, "samples": used, "supervised_tokens": tokens,
                  "loss": 0.4, "learning_rate": 0.0001, "gradient_norm": 0.3}]
        output = self.archive / "output"
        (output / "predictions.jsonl").unlink()
        run = json.loads((output / "run.json").read_text())
        run.update(status="stopped", stop_reason="first_optimizer_step", mode="train", base_only=False, adapter_reloaded=False,
                   optimizer_steps=1, supervised_tokens=tokens, evaluation=None, lora_initialization_sha256="1" * 64,
                   final_adapter_weights_sha256="2" * 64, prompt_version=self.plan["prompt_version"],
                   traceable_runner=self.plan["traceable_runner"])
        (output / "run.json").write_text(json.dumps(run), encoding="utf-8")
        for name, rows in (("preprocessing", prep), ("steps", steps), ("consumption", used)):
            (output / f"{name}.jsonl").write_bytes(jsonl(rows))
        write_artifact_manifest(output)

        api = FakeAPI()
        ssh = FakeSSH(self.archive)
        controller = self._controller(api, ssh)
        state = controller.run()
        self.assertEqual(state["phase"], "first_step_stopped")
        self.assertEqual(state["first_step_archive"]["optimizer_steps"], 1)
        self.assertEqual(state["first_step_archive"]["supervised_tokens"], tokens)
        self.assertNotIn("archive", state)
        self.assertEqual(controller.status(live=True)["live_instance_status"], "shutdown")
        self.assertTrue(any("--stop-after-first-step" in script for script in ssh.commands))
        self.assertEqual(self._controller(api, ssh).run(), state)
        self.assertEqual([operation for operation, _ in api.calls], ["create", "power_off"])

        archived = controller.directory / "first-step-artifacts" / "output"
        (archived / "steps.jsonl").write_bytes(jsonl(steps * 2))
        write_artifact_manifest(archived)
        with self.assertRaisesRegex(AutoDLError, "首步训练证据未通过"):
            self._controller(api, ssh).run()

    def test_tampered_archive_cannot_release_instance(self):
        api = FakeAPI()
        controller = self._controller(api, FakeSSH(self.archive))
        controller.run()
        (controller.directory / "archive" / "runner.log").write_text("modified", encoding="utf-8")
        with self.assertRaisesRegex(AutoDLError, "本地归档与先前确认"):
            controller.release()
        self.assertEqual(api.row["status"], "shutdown")

    def test_request_uses_live_get_query_and_bare_authorization(self):
        class Opener:
            def open(self, request, timeout):
                assert request.get_method() == "GET"
                assert request.get_header("Authorization") == "test-secret"
                assert parse_qs(urlsplit(request.full_url).query) == {"instance_uuid": ["pro-0001"]}
                assert request.data is None
                return io.BytesIO(b'{"code":"Success","data":"running"}')

        self.assertEqual(AutoDLPro("test-secret", opener=Opener()).status("pro-0001"), "running")

        class FailedOpener:
            def open(self, request, timeout):
                raise URLError("request mentioned test-secret")

        with self.assertRaises(APIError) as failed:
            AutoDLPro("test-secret", opener=FailedOpener()).status("pro-0001")
        self.assertNotIn("test-secret", str(failed.exception))
        self.assertTrue(failed.exception.ambiguous)

    def test_known_inventory_rejection_remains_distinct_from_unknown_internal_error(self):
        class Opener:
            def __init__(self, message):
                self.message = message

            def open(self, request, timeout):
                return io.BytesIO(json.dumps({"code": "InternalError", "msg": self.message}).encode())

        for message, code, ambiguous in (
            ("当前算力规格暂无库存, 请修改配置或稍等再试", "GPUOutOfStock", False),
            ("其他服务问题", "InternalError", True),
        ):
            with self.subTest(code=code), self.assertRaises(APIError) as detail:
                AutoDLPro("test-secret", opener=Opener(message)).create(gpu_spec_uuid="4090D")
            self.assertEqual((detail.exception.code, detail.exception.ambiguous), (code, ambiguous))

    def test_shutdown_can_send_power_off_when_status_poll_errors(self):
        class StatusFailure(FakeAPI):
            def status(self, uuid):
                if self.row["status"] == "running":
                    raise APIError("status", "Unavailable", ambiguous=True)
                return super().status(uuid)

        api = StatusFailure()
        with self.assertRaisesRegex(AutoDLError, "Unavailable"):
            self._controller(api, FakeSSH(self.archive)).run()
        self.assertEqual([action for action, _ in api.calls], ["create", "power_off"])
        self.assertEqual(api.row["status"], "shutdown")
