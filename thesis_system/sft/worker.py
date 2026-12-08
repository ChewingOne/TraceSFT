"""Run registered SFT experiment jobs independently of the workbench and AI assistant."""

import json
import logging
import math
import os
import shlex
import tempfile
import time
from collections import Counter
from pathlib import Path
from sqlite3 import Error as SQLiteError
from statistics import median
from threading import Event, Thread

from thesis_system.cloud.controller import Controller, read_config
from thesis_system.cloud.provider import AutoDLError
from thesis_system.engine import sft_compare
from thesis_system.engine.contracts import digest
from thesis_system.sft import data as sft_data
from thesis_system.sft import operations, training
from thesis_system.sft import repair as sft_repair
from thesis_system.storage.store import atomic_write


TELEMETRY_SECONDS = 30
STALL_SECONDS = 300
RUNNER_STAGES = {"preparing", "optimizing", "post_training", "generating"}
LOG = logging.getLogger(__name__)


def _read_telemetry(text):
    """Extract only typed operational metrics from a bounded slice of the runner log."""
    rows = []
    metrics = {}
    for index, line in enumerate(text.splitlines()):
        if index < 2 and line.startswith("stage=") and line[6:] in RUNNER_STAGES:
            metrics["runner_stage"] = line[6:]
        elif index < 2 and line.startswith("gpu="):
            fields = [item.strip() for item in line[4:].split(",")]
            if len(fields) == 3 and all(field.isdecimal() for field in fields):
                used, total, utilization = map(int, fields)
                if 0 <= used <= total <= 512_000 and 0 <= utilization <= 100:
                    metrics.update(gpu_used_mib=used, gpu_total_mib=total, gpu_utilization_percent=utilization)
        elif line.startswith("{"):
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if not isinstance(row, dict) or type(row.get("optimizer_step")) is not int:
                continue
            if row["optimizer_step"] < 1:
                continue
            loss, elapsed = row.get("loss"), row.get("elapsed_seconds")
            if (not all(type(value) in (int, float) and -1e12 <= value <= 1e12 for value in (loss, elapsed))
                    or elapsed <= 0):
                continue
            rows.append({
                "optimizer_step": row["optimizer_step"],
                "loss": loss,
                "step_elapsed_seconds": elapsed,
            })
    return sorted(rows, key=lambda row: row["optimizer_step"]), metrics


class MonitoringController(Controller):
    """Add best-effort progress observations to the established AutoDL controller."""

    def __init__(self, config, *, report, previous=None, planned_steps=None, **options):
        super().__init__(config, **options)
        self._report = report
        self._telemetry = {}
        self._planned_steps = planned_steps
        self._last_sample = None
        previous = previous or {}
        for key in ("optimizer_step", "last_step_at"):
            if type(previous.get(key)) is int:
                self._telemetry[key] = previous[key]

    def _save(self, phase=None, **updates):
        super()._save(phase, **updates)
        self._publish(self.state["phase"])

    def _publish(self, phase):
        now = int(self.clock())
        evidence = {key: self.state[key] for key in (
            "instance_uuid", "gpu_spec", "shutdown_status", "estimated_compute_cny",
        ) if key in self.state}
        snapshot = self.state.get("snapshot", {})
        evidence.update({key: snapshot[key] for key in ("gpu_alias", "compute_cny_per_hour") if key in snapshot})
        if self._planned_steps is not None:
            evidence["planned_optimizer_steps"] = self._planned_steps
        alerts = []
        if deadline := self.state.get("stop_by"):
            remaining = max(deadline - now, 0)
            evidence.update(budget_deadline=deadline, remaining_seconds=remaining)
            if (phase in {"booting", "powering_on", "verified", "bootstrapping", "training", "collecting"}
                    and remaining <= 300):
                alerts.append("budget_near_limit")
        if phase == "training":
            if self._telemetry.get("telemetry_status") == "unavailable":
                alerts.append("telemetry_unavailable")
            last = self._telemetry.get("last_step_at")
            elapsed = self._telemetry.get("recent_step_seconds", 0)
            runner_stage = self._telemetry.get("runner_stage")
            if self._planned_steps is not None and runner_stage not in {"post_training", "generating"}:
                if last is not None and now - last >= max(STALL_SECONDS, 3 * elapsed):
                    alerts.append("no_recent_optimizer_step")
                elif last is None and self.state.get("requested_at", now) <= now - STALL_SECONDS:
                    alerts.append("awaiting_first_optimizer_step")
        if phase == "shutdown_unconfirmed":
            alerts.append("shutdown_unconfirmed")
        try:
            self._report({"phase": phase, "observed_at": now, **evidence, **self._telemetry, "alerts": alerts})
        except (OSError, SQLiteError):
            # The paid-resource journal has already been committed. A temporary
            # progress-write failure must leave the controller managing its lease.
            pass

    def _remote_status(self, ssh):
        status = super()._remote_status(ssh)
        now = int(self.clock())
        if (status != "running" or self._remaining() <= 1
                or (self._last_sample is not None and now - self._last_sample < TELEMETRY_SECONDS)):
            return status
        self._last_sample = now
        cloud = shlex.quote(self.cloud_path)
        script = (
            f"cd {cloud} || exit 1\n"
            "stage=preparing\n"
            "if [ -f output/predictions.jsonl ]; then stage=generating\n"
            "elif [ -f output/consumption.jsonl ]; then stage=post_training\n"
            "elif [ -f output/steps.jsonl ]; then stage=optimizing; fi\n"
            'printf "stage=%s\\n" "$stage"\n'
            "gpu=$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu "
            "--format=csv,noheader,nounits 2>/dev/null) || gpu=\n"
            'printf "gpu=%s\\n" "$gpu"\n'
            'if [ -f runner.log ]; then tail -c 49152 runner.log; fi\n'
        )
        try:
            sample = ssh.command(script, "采集训练进度", timeout=min(6, self._remaining()))
        except AutoDLError:
            self._telemetry["telemetry_status"] = "unavailable"
        else:
            rows, gpu = _read_telemetry(sample)
            self._telemetry.update(gpu, telemetry_status="ok", telemetry_observed_at=now)
            previous = self._telemetry.get("optimizer_step", 0)
            if rows and rows[-1]["optimizer_step"] >= previous:
                current = rows[-1]
                if current["optimizer_step"] > previous:
                    self._telemetry["last_step_at"] = now
                self._telemetry.update(current)
                typical = median(row["step_elapsed_seconds"] for row in rows[-10:])
                self._telemetry["recent_step_seconds"] = typical
                if len(rows) >= 3 and self._planned_steps is not None:
                    self._telemetry["eta_seconds"] = round(max(0, self._planned_steps - current["optimizer_step"]) * typical)
        self._publish("training")
        return status


class JobFailure(RuntimeError):
    def __init__(self, message, result=None):
        super().__init__(message)
        self.result = result


def _failure_text(exc):
    text = str(exc)
    for name in ("AUTODL_TOKEN", "DEEPSEEK_API_KEY", "SFT_ASSISTANT_API_KEY", "OPENAI_API_KEY"):
        if value := os.environ.get(name):
            text = text.replace(value, "[已隐藏]")
    return f"{type(exc).__name__}: {text}"[:1600]


def _write_result(directory, kind, data, *, immutable=False):
    path = directory / f"{kind}.json"
    operations.write_json(path, data, immutable=immutable)
    return {"kind": kind, "path": str(path.resolve())}


def _activation(payload):
    path = payload.get("activation_path")
    return operations.read_json(path) if path else None


def _score(store, protocol, directory, bundle, archive, payload):
    options = {"activation": _activation(payload)}
    if activation_record := payload.get("activation_path"):
        options["activation_record"] = Path(activation_record)
    result = operations.score_saved_archive(store, protocol, bundle, archive, **options)
    return {key: result[key] for key in ("report_id", "split", "metrics")} | {
        "bundle": str(Path(bundle).resolve()), "archive": str(Path(archive).resolve()),
        "artifacts": [_write_result(directory, "score", result)],
    }


def _sealed_bundle(directory, controller, state):
    """Save the exact locked cloud inputs in the layout consumed by later jobs."""
    locked = controller.directory / "locked-input"
    source = locked / "bundle"
    plan = training.read_training_bundle(source)["plan"]
    inputs = locked / "evaluation.jsonl"
    target = directory / "bundle"
    if (plan["bundle_sha256"] != state["bundle_sha256"]
            or training.sha256_file(inputs) != state["evaluation_input_sha256"]):
        raise ValueError("AutoDL 已锁定的实际输入校验失败。")
    expected_plan = state["evaluation_plan"]
    if training.read_json(source / "evaluation_plan.json") != expected_plan:
        raise ValueError("AutoDL 已锁定的评测计划发生变化。")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=directory) as name:
            staging = Path(name)
            for file in (*plan["files"], "training_plan.json", "evaluation_plan.json"):
                atomic_write(staging / file, (source / file).read_bytes())
            atomic_write(staging / "evaluation.jsonl", inputs.read_bytes())
            staging.replace(target)
    if (training.read_training_bundle(target)["plan"]["bundle_sha256"] != state["bundle_sha256"]
            or training.read_json(target / "evaluation_plan.json") != expected_plan
            or training.sha256_file(target / "evaluation.jsonl") != state["evaluation_input_sha256"]):
        raise ValueError("任务关联的实际输入副本校验失败。")
    return target


def _prepare_controller(store, job, protocol, report, factory):
    payload = job["payload"]
    config = read_config(payload["config_path"])
    if digest(config) != payload["config_sha256"]:
        raise ValueError("AutoDL 配置已偏离排队时锁定的内容。")
    data = training.read_training_bundle(Path(config["bundle_dir"]))
    plan = data["plan"]
    if plan["bundle_sha256"] != payload["bundle_sha256"]:
        raise ValueError("AutoDL 训练包已偏离排队时锁定的内容。")
    steps = None
    if not config["base_only"] and config["adapter_run"] is None:
        steps = 1 if config.get("stop_after_first_step") else training.optimizer_steps(data["config"], plan["record_count"])
    controller = factory(config, report=report, previous=job.get("progress"), planned_steps=steps)
    checked = controller.check()
    evaluation_plan = checked.get("evaluation_plan") or {}
    expected_protocol = protocol["protocol_id"]
    if (evaluation_plan.get("protocol_id") != expected_protocol or config["split"] != job["split"]
            or checked.get("bundle_sha256") != payload["bundle_sha256"]
            or config["base_only"] != (job["group"] == "base")):
        raise ValueError("AutoDL 任务与登记的训练包、冻结协议或切分不符。")
    if config["split"] == "model_test":
        selection = operations.verify_activation(store, expected_protocol, _activation(payload),
                                              activation_record=payload.get("activation_path"))
        if selection["activation_id"] != evaluation_plan.get("activation_id"):
            raise ValueError("AutoDL 最终测试计划与开发集模型锁定记录不符。")
    return controller


def _autodl_job(store, job, protocol, directory, report, factory):
    controller = _prepare_controller(store, job, protocol, report, factory)
    try:
        state = controller.run()
    except (OSError, ValueError, RuntimeError) as exc:
        result = {}
        try:
            state = controller.status()
        except (OSError, AutoDLError):
            state = {}
        for key in ("instance_uuid", "phase", "shutdown_status", "estimated_compute_cny"):
            if key in state:
                result[key] = state[key]
        raise JobFailure(_failure_text(exc), result) from exc
    result = {key: state[key] for key in (
        "instance_uuid", "phase", "shutdown_status", "estimated_compute_cny", "observed_open_window_seconds",
    ) if key in state}
    phase = state["phase"]
    if phase not in {"completed", "first_step_stopped"} or state.get("shutdown_status") != "confirmed":
        raise JobFailure("AutoDL 任务没有归档完成且关机确认的记录。", result)
    archive = controller.archive_dir.resolve()
    kind = "first_step" if phase == "first_step_stopped" else "archive"
    result.update(archive=str(archive), artifacts=[{"kind": kind, "path": str(archive)}])
    result.update(state.get("first_step_archive" if kind == "first_step" else "archive") or {})
    try:
        bundle = _sealed_bundle(directory, controller, state)
        result["bundle"] = str(bundle.resolve())
        if kind == "archive" and job["payload"].get("auto_score"):
            report({"phase": "scoring", "observed_at": int(time.time()), "instance_uuid": result["instance_uuid"],
                    "shutdown_status": "confirmed", "optimizer_step": result.get("optimizer_steps")})
            score = _score(store, protocol, directory, bundle, archive, job["payload"])
            result["artifacts"].extend(score.pop("artifacts"))
            result.update(score)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        raise JobFailure(_failure_text(exc), result) from exc
    return result


def _comparison_job(store, protocol, job, directory):
    payload = job["payload"]
    reports = {group: operations.read_json(path) for group, path in payload["reports"].items()}
    if any(row.get("protocol_id") != protocol["protocol_id"] or row.get("split") != job["split"] for row in reports.values()):
        raise ValueError("归档评分与当前实验的冻结协议或切分不一致。")
    publications = payload.get("publications")
    if job["action"] == "select":
        training_evidence = operations.comparison_training_evidence(store, protocol, reports, publications=publications)
        value = sft_compare.select_models(reports, protocol, training_evidence)
        result = {key: value[key] for key in (
            "activation_id", "selection_status", "selected_group", "tied_groups", "primary_target", "report_ids",
        )}
        result["artifacts"] = [_write_result(directory, "selection", value, immutable=True)]
        return result
    activation = _activation(payload)
    if job["split"] == "model_test":
        operations.verify_activation(store, protocol["protocol_id"], activation,
                                  activation_record=payload.get("activation_path"))
    value = sft_compare.compare_reports(reports, activation=activation)
    value["training_evidence"] = operations.comparison_training_evidence(
        store, protocol, reports, selection=activation if job["split"] == "model_test" else None,
        publications=publications,
    )
    return {key: value[key] for key in ("pair_count", "group_metrics", "diagnosis_minus_general_quality")} | {
        "artifacts": [_write_result(directory, "comparison", value)],
    }


def _bundle_job(store, protocol, job, directory):
    payload = job["payload"]
    target = directory / "bundle"
    config_path = Path(payload["config_path"]) if payload.get("config_path") else None
    activation_path = Path(payload["activation_path"]) if payload.get("activation_path") else None
    activation = _activation(payload)
    options = {"activation_record": activation_path} if activation_path else {}
    if not target.exists():
        operations.export_protocol_bundle(
            store, protocol, target, split=job["split"], dataset_id=payload.get("dataset_id"),
            config=config_path, activation=activation, **options,
        )
    data = training.read_training_bundle(target)
    plan = data["plan"]
    eval_plan = training.read_json(target / "evaluation_plan.json")
    frozen = operations._frozen_eval(store, protocol, job["split"])
    generation = protocol["generation"]
    expected = {
        "protocol_id": protocol["protocol_id"], "split": job["split"], "record_count": len(frozen),
        "evaluation_sha256": digest(frozen), "settings": generation,
    }
    dataset_id = payload.get("dataset_id") or protocol["datasets"]["train"]["dataset_id"]
    overrides = training.read_json(config_path) if config_path else {}
    expected_dtype = "bfloat16" if data["config"]["bf16"] else "float32"
    if (plan["dataset_id"] != dataset_id or plan["snapshot_sha256"] != store.get_dataset(dataset_id)["snapshot_hash"]
            or plan["base_model"] != generation["base_model"] or plan["template"] != generation["template"]
            or expected_dtype != generation["compute_dtype"]
            or any(data["config"].get(key) != value for key, value in overrides.items())
            or any(eval_plan.get(key) != value for key, value in expected.items())
            or training.read_jsonl(target / "evaluation.jsonl") != frozen):
        raise ValueError("已生成的训练包与排队时锁定的实验输入不一致。")
    if job["split"] == "model_test":
        selection = operations.verify_activation(store, protocol["protocol_id"], activation, **options)
        if eval_plan.get("activation_id") != selection["activation_id"]:
            raise ValueError("已生成的最终测试包与锁定记录不一致。")
    path = str(target.resolve())
    return {
        "bundle": path, "bundle_sha256": plan["bundle_sha256"], "dataset_id": dataset_id,
        "record_count": plan["record_count"], "evaluation_records": len(frozen), "split": job["split"],
        "artifacts": [{"kind": "bundle", "path": path}],
    }


def _assistant_review(service, job):
    payload = job["payload"]
    modes = {
        "score": ("results", "解释评分结果、覆盖率和主要误差。"),
        "select": ("results", "解释开发集模型选择结果和证据边界。"),
        "compare": ("results", "解释配对差异、可能退化和结论限制。"),
        "diagnose": ("diagnosis", "归纳错误分布和可复查的训练数据证据。"),
        "plan_repair": ("repair", "解释审核预算、候选原因和建议优先复核项。"),
        "publish_repair": ("repair", "解释发布结果和可复查的修复证据。"),
    }
    alert = payload.get("source_alert")
    if alert is not None:
        question = {
            "budget_near_limit": "开机预算接近上限。解释当前进度、剩余时间及应留意的归档条件。",
            "no_recent_optimizer_step": "一段时间内未观察到新的优化器更新。解释可能原因及可安全核对的证据。",
            "awaiting_first_optimizer_step": "尚未观察到首次优化器更新。根据阶段与预算解释目前进度。",
            "telemetry_unavailable": "无法读取最新训练指标。区分已知进程状态、失去的观测以及安全的核对方式。",
            "shutdown_unconfirmed": "尚未确认 GPU 关机。说明现有状态与后续核对方式。",
        }.get(alert, "解释当前监测告警及可核对的证据。")
        mode = "status"
    elif payload["source_status"] == "failed":
        mode, question = "status", "解释任务失败的已知依据和合理的下一步。"
    else:
        mode, question = modes.get(payload["source_action"], ("status", "总结任务已完成的步骤与证据。"))
    question = f"实验任务 {payload['source_job_id']}。{question}"
    entry = service.ask(job["experiment_id"], question, mode=mode, job_id=job["job_id"])
    return {"assistant_mode": mode, "assistant_review_id": entry["message_id"]}


def execute_experiment_job(service, job, *, controller_factory=MonitoringController):
    """Execute one previously admitted job, with its authoritative protocol and artifacts."""
    service.verify_job_inputs(job)
    experiment = service.get_experiment(job["experiment_id"])
    protocol_id = experiment["protocol_id"]
    store = service.store
    protocol = sft_data.load_protocol(store, protocol_id)
    directory = service.job_dir(job["job_id"])
    directory.mkdir(parents=True, exist_ok=True)
    action, payload = job["action"], job["payload"]
    if action == "autodl":
        return _autodl_job(store, job, protocol, directory, lambda progress: service.update_progress(job["job_id"], progress),
                           controller_factory)
    service.update_progress(job["job_id"], {"phase": action, "observed_at": int(time.time())})
    if action == "bundle":
        return _bundle_job(store, protocol, job, directory)
    if action == "score":
        return _score(store, protocol, directory, payload["bundle"], payload["archive"], payload)
    if action == "diagnose":
        value = sft_repair.diagnose_training(store, protocol_id=protocol_id, report=payload["report"], bundle=payload["bundle"],
                                             archive=operations._archive_root(payload["archive"]), top_k=payload.get("top_k", 8))
        return {
            "diagnosis_id": value["diagnosis_id"], "consumed_records": len(value["usage"]),
            "findings": dict(Counter(row["status"] for row in value["findings"])),
            "artifacts": [_write_result(directory, "diagnosis", value)],
        }
    if action == "plan_repair":
        value = sft_repair.plan_training_repair(store, protocol_id=protocol_id, diagnosis=payload["diagnosis"],
                                                strategy=payload["strategy"], budget=payload["budget"])
        result = {key: value[key] for key in ("repair_id", "strategy", "budget", "reviewed_count", "outcomes")}
        return {**result, "proposed_patches": len(value["patches"]), "artifacts": [_write_result(directory, "repair_plan", value)]}
    if action == "publish_repair":
        value = sft_repair.publish_training_repair(store, protocol_id=protocol_id, plan=payload["plan"], review=payload.get("review"))
        return {**{key: data for key, data in value.items() if key != "patches"},
                "artifacts": [_write_result(directory, "publication", value)]}
    if action in {"select", "compare"}:
        return _comparison_job(store, protocol, job, directory)
    if action == "assistant_review":
        return _assistant_review(service, job)
    raise ValueError(f"未知实验任务类型 {action!r}。")


def _worker_step(service, experiment_id, controller_factory, *, assistant_only=None):
    filters = {} if assistant_only is None else {"assistant_only": assistant_only}
    job = service.claim_job(experiment_id=experiment_id, **filters)
    if job is None:
        return None
    job_id = job["job_id"]
    try:
        result = execute_experiment_job(service, job, controller_factory=controller_factory)
    except JobFailure as exc:
        return service.finish_job(job_id, status="failed", result=exc.result, error=str(exc))
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError, SQLiteError) as exc:
        return service.finish_job(job_id, status="failed", error=_failure_text(exc))
    return service.finish_job(job_id, status="completed", result=result)


def _poll_jobs(service, experiment_id, controller_factory, poll_seconds, stop, *, assistant_only):
    while not stop.is_set():
        try:
            finished = _worker_step(service, experiment_id, controller_factory, assistant_only=assistant_only)
        except (OSError, SQLiteError):
            if not assistant_only:
                raise
            LOG.warning("实验助手任务的本地状态暂不可用，稍后重试。")
            finished = None
        if finished is None:
            stop.wait(poll_seconds)


def run_experiment_worker(service, *, once=False, poll_seconds=5, experiment_id=None, controller_factory=MonitoringController):
    """Resume operational jobs and run optional advisory calls on an independent thread."""
    if type(poll_seconds) not in (int, float) or not math.isfinite(poll_seconds) or not 0 < poll_seconds <= 60:
        raise ValueError("工作进程轮询间隔必须为 0 到 60 秒之间的有限正数。")
    with service.worker_lock():
        if once:
            finished = _worker_step(service, experiment_id, controller_factory)
            return [] if finished is None else [finished]

        stop = Event()
        args = (service, experiment_id, controller_factory, poll_seconds, stop)
        advisor = Thread(name="sft-assistant-advisor", target=_poll_jobs, args=args, kwargs={"assistant_only": True})
        advisor.start()
        try:
            _poll_jobs(*args, assistant_only=False)
        finally:
            stop.set()
            # Retain the workspace lease while a requested provider call settles.
            advisor.join()
