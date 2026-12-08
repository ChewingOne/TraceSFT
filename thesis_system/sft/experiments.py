"""Persistent experiments and the typed queue used by the workbench and worker."""

from __future__ import annotations

import fcntl
import json
import re
from collections import Counter
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from thesis_system.cloud.controller import Controller, read_config
from thesis_system.engine.contracts import canonical_json, digest
from thesis_system.engine.sft_compare import GROUPS
from thesis_system.sft import data as sft_data
from thesis_system.sft import training


SPLITS = {"feedback": "dev", "model_test": "test"}
ARTIFACT_KINDS = {
    "bundle", "archive", "first_step", "score", "diagnosis", "repair_plan", "publication", "selection", "comparison",
}
REPAIR_GROUPS = GROUPS[2:]
ASSISTANT_MODES = {"auto", "plan", "status", "results", "diagnosis", "repair"}
ADVISORY_ALERTS = {
    "budget_near_limit", "telemetry_unavailable", "no_recent_optimizer_step",
    "awaiting_first_optimizer_step", "shutdown_unconfirmed",
}
JOB_ID = re.compile(r"sfxj_[0-9a-f]{64}")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sft_experiment (
    experiment_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    objective TEXT NOT NULL,
    protocol_id TEXT,
    auto_assistant INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sft_experiment_job (
    job_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES sft_experiment(experiment_id),
    action TEXT NOT NULL,
    model_group TEXT,
    split TEXT,
    payload TEXT NOT NULL,
    remote_key TEXT UNIQUE,
    status TEXT NOT NULL CHECK (status IN ('queued','running','completed','failed')),
    progress TEXT NOT NULL,
    result TEXT,
    error TEXT,
    attempt INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sft_experiment_queue ON sft_experiment_job(status, created_at);
CREATE INDEX IF NOT EXISTS sft_experiment_job_parent ON sft_experiment_job(experiment_id);
CREATE TABLE IF NOT EXISTS sft_experiment_event (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL REFERENCES sft_experiment(experiment_id),
    job_id TEXT REFERENCES sft_experiment_job(job_id),
    type TEXT NOT NULL,
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sft_experiment_event_parent ON sft_experiment_event(experiment_id, event_id);
CREATE TABLE IF NOT EXISTS sft_experiment_artifact (
    artifact_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES sft_experiment(experiment_id),
    job_id TEXT NOT NULL REFERENCES sft_experiment_job(job_id),
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    summary TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sft_experiment_artifact_parent ON sft_experiment_artifact(experiment_id);
CREATE TABLE IF NOT EXISTS sft_experiment_message (
    message_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES sft_experiment(experiment_id),
    job_id TEXT UNIQUE REFERENCES sft_experiment_job(job_id),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS sft_experiment_message_parent ON sft_experiment_message(experiment_id);
"""


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _row(row, *json_fields):
    if row is None:
        return None
    result = dict(row)
    for key in json_fields:
        if result[key] is not None:
            result[key] = json.loads(result[key])
    return result


def _job(row):
    job = _row(row, "payload", "progress", "result")
    if job:
        job["group"] = job.pop("model_group")
    return job


def _text(value, field, length):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= length:
        raise ValueError(f"{field}须为 1 至 {length} 字的文本。")
    return value.strip()


def _path(value, label, *, directory=False):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"请选择{label}。")
    path = Path(value).expanduser().resolve()
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"{label}不存在：{path}")
    return path


def _fingerprint_path(path):
    path = Path(path)
    if path.is_file():
        return training.sha256_file(path)
    for name in ("artifact_manifest.json", "output/artifact_manifest.json"):
        if (path / name).is_file():
            return training.sha256_file(path / name)
    if (path / "training_plan.json").is_file():
        return digest({name: training.sha256_file(path / name) for name in
                       ("training_plan.json", "evaluation_plan.json", "evaluation.jsonl")})
    raise ValueError(f"归档缺少可校验的散列清单：{path}")


def _summary(kind, path):
    path = Path(path)
    if kind == "bundle":
        plan = training.read_training_bundle(path)["plan"]
        return {key: plan[key] for key in ("bundle_sha256", "dataset_id", "record_count", "base_model")}
    if path.is_dir():
        run = path / "output" / "run.json" if (path / "output" / "run.json").is_file() else path / "run.json"
        data = training.read_json(run)
        return {key: data[key] for key in (
            "run_id", "status", "mode", "dataset_id", "base_model", "optimizer_steps", "supervised_tokens",
        ) if key in data}
    data = training.read_json(path)
    fields = {
        "score": ("report_id", "split", "metrics"),
        "diagnosis": ("diagnosis_id", "score_report_id", "top_k", "limitations"),
        "repair_plan": ("repair_id", "strategy", "budget", "reviewed_count", "eligible_count", "outcomes"),
        "publication": ("publication_id", "strategy", "budget", "reviewed_count", "patch_count", "outcome", "child_dataset_id"),
        "selection": ("activation_id", "source_split", "selected_group", "selection_status", "eligible_order", "tied_groups"),
        "comparison": ("split", "report_ids", "pair_count", "group_metrics", "diagnosis_minus_general_quality",
                       "numeric_transitions", "target_transitions"),
        "archive": ("run_id", "status", "optimizer_steps", "supervised_tokens"),
        "first_step": ("run_id", "status", "optimizer_steps", "supervised_tokens"),
    }
    result = {key: data[key] for key in fields[kind] if key in data}
    if kind == "diagnosis":
        findings = data.get("findings", [])
        result["counts"] = dict(Counter(row["status"] for row in findings))
        result["findings"] = [
            {key: row[key] for key in ("sample_id", "status", "target_errors") if key in row}
            | {"candidates": [{key: candidate[key] for key in ("sample_id", "record_sha256", "score") if key in candidate}
                              for candidate in row.get("candidates", [])[:4]]}
            for row in findings[:12]
        ]
        result["usage"] = len(data.get("usage", []))
    if kind == "repair_plan":
        result["reviews"] = [
            {key: row[key] for key in ("sample_id", "status", "supporting_dev_samples", "matching_target_errors") if key in row}
            for row in data.get("reviews", [])[:12]
        ]
    return result


class ExperimentService:
    def __init__(self, store):
        self.store = store
        self.root = store.root / "sft" / "experiments"
        with closing(store._connect()) as db:
            db.executescript(_SCHEMA)

    def _event(self, db, experiment_id, kind, detail, job_id=None):
        db.execute("INSERT INTO sft_experiment_event(experiment_id,job_id,type,detail,created_at) VALUES (?,?,?,?,?)",
                   (experiment_id, job_id, kind, canonical_json(detail), _now()))

    def _require_experiment(self, db, experiment_id):
        record = _row(db.execute("SELECT * FROM sft_experiment WHERE experiment_id=?", (experiment_id,)).fetchone())
        if record is None:
            raise ValueError(f"SFT 实验不存在：{experiment_id}")
        record["auto_assistant"] = bool(record["auto_assistant"])
        return record

    def create_experiment(self, title, objective, protocol_id=None, *, auto_assistant=False):
        title = _text(title, "实验名称", 120)
        objective = _text(objective, "实验目标", 5000)
        if type(auto_assistant) is not bool:
            raise ValueError("自动 AI 摘要须为布尔值。")
        if protocol_id is not None:
            sft_data.load_protocol(self.store, protocol_id)
        experiment_id = "sfx_" + uuid4().hex
        with closing(self.store._connect()) as db, db:
            db.execute("INSERT INTO sft_experiment VALUES (?,?,?,?,?,?)",
                       (experiment_id, title, objective, protocol_id, auto_assistant, _now()))
            self._event(db, experiment_id, "created", {"protocol_id": protocol_id})
        return self.get_experiment(experiment_id)

    def bind_protocol(self, experiment_id, protocol_id):
        sft_data.load_protocol(self.store, protocol_id)
        with closing(self.store._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            experiment = self._require_experiment(db, experiment_id)
            if experiment["protocol_id"] is None:
                db.execute("UPDATE sft_experiment SET protocol_id=? WHERE experiment_id=?", (protocol_id, experiment_id))
                self._event(db, experiment_id, "protocol_bound", {"protocol_id": protocol_id})
            elif experiment["protocol_id"] != protocol_id:
                raise ValueError("实验已绑定冻结协议。采用新协议时请登记新实验。")
        return self.get_experiment(experiment_id)

    def set_auto_assistant(self, experiment_id, enabled):
        if type(enabled) is not bool:
            raise ValueError("自动 AI 摘要须为布尔值。")
        with closing(self.store._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            experiment = self._require_experiment(db, experiment_id)
            if experiment["auto_assistant"] != enabled:
                db.execute("UPDATE sft_experiment SET auto_assistant=? WHERE experiment_id=?", (enabled, experiment_id))
                self._event(db, experiment_id, "assistant_setting", {"enabled": enabled})
        return self.get_experiment(experiment_id)

    def list_experiments(self):
        with closing(self.store._connect()) as db:
            rows = db.execute("""
                SELECT e.*, (SELECT COUNT(*) FROM sft_experiment_job j WHERE j.experiment_id=e.experiment_id) job_count
                FROM sft_experiment e ORDER BY e.created_at DESC
            """).fetchall()
        return [dict(row) for row in rows]

    def get_experiment(self, experiment_id):
        with closing(self.store._connect()) as db:
            db.execute("BEGIN")
            experiment = self._require_experiment(db, experiment_id)
            jobs = [_job(row) for row in db.execute(
                "SELECT * FROM sft_experiment_job WHERE experiment_id=? ORDER BY created_at,job_id", (experiment_id,)
            )]
            artifacts = [_row(row, "summary") for row in db.execute(
                """SELECT a.*,j.model_group AS 'group',j.split FROM sft_experiment_artifact a
                   JOIN sft_experiment_job j USING(job_id) WHERE a.experiment_id=? ORDER BY a.created_at,a.artifact_id""",
                (experiment_id,),
            )]
            events = [_row(row, "detail") for row in db.execute(
                "SELECT * FROM sft_experiment_event WHERE experiment_id=? ORDER BY event_id", (experiment_id,)
            )]
            messages = [{**json.loads(row["content"]), "message_id": row["message_id"], "created_at": row["created_at"],
                         "job_id": row["job_id"]} for row in db.execute(
                "SELECT * FROM sft_experiment_message WHERE experiment_id=? ORDER BY created_at,message_id", (experiment_id,)
            )]
        return {
            **experiment, "status": self._status(experiment, jobs),
            "jobs": jobs, "artifacts": artifacts, "events": events, "assistant_messages": messages,
        }

    @staticmethod
    def _status(experiment, jobs):
        operational = [job for job in jobs if job["action"] != "assistant_review"]
        for status in ("running", "queued"):
            if any(job["status"] == status for job in operational):
                return status
        if operational:
            return operational[-1]["status"]
        return "ready" if experiment["protocol_id"] else "draft"

    def _protocol(self, experiment):
        if experiment["protocol_id"] is None:
            raise ValueError("请先为实验绑定冻结评测协议。")
        return sft_data.load_protocol(self.store, experiment["protocol_id"])

    @staticmethod
    def _group_split(group, split):
        if group not in GROUPS or split not in SPLITS:
            raise ValueError("请选择有效的模型组和开发集或最终测试集。")

    @staticmethod
    def _latest(experiment, kind, *, group=None, split=None, strategy=None):
        for item in reversed(experiment["artifacts"]):
            if (item["kind"] == kind and (group is None or item["group"] == group)
                    and (split is None or item["split"] == split)
                    and (strategy is None or item["summary"].get("strategy") == strategy)):
                if _fingerprint_path(item["path"]) != item["sha256"]:
                    raise ValueError(f"归档内容已变更：{item['artifact_id']}")
                return item
        target = f"（{group or strategy}）" if group or strategy else ""
        raise ValueError(f"实验还缺少 {kind} 归档{target}。")

    def _validate_bundle(self, experiment, protocol, group, split, plan):
        parent = protocol["datasets"]["train"]["dataset_id"]
        if split == "model_test":
            from thesis_system.sft.operations import verify_activation

            selection = self._latest(experiment, "selection")
            path = Path(selection["path"])
            locked = verify_activation(self.store, protocol["protocol_id"], training.read_json(path), activation_record=path)
            if (group == "base" and plan["dataset_id"] != parent) or (
                group != "base" and locked["models"][group]["bundle_sha256"] != plan["bundle_sha256"]
            ):
                raise ValueError("最终测试训练包与本实验锁定的模型组不符。")
            return selection
        if group in REPAIR_GROUPS:
            parent = self._latest(experiment, "publication", strategy=group)["summary"]["child_dataset_id"]
        if plan["dataset_id"] != parent:
            raise ValueError("训练包的数据快照与所选模型组不符。")
        return None

    def _selected_score(self, experiment, group, selection):
        locked = training.read_json(Path(selection["path"]))
        report_id = locked["report_ids"][group]
        for item in reversed(experiment["artifacts"]):
            if item["kind"] == "score" and item["group"] == group and item["summary"].get("report_id") == report_id:
                if _fingerprint_path(item["path"]) != item["sha256"]:
                    raise ValueError(f"开发集评分归档已变更：{item['artifact_id']}")
                return item
        raise ValueError("实验缺少锁定模型的开发集评分归档。")

    def queue_autodl(self, experiment_id, group, config_path, *, auto_score=True):
        experiment = self.get_experiment(experiment_id)
        protocol = self._protocol(experiment)
        path = _path(config_path, "AutoDL 任务配置")
        config = read_config(path)
        split = config["split"]
        self._group_split(group, split)
        if type(auto_score) is not bool:
            raise ValueError("自动评分须为布尔值。")
        if (group == "base") != config["base_only"] or (config["adapter_run"] and split != "model_test"):
            raise ValueError("AutoDL 的基座或适配器模式与实验模型组不符。")
        bundle, plan, _, source, evaluation = Controller(config)._inputs()
        frozen_data = protocol["datasets"][SPLITS[split]]
        if (evaluation is None or evaluation.get("protocol_id") != protocol["protocol_id"]
                or evaluation["evaluation_sha256"] != frozen_data["snapshot_hash"]
                or evaluation["settings"] != protocol["generation"]):
            raise ValueError("AutoDL 必须使用该实验冻结协议导出的评测包。")
        selection = self._validate_bundle(experiment, protocol, group, split, plan)
        payload = {
            "config_path": str(path), "config_sha256": digest(config), "bundle_sha256": plan["bundle_sha256"],
            "auto_score": auto_score and not config.get("stop_after_first_step", False),
            "task_id": config["task_id"], "budget": {
                key: config[key] for key in ("max_hourly_cny", "max_total_cny", "max_open_minutes")
            },
        }
        if selection:
            locked = training.read_json(Path(selection["path"]))
            if evaluation.get("activation_id") != locked["activation_id"] or (
                group != "base" and source["artifact_manifest_sha256"] != locked["models"][group]["training_manifest_sha256"]
            ):
                raise ValueError("最终测试适配器与所选模型组的开发集锁定记录不符。")
            payload["activation_path"] = selection["path"]
        paths = [path, bundle / "evaluation_plan.json", Path(config["evaluation_inputs"])]
        if selection:
            paths.append(Path(selection["path"]))
        return self._queue(experiment_id, "autodl", group, split, payload, paths,
                           remote_key=digest([config["state_dir"], config["task_id"]]))

    def queue_autodl_config(self, experiment_id, group, split, options, *, auto_score=True):
        from thesis_system.sft.operations import write_json

        self._group_split(group, split)
        if not isinstance(options, dict):
            raise ValueError("AutoDL 配置须为 JSON 对象。")
        experiment = self.get_experiment(experiment_id)
        bundle = self._latest(experiment, "bundle", group=group, split=split)
        config = dict(options)
        for name in ("state_dir", "ssh_identity_file", "bootstrap_script"):
            if name in config and isinstance(config[name], str) and config[name].strip():
                config[name] = str(Path(config[name]).expanduser().resolve())
        config.setdefault("state_dir", str(self.root / "autodl"))
        config.update(bundle_dir=bundle["path"], evaluation_inputs=str(Path(bundle["path"]) / "evaluation.jsonl"),
                      split=split, base_only=group == "base", adapter_run=None)
        if split == "model_test" and group != "base":
            score = self._selected_score(experiment, group, self._latest(experiment, "selection"))
            source_job = next(job for job in experiment["jobs"] if job["job_id"] == score["job_id"])
            archive = Path(source_job["result"]["archive"])
            config["adapter_run"] = str(archive / "output" if (archive / "output" / "run.json").is_file() else archive)
        protocol = self._protocol(experiment)
        config["max_new_tokens"] = protocol["generation"]["max_new_tokens"]
        identity = digest([experiment_id, group, split, config])
        config.setdefault("task_id", "sft-" + identity[:24])
        configuration = self.root / "autodl-configs" / (digest(config) + ".json")
        write_json(configuration, config, immutable=True)
        return self.queue_autodl(experiment_id, group, configuration, auto_score=auto_score)

    def queue_stage(self, experiment_id, action, *, group=None, split="feedback", options=None):
        experiment = self.get_experiment(experiment_id)
        protocol = self._protocol(experiment)
        options = {} if options is None else options
        if not isinstance(options, dict):
            raise ValueError("任务选项须为 JSON 对象。")
        paths = []
        if action == "bundle":
            from thesis_system.sft.operations import write_json

            self._group_split(group, split)
            parent = protocol["datasets"]["train"]["dataset_id"]
            overrides = options.get("overrides")
            if overrides is not None and not isinstance(overrides, dict):
                raise ValueError("训练选项覆盖值须为 JSON 对象。")
            payload = {}
            if split == "model_test":
                selection = self._latest(experiment, "selection")
                score = self._selected_score(experiment, group, selection)
                report = training.read_json(Path(score["path"]))
                parent = report["archive"]["training"]["dataset_id"]
                payload["activation_path"] = selection["path"]
                paths.extend([Path(selection["path"]), Path(score["path"])])
                if overrides is None:
                    source_job = next(job for job in experiment["jobs"] if job["job_id"] == score["job_id"])
                    base = training.read_json(Path(source_job["result"]["bundle"]) / "train.json")
                    keys = training.INTEGER_OPTIONS.keys() | training.NUMBER_OPTIONS.keys() | {"bf16", "lr_scheduler_type"}
                    overrides = {key: base[key] for key in keys}
            elif group in REPAIR_GROUPS:
                publication = self._latest(experiment, "publication", strategy=group)
                parent = publication["summary"]["child_dataset_id"]
                paths.append(Path(publication["path"]))
            payload["dataset_id"] = parent
            if overrides is not None:
                config_path = self.root / "training-configs" / (digest(overrides) + ".json")
                write_json(config_path, overrides, immutable=True)
                payload["config_path"] = str(config_path)
                paths.append(config_path)
        elif action == "score":
            self._group_split(group, split)
            bundle = _path(options.get("bundle_path"), "冻结训练包", directory=True)
            archive = _path(options.get("archive_path"), "运行归档", directory=True)
            plan = training.read_training_bundle(bundle)["plan"]
            selection = self._validate_bundle(experiment, protocol, group, split, plan)
            root = archive / "output" if (archive / "output" / "run.json").is_file() else archive
            info = training.read_json(root / "run.json")
            if (group == "base") != (info.get("base_only") is True) or (info.get("evaluation") or {}).get("split") != split:
                raise ValueError("归档的模型类型或评测切分与任务不一致。")
            paths = [bundle / "training_plan.json", archive]
            if (bundle / "evaluation_plan.json").is_file():
                paths.append(bundle / "evaluation_plan.json")
            payload = {"bundle": str(bundle), "archive": str(archive)}
            if selection:
                locked = training.read_json(Path(selection["path"]))
                if group != "base" and info.get("training_source", {}).get("artifact_manifest_sha256") != (
                    locked["models"][group]["training_manifest_sha256"]
                ):
                    raise ValueError("最终测试归档与所选模型组的适配器不符。")
                payload["activation_path"] = selection["path"]
                paths.append(Path(selection["path"]))
        elif action == "diagnose":
            group, split = "original", "feedback"
            score = self._latest(experiment, "score", group=group, split=split)
            result = next(job["result"] for job in experiment["jobs"] if job["job_id"] == score["job_id"])
            top_k = options.get("top_k", 8)
            if type(top_k) is not int or not 1 <= top_k <= 100:
                raise ValueError("检索条数须在 1 到 100 之间。")
            payload = {"bundle": result["bundle"], "archive": result["archive"], "report": score["path"], "top_k": top_k}
            paths = [Path(score["path"]), Path(result["archive"]), Path(result["bundle"]) / "training_plan.json"]
        elif action in {"plan_repair", "publish_repair"}:
            group, split = options.get("strategy"), "feedback"
            if group not in REPAIR_GROUPS:
                raise ValueError("请选择常规质检或诊断优先修复。")
            if action == "plan_repair":
                diagnosis = self._latest(experiment, "diagnosis")
                budget = options.get("budget", 5)
                if type(budget) is not int or not 1 <= budget <= 5000:
                    raise ValueError("审核预算须在 1 到 5000 之间。")
                payload = {"strategy": group, "budget": budget, "diagnosis": diagnosis["path"]}
                paths = [Path(diagnosis["path"])]
            else:
                plan = self._latest(experiment, "repair_plan", strategy=group)
                payload = {"plan": plan["path"], "strategy": group}
                paths = [Path(plan["path"])]
                if options.get("review_path"):
                    review = _path(options["review_path"], "人工复核文件")
                    payload["review"] = str(review)
                    paths.append(review)
        elif action in {"select", "compare"} and split in SPLITS:
            if action == "select" and split != "feedback":
                raise ValueError("模型锁定仅使用开发集。")
            reports = {name: self._latest(experiment, "score", group=name, split=split)["path"] for name in GROUPS}
            payload = {"reports": reports}
            paths = list(map(Path, reports.values()))
            group = None
            if split == "model_test":
                selection = self._latest(experiment, "selection")
                payload["activation_path"] = selection["path"]
                paths.append(Path(selection["path"]))
            else:
                payload["publications"] = {
                    strategy: self._latest(experiment, "publication", strategy=strategy)["summary"]["publication_id"]
                    for strategy in REPAIR_GROUPS
                }
        else:
            raise ValueError("未知实验任务或无效数据切分。")
        return self._queue(experiment_id, action, group, split, payload, paths)

    def _queue(self, experiment_id, action, group, split, payload, paths=(), *, remote_key=None):
        payload = {**payload, "input_fingerprints": {str(path): _fingerprint_path(path) for path in paths}}
        with closing(self.store._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._require_experiment(db, experiment_id)
            return self._insert_job(db, experiment_id, action, group, split, payload, remote_key=remote_key)

    def _insert_job(self, db, experiment_id, action, group, split, payload, *, remote_key=None):
        job_id = "sfxj_" + digest([experiment_id, action, group, split, payload])
        if action == "select" and db.execute("""
            SELECT job_id FROM sft_experiment_job WHERE experiment_id=? AND action='select'
                AND status IN ('queued','running','completed') AND job_id<>? LIMIT 1
        """, (experiment_id, job_id)).fetchone():
            raise ValueError("该实验已有模型锁定任务。改变模型组时请登记新实验。")
        if remote_key:
            stored = db.execute("SELECT job_id FROM sft_experiment_job WHERE remote_key=?", (remote_key,)).fetchone()
            if stored is not None and stored["job_id"] != job_id:
                raise ValueError("该 AutoDL 任务已经登记。继续使用原任务或为新的运行配置任务 ID。")
        now = _now()
        inserted = db.execute(
            """INSERT OR IGNORE INTO sft_experiment_job
               (job_id,experiment_id,action,model_group,split,payload,remote_key,status,progress,created_at,updated_at)
               VALUES (?,?,?,?,?,?,?,'queued','{}',?,?)""",
            (job_id, experiment_id, action, group, split, canonical_json(payload), remote_key, now, now),
        )
        if inserted.rowcount:
            self._event(db, experiment_id, "job_queued", {"action": action, "group": group, "split": split}, job_id)
        return _job(db.execute("SELECT * FROM sft_experiment_job WHERE job_id=?", (job_id,)).fetchone())

    def job_dir(self, job_id):
        if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
            raise ValueError("实验任务标识无效。")
        path = self.root / "jobs" / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    @contextmanager
    def worker_lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("此工作区已有 SFT 实验 worker。") from exc
            yield

    def claim_job(self, experiment_id=None, *, assistant_only=None):
        with closing(self.store._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""
                SELECT * FROM sft_experiment_job
                WHERE status IN ('running','queued') AND (? IS NULL OR experiment_id=?)
                    AND (? IS NULL OR (action='assistant_review')=?)
                ORDER BY CASE WHEN status='running' THEN 0 ELSE 1 END, created_at,job_id LIMIT 1
            """, (experiment_id, experiment_id, assistant_only, assistant_only)).fetchone()
            if row is None:
                return None
            job_id = row["job_id"]
            db.execute("UPDATE sft_experiment_job SET status='running',attempt=attempt+1,updated_at=? WHERE job_id=?",
                       (_now(), job_id))
            self._event(db, row["experiment_id"], "job_resumed" if row["status"] == "running" else "job_started",
                        {"action": row["action"], "attempt": row["attempt"] + 1}, job_id)
            return _job(db.execute("SELECT * FROM sft_experiment_job WHERE job_id=?", (job_id,)).fetchone())

    @staticmethod
    def verify_job_inputs(job):
        for path, sha256 in job["payload"].get("input_fingerprints", {}).items():
            if _fingerprint_path(path) != sha256:
                raise ValueError(f"任务输入归档已变更：{path}")

    def update_progress(self, job_id, progress):
        with closing(self.store._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            job = _job(db.execute("SELECT * FROM sft_experiment_job WHERE job_id=?", (job_id,)).fetchone())
            if not job or job["status"] != "running":
                raise ValueError("进度只能登记在执行中的实验任务。")
            before = job["progress"]
            merged = {**before, **progress}
            db.execute("UPDATE sft_experiment_job SET progress=?,updated_at=? WHERE job_id=?",
                       (canonical_json(merged), _now(), job_id))
            changed = {key: merged[key] for key in ("phase", "alerts") if key in merged and before.get(key) != merged[key]}
            if changed:
                self._event(db, job["experiment_id"], "job_progress", changed, job_id)
            new_alerts = (set(merged.get("alerts", [])) - set(before.get("alerts", []))) & ADVISORY_ALERTS
            if new_alerts and job["action"] == "autodl" and self._require_experiment(db, job["experiment_id"])["auto_assistant"]:
                for alert in sorted(new_alerts):
                    self._insert_job(db, job["experiment_id"], "assistant_review", job["group"], job["split"], {
                        "source_job_id": job_id, "source_attempt": job["attempt"], "source_action": job["action"],
                        "source_status": "running", "source_alert": alert,
                    })

    def finish_job(self, job_id, *, status, result=None, error=None):
        if status not in {"completed", "failed"}:
            raise ValueError("实验任务的终态须为 completed 或 failed。")
        artifacts = []
        for item in (result or {}).get("artifacts", []):
            kind, path = item["kind"], str(Path(item["path"]).resolve())
            if kind not in ARTIFACT_KINDS:
                raise ValueError(f"未知实验产物类型：{kind}")
            sha256 = _fingerprint_path(path)
            artifacts.append((kind, path, sha256, _summary(kind, path)))
        with closing(self.store._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            job = _job(db.execute("SELECT * FROM sft_experiment_job WHERE job_id=?", (job_id,)).fetchone())
            if not job or job["status"] != "running":
                raise ValueError("只能结束正在执行的实验任务。")
            experiment_id = job["experiment_id"]
            db.execute("UPDATE sft_experiment_job SET status=?,result=?,error=?,updated_at=? WHERE job_id=?",
                       (status, canonical_json(result) if result is not None else None, error, _now(), job_id))
            for kind, path, sha256, summary in artifacts:
                artifact_id = "sfxa_" + digest([job_id, kind, sha256])
                db.execute("INSERT OR IGNORE INTO sft_experiment_artifact VALUES (?,?,?,?,?,?,?,?)",
                           (artifact_id, experiment_id, job_id, kind, path, sha256, canonical_json(summary), _now()))
            self._event(db, experiment_id, "job_" + status,
                        {"action": job["action"], "artifacts": [item[0] for item in artifacts], "error": error}, job_id)
            if job["action"] != "assistant_review" and self._require_experiment(db, experiment_id)["auto_assistant"]:
                source_action = "score" if status == "completed" and any(item[0] == "score" for item in artifacts) else job["action"]
                self._insert_job(db, experiment_id, "assistant_review", job["group"], job["split"],
                                 {"source_job_id": job_id, "source_attempt": job["attempt"], "source_action": source_action,
                                  "source_status": status})
            return _job(db.execute("SELECT * FROM sft_experiment_job WHERE job_id=?", (job_id,)).fetchone())

    def retry_job(self, job_id):
        with closing(self.store._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            job = _job(db.execute("SELECT * FROM sft_experiment_job WHERE job_id=?", (job_id,)).fetchone())
            if not job or job["status"] != "failed" or job["action"] == "autodl":
                raise ValueError("此入口仅重试失败的本地实验任务。新的 GPU 运行需要登记新的 AutoDL 任务。")
            db.execute("UPDATE sft_experiment_job SET status='queued',progress='{}',error=NULL,result=NULL,updated_at=? WHERE job_id=?",
                       (_now(), job_id))
            self._event(db, job["experiment_id"], "job_requeued", {"action": job["action"]}, job_id)
            return _job(db.execute("SELECT * FROM sft_experiment_job WHERE job_id=?", (job_id,)).fetchone())

    def ask(self, experiment_id, question, *, mode="auto", provider=None, job_id=None):
        from thesis_system.sft.assistant import ask_assistant

        question = _text(question, "问题", 4000)
        if mode not in ASSISTANT_MODES:
            raise ValueError("未知实验助手模式。")
        experiment = self.get_experiment(experiment_id)
        source_job_id = None
        if job_id:
            job = next((row for row in experiment["jobs"] if row["job_id"] == job_id
                        and row["action"] == "assistant_review"), None)
            if job is None:
                raise ValueError("自动助手任务与实验不匹配。")
            source_job_id = job["payload"]["source_job_id"]
            saved = next((row for row in experiment["assistant_messages"] if row["job_id"] == job_id), None)
            if saved:
                return saved
        if mode == "auto":
            if experiment["status"] == "draft":
                mode = "plan"
            elif experiment["status"] in {"running", "queued"}:
                mode = "status"
            elif experiment["artifacts"]:
                mode = {"diagnosis": "diagnosis", "repair_plan": "repair", "publication": "repair",
                        "score": "results", "comparison": "results", "selection": "results"}.get(
                            experiment["artifacts"][-1]["kind"], "status")
            else:
                mode = "status"
        evidence = self._assistant_evidence(experiment, source_job_id, mode=mode)
        answer = ask_assistant(question, mode=mode, evidence=evidence, provider=provider)
        message_id, now = "sfxm_" + uuid4().hex, _now()
        with closing(self.store._connect()) as db, db:
            db.execute("INSERT INTO sft_experiment_message VALUES (?,?,?,?,?)",
                       (message_id, experiment_id, job_id, canonical_json(answer), now))
            self._event(db, experiment_id, "assistant_response", {"message_id": message_id, "mode": mode}, job_id)
        return {**answer, "message_id": message_id, "created_at": now, "job_id": job_id}

    def _assistant_evidence(self, experiment, source_job_id=None, mode=None):
        experiment_id = experiment["experiment_id"]
        dev_only = mode in {"plan", "diagnosis", "repair"}
        job_priority = {
            "diagnosis": {"diagnose": 0, "score": 1, "autodl": 2, "plan_repair": 3, "publish_repair": 4},
            "repair": {"plan_repair": 0, "publish_repair": 1, "diagnose": 2, "score": 3, "autodl": 4},
            "results": {"compare": 0, "select": 1, "score": 2, "publish_repair": 3, "diagnose": 4, "autodl": 5},
            "plan": {"select": 0, "score": 1, "diagnose": 2, "publish_repair": 3, "autodl": 4},
        }.get(mode, {})
        artifact_priority = {
            "diagnosis": {"diagnosis": 0, "score": 1, "archive": 2, "first_step": 2, "repair_plan": 3, "publication": 4, "selection": 5},
            "repair": {"repair_plan": 0, "publication": 1, "diagnosis": 2, "score": 3, "archive": 4, "first_step": 4, "selection": 5},
            "results": {"comparison": 0, "selection": 1, "score": 2, "publication": 3, "diagnosis": 4, "archive": 5, "first_step": 5},
            "plan": {"selection": 0, "score": 1, "diagnosis": 2, "publication": 3, "archive": 4, "first_step": 4},
        }.get(mode, {})
        evidence = [{"id": experiment_id, "kind": "experiment", "data": {
            "experiment_id": experiment_id, "title": experiment["title"], "goal": experiment["objective"],
            "status": experiment["status"], "protocol_id": experiment["protocol_id"],
        }}]
        if experiment["protocol_id"]:
            protocol = self._protocol(experiment)
            evidence.append({"id": protocol["protocol_id"], "kind": "protocol", "data": {
                key: protocol[key] for key in ("protocol_id", "scenario", "primary_target", "target_errors",
                                               "max_non_target_drop", "datasets", "judge", "generation")
            }})
        relevant = [
            row for row in experiment["jobs"]
            if row["action"] != "assistant_review" and not (dev_only and row["split"] == "model_test")
        ]
        source = [row for row in relevant if row["job_id"] == source_job_id]
        others = [row for row in reversed(relevant) if row["job_id"] != source_job_id]
        if job_priority:
            others.sort(key=lambda row: job_priority.get(row["action"], 99))
        recent = others[:11]
        for job in source + recent:
            progress = job["progress"]
            result = job["result"] or {}
            data = {
                "task_id": job["payload"].get("task_id"), "group": job["group"], "split": job["split"],
                "status": job["status"], "action": job["action"], "budget": job["payload"].get("budget"),
                "phase": result.get("phase", progress.get("phase")),
                "completed_steps": result.get("optimizer_steps", progress.get("optimizer_step")),
                "total_steps": progress.get("planned_optimizer_steps"), "heartbeat_at": progress.get("observed_at"),
                "eta_seconds": progress.get("eta_seconds"), "loss": progress.get("loss"),
                "shutdown_status": result.get("shutdown_status", progress.get("shutdown_status")),
                "estimated_compute_cny": result.get("estimated_compute_cny", progress.get("estimated_compute_cny")),
                "supervised_tokens": result.get("supervised_tokens", progress.get("supervised_tokens")),
                "error": job["error"], "alerts": progress.get("alerts"), "stop_by": progress.get("budget_deadline"),
            }
            evidence.append({"id": job["job_id"], "kind": "job", "data": {key: value for key, value in data.items() if value is not None}})
        artifacts = [
            row for row in reversed(experiment["artifacts"])
            if row["kind"] != "bundle" and not (dev_only and row["split"] == "model_test")
        ]
        artifacts.sort(key=lambda row: (row["job_id"] != source_job_id, artifact_priority.get(row["kind"], 99)))
        for artifact in artifacts[:14]:
            kind = {"archive": "training", "first_step": "training", "repair_plan": "repair"}.get(
                artifact["kind"], artifact["kind"])
            evidence.append({"id": artifact["artifact_id"], "kind": kind,
                             "data": {**artifact["summary"], "group": artifact["group"], "split": artifact["split"]}})
        for event in experiment["events"][-2:]:
            evidence.append({"id": f"event:{event['event_id']}", "kind": "event", "data": {
                "event_id": event["event_id"], "kind": event["type"], "at": event["created_at"],
                **{key: part for key, part in event["detail"].items() if key in {"action", "phase"}},
            }})
        return evidence
