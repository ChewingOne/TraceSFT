"""SQLite run state and content-addressed runtime data snapshots."""

import fcntl
import json
import os
import sqlite3
import tempfile
import uuid
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path

from thesis_system import attempt_history
from thesis_system.contracts import canonical_json, digest, parse_dataset


SCHEMA_VERSION = "grounded-qa/1"


def jsonl(records):
    return "".join(canonical_json(record) + "\n" for record in records).encode("utf-8")


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    dataset_id TEXT PRIMARY KEY,
                    role TEXT NOT NULL,
                    schema_version TEXT NOT NULL,
                    snapshot_hash TEXT NOT NULL,
                    record_count INTEGER NOT NULL,
                    splits TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    fingerprint TEXT UNIQUE NOT NULL,
                    dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id),
                    config TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('queued','running','completed','failed')),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    started_at TEXT,
                    finished_at TEXT,
                    error TEXT
                );
                CREATE TABLE IF NOT EXISTS run_items (
                    run_id TEXT NOT NULL REFERENCES runs(run_id),
                    sample_id TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending','running','completed','failed')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    result TEXT,
                    error TEXT,
                    PRIMARY KEY (run_id, sample_id)
                );
                CREATE TABLE IF NOT EXISTS run_predictions (
                    run_id TEXT NOT NULL,
                    sample_id TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    PRIMARY KEY (run_id, sample_id),
                    FOREIGN KEY (run_id, sample_id) REFERENCES run_items(run_id, sample_id)
                );
                CREATE TABLE IF NOT EXISTS dataset_lineage (
                    parent_id TEXT NOT NULL REFERENCES datasets(dataset_id),
                    child_id TEXT NOT NULL REFERENCES datasets(dataset_id),
                    PRIMARY KEY (parent_id, child_id),
                    CHECK (parent_id != child_id)
                );
                """
            )
            attempt_history.migrate(db)

    def _connect(self):
        db = sqlite3.connect(self.root / "state.sqlite3", timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @contextmanager
    def worker_lock(self):
        with (self.root / "worker.lock").open("a+b") as lock_file:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("已有 worker 正在处理此工作区。") from exc
            yield

    def register_bytes(self, data, role, *, parent_id=None):
        snapshot = self._stage_snapshot(data, role, parent_id=parent_id)
        with closing(self._connect()) as db, db:
            self._register_snapshot(db, snapshot, parent_id=parent_id)
        return self.get_dataset(snapshot["dataset_id"])

    def _stage_snapshot(self, data, role, *, parent_id=None):
        """Write file contents before a transaction makes the snapshot visible."""
        records = sorted(parse_dataset(data, role), key=lambda record: record["sample_id"])
        snapshot_hash = digest(records)
        dataset_id = "ds_" + digest([SCHEMA_VERSION, role, snapshot_hash])
        if parent_id is not None and self.get_dataset(parent_id)["role"] != role:
            raise ValueError("子快照与父快照的数据角色必须一致。")
        path = self.root / "snapshots" / f"{dataset_id}.jsonl"
        content = jsonl(records)
        if not path.exists() or path.read_bytes() != content:
            atomic_write(path, content)
        return {
            "dataset_id": dataset_id,
            "role": role,
            "schema_version": SCHEMA_VERSION,
            "snapshot_hash": snapshot_hash,
            "record_count": len(records),
            "splits": canonical_json(dict(Counter(record["split"] for record in records))),
        }

    @staticmethod
    def _register_snapshot(db, snapshot, *, parent_id=None):
        db.execute(
            """
            INSERT OR IGNORE INTO datasets
                (dataset_id, role, schema_version, snapshot_hash, record_count, splits)
            VALUES (:dataset_id, :role, :schema_version, :snapshot_hash, :record_count, :splits)
            """,
            snapshot,
        )
        dataset_id = snapshot["dataset_id"]
        if parent_id is not None and parent_id != dataset_id:
            db.execute("INSERT OR IGNORE INTO dataset_lineage VALUES (?, ?)", (parent_id, dataset_id))

    def get_dataset(self, dataset_id):
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)).fetchone()
        if row is None:
            raise ValueError(f"数据版本不存在：{dataset_id}")
        result = _decode(row, "splits")
        with closing(self._connect()) as db:
            parents = db.execute("SELECT parent_id FROM dataset_lineage WHERE child_id = ? ORDER BY parent_id", (dataset_id,))
            result["parents"] = [parent["parent_id"] for parent in parents]
        return result

    def list_datasets(self):
        with closing(self._connect()) as db:
            rows = db.execute("SELECT * FROM datasets ORDER BY created_at, dataset_id").fetchall()
        return [_decode(row, "splits") for row in rows]

    def read_records(self, dataset_id):
        dataset = self.get_dataset(dataset_id)
        path = self.root / "snapshots" / f"{dataset_id}.jsonl"
        records = parse_dataset(path.read_bytes(), dataset["role"])
        if digest(records) != dataset["snapshot_hash"]:
            raise ValueError(f"数据快照校验失败：{dataset_id}")
        return records

    def create_run(self, dataset_id, config, *, prediction_source=None):
        from thesis_system.remote_execution import lock_config

        dataset = self.get_dataset(dataset_id)
        if dataset["role"] != "eval_input":
            raise ValueError("评测任务需要 eval_input 数据版本。")
        records = self.read_records(dataset_id)
        config = lock_config(config, records, prediction_source)
        if prediction_source is not None:
            config["prediction_run_id"] = prediction_source["run_id"]
            config["prediction_prompt_version"] = prediction_source["config"]["prompt_version"]
        records = [record for record in records if record["split"] == config["split"]]
        if not records:
            raise ValueError("所选切分没有可评测样本。")
        fingerprint = digest([dataset_id, config])
        run_id = "run_" + uuid.uuid4().hex
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO runs (run_id, fingerprint, dataset_id, config, status) "
                "VALUES (?, ?, ?, ?, 'queued')",
                (run_id, fingerprint, dataset_id, canonical_json(config)),
            )
            saved = db.execute("SELECT run_id FROM runs WHERE fingerprint = ?", (fingerprint,)).fetchone()
            if saved["run_id"] == run_id:
                db.executemany(
                    "INSERT INTO run_items (run_id, sample_id, input_hash) VALUES (?, ?, ?)",
                    ((run_id, record["sample_id"], digest(record)) for record in records),
                )
                if prediction_source is not None:
                    copied = db.execute(
                        """
                        INSERT INTO run_predictions (run_id, sample_id, prediction)
                        SELECT target.run_id, target.sample_id, predictions.prediction
                        FROM run_items AS target
                        JOIN run_items AS source ON source.sample_id = target.sample_id AND source.input_hash = target.input_hash
                        JOIN run_predictions AS predictions ON predictions.run_id = source.run_id AND predictions.sample_id = source.sample_id
                        WHERE target.run_id = ? AND source.run_id = ?
                        """,
                        (run_id, prediction_source["run_id"]),
                    )
                    if copied.rowcount != len(records):
                        raise ValueError("源运行缺少一部分已绑定输入的回答，无法复评。")
        return self.get_run(saved["run_id"])

    def create_replay(self, run_id, judge_mode, *, judge_backend="local", judge_model=None):
        run = self.get_run(run_id)
        source = run["config"]
        if run["status"] not in {"completed", "failed"} or source["provider"] != "mlx-smoke":
            raise ValueError("复评需要一项已结束的本地模型运行。")
        config = {key: source[key] for key in ("provider", "split", "max_tokens")}
        config.update(judge_mode=judge_mode, judge_backend=judge_backend, judge_model=judge_model)
        return self.create_run(run["dataset_id"], config, prediction_source=run)

    _RUN_QUERY = """
        SELECT runs.*, COUNT(run_items.sample_id) AS total,
            SUM(CASE WHEN run_items.status = 'completed' THEN 1 ELSE 0 END) AS completed,
            SUM(CASE WHEN run_items.status = 'failed' THEN 1 ELSE 0 END) AS failed
        FROM runs LEFT JOIN run_items USING (run_id)
    """

    def get_run(self, run_id):
        with closing(self._connect()) as db:
            row = db.execute(self._RUN_QUERY + " WHERE run_id = ? GROUP BY run_id", (run_id,)).fetchone()
        if row is None:
            raise ValueError(f"任务不存在：{run_id}")
        return _decode(row, "config")

    def list_runs(self):
        with closing(self._connect()) as db:
            rows = db.execute(self._RUN_QUERY + " GROUP BY run_id ORDER BY created_at, run_id").fetchall()
        return [_decode(row, "config") for row in rows]

    def list_items(self, run_id):
        with closing(self._connect()) as db:
            return self._items(db, run_id)

    def list_attempts(self, run_id, sample_id=None):
        """Read checkpoint events and count older attempts whose details were never stored."""
        with closing(self._connect()) as db, db:
            db.execute("BEGIN")
            return attempt_history.read(db, run_id, sample_id)

    def read_run_with_items(self, run_id):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN")
            run = db.execute(self._RUN_QUERY + " WHERE run_id = ? GROUP BY run_id", (run_id,)).fetchone()
            if run is None:
                raise ValueError(f"任务不存在：{run_id}")
            return _decode(run, "config"), self._items(db, run_id)

    @staticmethod
    def _items(db, run_id):
        rows = db.execute(
            "SELECT * FROM run_items WHERE run_id = ? ORDER BY sample_id", (run_id,)
        ).fetchall()
        return [_decode(row, "result") for row in rows]

    def resume_run(self, run_id):
        config = self.get_run(run_id)["config"]
        if "judge_archive" in config and "verification" not in config:
            raise ValueError("该任务来自冻结的裁判归档；可另行提交复评。")
        with self.worker_lock(), closing(self._connect()) as db, db:
            cursor = db.execute(
                "UPDATE runs SET status = 'queued', finished_at = NULL, error = NULL "
                "WHERE run_id = ? AND status IN ('failed', 'running')",
                (run_id,),
            )
            if cursor.rowcount:
                attempt_history.interrupt_open(db, run_id, "resume")
                db.execute(
                    "UPDATE run_items SET status = 'pending', error = NULL "
                    "WHERE run_id = ? AND status IN ('failed', 'running')",
                    (run_id,),
                )
        return self.get_run(run_id)

    def claim_run(self, *, include_verification=False, include_remote_judges=False):
        with closing(self._connect()) as db, db:
            row = db.execute(
                """
                UPDATE runs SET status = 'running', started_at = CURRENT_TIMESTAMP
                WHERE run_id = (
                    SELECT run_id FROM runs WHERE status = 'queued'
                    AND (? OR json_type(config, '$.verification') IS NULL)
                    AND (? OR IFNULL(json_extract(config, '$.judge_backend'), 'local') != 'deepseek')
                    ORDER BY created_at, run_id LIMIT 1
                ) RETURNING run_id
                """,
                (include_verification, include_remote_judges),
            ).fetchone()
        return self.get_run(row["run_id"]) if row is not None else None

    def start_item(self, run_id, sample_id):
        with closing(self._connect()) as db, db:
            row = db.execute(
                "UPDATE run_items SET status = 'running', attempts = attempts + 1 "
                "WHERE run_id = ? AND sample_id = ? AND status = 'pending' RETURNING attempts",
                (run_id, sample_id),
            ).fetchone()
            if row is None:
                raise RuntimeError(f"无法领取样本：{sample_id}")
            attempt_history.start(db, run_id, sample_id, row["attempts"])

    def read_prediction(self, run_id, sample_id):
        with closing(self._connect()) as db:
            row = db.execute("SELECT prediction FROM run_predictions WHERE run_id = ? AND sample_id = ?", (run_id, sample_id)).fetchone()
        return json.loads(row["prediction"]) if row is not None else None

    def save_prediction(self, run_id, sample_id, prediction):
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO run_predictions (run_id, sample_id, prediction) VALUES (?, ?, ?)",
                (run_id, sample_id, canonical_json(prediction)),
            )
            attempt_history.save_answer(db, run_id, sample_id, prediction)

    def finish_item(self, run_id, sample_id, *, result=None, error=None):
        with closing(self._connect()) as db, db:
            cursor = db.execute(
                "UPDATE run_items SET status = ?, result = ?, error = ? "
                "WHERE run_id = ? AND sample_id = ? AND status = 'running'",
                ("failed" if error is not None else "completed",
                 canonical_json(result) if result is not None else None, error, run_id, sample_id),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(f"无法提交样本：{sample_id}")
            attempt_history.finish(db, run_id, sample_id, result, error)

    def finish_run(self, run_id, *, error=None):
        with closing(self._connect()) as db, db:
            cursor = db.execute(
                """
                UPDATE runs SET status = CASE WHEN ? IS NOT NULL OR EXISTS (
                    SELECT 1 FROM run_items WHERE run_id = ? AND status != 'completed'
                ) THEN 'failed' ELSE 'completed' END,
                finished_at = CURRENT_TIMESTAMP, error = ? WHERE run_id = ? AND status = 'running'
                """,
                (error, run_id, error, run_id),
            )
            if cursor.rowcount:
                attempt_history.interrupt_open(db, run_id, "run_finished", error)
        return self.get_run(run_id)


def _decode(row, key):
    data = dict(row)
    if data[key] is not None:
        data[key] = json.loads(data[key])
    return data
