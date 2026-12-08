"""Append-only history of execution checkpoints observed by the store."""

import json
from collections import Counter

from thesis_system.contracts import canonical_json


def migrate(db):
    if db.execute("PRAGMA user_version").fetchone()[0] >= 1:
        return
    with db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("PRAGMA user_version").fetchone()[0] >= 1:
            return
        db.execute(
            """
            CREATE TABLE run_attempt_events (
                event_id INTEGER PRIMARY KEY,
                run_id TEXT NOT NULL,
                sample_id TEXT NOT NULL,
                attempt INTEGER NOT NULL CHECK (attempt > 0),
                kind TEXT NOT NULL CHECK (kind IN (
                    'started', 'answer_available', 'answer_saved', 'completed', 'failed', 'interrupted'
                )),
                details TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                FOREIGN KEY (run_id, sample_id) REFERENCES run_items(run_id, sample_id),
                UNIQUE (run_id, sample_id, attempt, kind)
            )
            """
        )
        db.execute(
            "CREATE UNIQUE INDEX run_attempt_single_end ON run_attempt_events (run_id, sample_id, attempt) "
            "WHERE kind IN ('completed', 'failed', 'interrupted')"
        )
        db.execute("PRAGMA user_version = 1")


def start(db, run_id, sample_id, attempt):
    row = db.execute(
        """
        SELECT config, EXISTS (
            SELECT 1 FROM run_predictions WHERE run_id = runs.run_id AND sample_id = ?
        ) AS has_answer FROM runs WHERE run_id = ?
        """,
        (sample_id, run_id),
    ).fetchone()
    config = json.loads(row["config"])
    events = [("started", {
        "provider": config.get("provider"), "judge_mode": config.get("judge_mode"),
        "derived_verification": "verification" in config,
    })]
    if row["has_answer"]:
        # This establishes what was archived when the attempt started, even if it is then interrupted.
        source = config.get("prediction_run_id")
        events.append(("answer_available", {"source_run_id": source} if source else {}))
    db.executemany(
        "INSERT INTO run_attempt_events (run_id, sample_id, attempt, kind, details) VALUES (?, ?, ?, ?, ?)",
        ((run_id, sample_id, attempt, kind, canonical_json(details)) for kind, details in events),
    )


def _record_current(db, run_id, sample_id, kind, details):
    db.execute(
        """
        INSERT INTO run_attempt_events (run_id, sample_id, attempt, kind, details)
        SELECT items.run_id, items.sample_id, items.attempts, ?, ?
        FROM run_items AS items JOIN run_attempt_events AS events
            ON events.run_id = items.run_id AND events.sample_id = items.sample_id
            AND events.attempt = items.attempts AND events.kind = 'started'
        WHERE items.run_id = ? AND items.sample_id = ? AND (? != 'answer_saved' OR items.status = 'running')
        """,
        (kind, canonical_json(details), run_id, sample_id, kind),
    )


def save_answer(db, run_id, sample_id, prediction):
    prediction = prediction if isinstance(prediction, dict) else {}
    _record_current(db, run_id, sample_id, "answer_saved", {
        "metrics": {key: value for key, value in prediction.items() if key != "response"},
    })


def finish(db, run_id, sample_id, result, error):
    result = result if isinstance(result, dict) else {}
    details = {"error": error} if error is not None else {}
    verdict = result.get("verdict")
    if isinstance(verdict, dict):
        details["verdict"] = {key: verdict[key] for key in ("status", "method") if key in verdict}
    if isinstance(verification := result.get("verification"), dict):
        details["verification"] = {key: verification[key] for key in ("stage_id", "reason") if key in verification}
    elif "judge_raw" in result or "judge_metrics" in result:
        metrics = result.get("judge_metrics")
        details["judge"] = {"status": "recorded", "metrics": metrics if isinstance(metrics, dict) else {}}
        if isinstance(raw := result.get("judge_raw"), str):
            details["judge"]["raw"] = raw
    elif error is None and isinstance(verdict, dict) and verdict.get("method") == "rules":
        details["judge"] = {"status": "not_invoked", "metrics": {}}
    _record_current(db, run_id, sample_id, "failed" if error is not None else "completed", details)


def interrupt_open(db, run_id, reason, error=None):
    details = {"reason": reason, "error": error}
    db.execute(
        """
        INSERT INTO run_attempt_events (run_id, sample_id, attempt, kind, details)
        SELECT items.run_id, items.sample_id, items.attempts, 'interrupted', ?
        FROM run_items AS items JOIN run_attempt_events AS started
            ON started.run_id = items.run_id AND started.sample_id = items.sample_id
            AND started.attempt = items.attempts AND started.kind = 'started'
        WHERE items.run_id = ? AND items.status = 'running' AND NOT EXISTS (
            SELECT 1 FROM run_attempt_events AS ended
            WHERE ended.run_id = items.run_id AND ended.sample_id = items.sample_id AND ended.attempt = items.attempts
                AND ended.kind IN ('completed', 'failed', 'interrupted')
        )
        """,
        (canonical_json(details), run_id),
    )


def _call(status, known_calls, metrics=None):
    return {"status": status, "known_calls": known_calls, "metrics": metrics or {}}


def _summarize_attempt(sample_id, attempt, events):
    by_kind = {event["kind"]: event for event in events}
    start_event = by_kind["started"]
    last = events[-1]
    ended = last["kind"] in {"failed", "completed", "interrupted"}
    config = start_event["details"]
    answer, generation = {"status": "unrecorded"}, _call("unknown", None)
    if saved := by_kind.get("answer_saved"):
        answer = {"status": "saved"}
        generation = _call("recorded", 1, saved["details"]["metrics"])
    elif available := by_kind.get("answer_available"):
        answer = {"status": "available", **available["details"]}
        generation = _call("reused", 0)
    if config["derived_verification"] or config["provider"] in {"rules", "fixture-defect"}:
        generation = _call("not_applicable", 0)
    judge = _call("unknown", None)
    if config["derived_verification"] or config["judge_mode"] != "hybrid":
        judge = _call("not_applicable", 0)
    elif recorded := last["details"].get("judge"):
        judge = _call(recorded["status"], int(recorded["status"] == "recorded"), recorded["metrics"])
        if "raw" in recorded:
            judge["raw"] = recorded["raw"]

    return {
        "sample_id": sample_id, "attempt": attempt, "status": last["kind"] if ended else "running",
        "started_at": start_event["created_at"], "ended_at": last["created_at"] if ended else None,
        "answer": answer, "generation": generation, "judge": judge,
        "error": last["details"].get("error") if ended else None,
        "verdict": last["details"].get("verdict") if ended else None, "events": events,
    }


def read(db, run_id, sample_id):
    if db.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
        raise ValueError(f"任务不存在：{run_id}")
    bindings = (run_id, sample_id, sample_id)
    items = db.execute(
        "SELECT sample_id, attempts FROM run_items WHERE run_id = ? AND (? IS NULL OR sample_id = ?) ORDER BY sample_id",
        bindings,
    ).fetchall()
    if sample_id is not None and not items:
        raise ValueError(f"本次运行中没有该样本：{sample_id}")
    grouped = {}
    for row in db.execute(
        "SELECT * FROM run_attempt_events WHERE run_id = ? AND (? IS NULL OR sample_id = ?) "
        "ORDER BY sample_id, attempt, event_id",
        bindings,
    ):
        grouped.setdefault((row["sample_id"], row["attempt"]), []).append({
            "kind": row["kind"], "created_at": row["created_at"], "details": json.loads(row["details"]),
        })
    tracked = Counter(item_id for item_id, _ in grouped)
    samples = [{"sample_id": item["sample_id"], "attempt_count": item["attempts"],
                "legacy_attempts": item["attempts"] - tracked[item["sample_id"]]} for item in items]
    return {
        "run_id": run_id, "sample_id": sample_id, "recorded_attempts": len(grouped),
        "legacy_attempts": sum(item["legacy_attempts"] for item in samples), "samples": samples,
        "attempts": [_summarize_attempt(*key, rows) for key, rows in grouped.items()],
    }
