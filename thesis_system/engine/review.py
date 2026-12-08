"""Independent adjudication of archived model answers with append-only history."""

import json
from collections import Counter
from contextlib import closing
from hashlib import sha256

from thesis_system.engine.contracts import digest


_DECISIONS = {"pass", "fail"}
_STATUSES = _DECISIONS | {"unresolved"}


def _response_hash(item):
    if item["status"] not in {"completed", "failed"} or not isinstance(item["result"], dict):
        return None
    response = item["result"].get("response")
    if not isinstance(response, str) or not response.strip():
        return None
    return sha256(response.encode("utf-8")).hexdigest()


def _required_text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"请填写{label}。")
    return value.strip()


class ReviewService:
    """Save labels next to a run without changing the run's automated verdicts."""

    def __init__(self, store):
        self.store = store
        with closing(store._connect()) as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS manual_reviews (
                    review_id INTEGER PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    sample_id TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    response_hash TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pass', 'fail', 'unresolved')),
                    reason TEXT NOT NULL CHECK (length(trim(reason)) > 0),
                    reviewer TEXT NOT NULL CHECK (length(trim(reviewer)) > 0),
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (run_id, sample_id) REFERENCES run_items(run_id, sample_id)
                );
                CREATE INDEX IF NOT EXISTS manual_review_binding
                    ON manual_reviews (run_id, sample_id, input_hash, response_hash, review_id);
                """
            )

    def list_reviews(self, run_id):
        """Return the latest review attached to each current archived answer."""
        return [item["review"] for item in self._comparison_items(run_id) if item["review"] is not None]

    def save_review(self, run_id, sample_id, status, reason, reviewer="local", *, expected_response_hash=None):
        if not isinstance(status, str) or status not in _STATUSES:
            raise ValueError("复核结果需为 pass、fail 或 unresolved。")
        reason = _required_text(reason, "复核理由")
        reviewer = _required_text(reviewer, "复核人")
        with closing(self.store._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            dataset_id = self._dataset_id(db, run_id)
            row = db.execute(
                "SELECT status, input_hash, result FROM run_items WHERE run_id = ? AND sample_id = ?",
                (run_id, sample_id),
            ).fetchone()
            if row is None:
                raise ValueError("本次运行中没有该样本。")
            item = dict(row)
            item["result"] = json.loads(row["result"]) if row["result"] is not None else None
            response_hash = _response_hash(item)
            if response_hash is None:
                raise ValueError("该样本尚无可复核的归档回答。")
            if expected_response_hash is not None and expected_response_hash != response_hash:
                raise ValueError("回答已更新，请刷新后重新复核。")
            record = next(
                (record for record in self.store.read_records(dataset_id) if record["sample_id"] == sample_id),
                None,
            )
            if record is None or digest(record) != item["input_hash"]:
                raise ValueError("归档回答的输入指纹与当前数据快照不符。")
            cursor = db.execute(
                """
                INSERT INTO manual_reviews (run_id, sample_id, input_hash, response_hash, status, reason, reviewer)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, sample_id, item["input_hash"], response_hash, status, reason, reviewer),
            )
            return dict(db.execute("SELECT * FROM manual_reviews WHERE review_id = ?", (cursor.lastrowid,)).fetchone())

    def history(self, run_id, sample_id):
        """Return all persisted decisions from earliest to latest, including superseded entries."""
        with closing(self.store._connect()) as db:
            self._dataset_id(db, run_id)
            exists = db.execute(
                "SELECT 1 FROM run_items WHERE run_id = ? AND sample_id = ?",
                (run_id, sample_id),
            ).fetchone()
            if exists is None:
                raise ValueError("本次运行中没有该样本。")
            rows = db.execute(
                "SELECT * FROM manual_reviews WHERE run_id = ? AND sample_id = ? ORDER BY review_id",
                (run_id, sample_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def compare(self, run_id):
        """Report review coverage and machine agreement on matching answers."""
        items = self._comparison_items(run_id)
        counts = Counter(item["outcome"] for item in items)
        eligible = sum(item["eligible"] for item in items)
        reviewed = sum(item["human_status"] is not None for item in items)
        human_decided = sum(item["human_status"] in _DECISIONS for item in items)
        machine_decided = sum(item["eligible"] and item["machine_status"] in _DECISIONS for item in items)
        joint = [item for item in items if item["outcome"] in {"agreement", "false_pass", "false_fail"}]
        joint_humans = Counter(item["human_status"] for item in joint)
        return {
            "run_id": run_id,
            "metrics": {
                "total_samples": len(items),
                "eligible_responses": eligible,
                "reviewed_samples": reviewed,
                "review_coverage": _rate(reviewed, eligible),
                "review_coverage_total": _rate(reviewed, len(items)),
                "human_decided": human_decided,
                "machine_decided": machine_decided,
                "joint_decided": len(joint),
                "agreements": counts["agreement"],
                "agreement_rate": _rate(counts["agreement"], len(joint)),
                "false_pass": counts["false_pass"],
                "false_pass_denominator": joint_humans["fail"],
                "false_pass_rate": _rate(counts["false_pass"], joint_humans["fail"]),
                "false_fail": counts["false_fail"],
                "false_fail_denominator": joint_humans["pass"],
                "false_fail_rate": _rate(counts["false_fail"], joint_humans["pass"]),
            },
            "items": items,
        }

    @staticmethod
    def _dataset_id(db, run_id):
        row = db.execute("SELECT dataset_id FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise ValueError(f"任务不存在：{run_id}")
        return row["dataset_id"]

    def _comparison_items(self, run_id):
        with closing(self.store._connect()) as db, db:
            db.execute("BEGIN")
            dataset_id = self._dataset_id(db, run_id)
            items = self.store._items(db, run_id)
            reviews = db.execute(
                """
                SELECT review.* FROM manual_reviews AS review JOIN (
                    SELECT max(review_id) AS review_id FROM manual_reviews WHERE run_id = ?
                    GROUP BY sample_id, input_hash, response_hash
                ) AS latest USING (review_id)
                """,
                (run_id,),
            ).fetchall()
        bound_reviews = {(row["sample_id"], row["input_hash"], row["response_hash"]): dict(row) for row in reviews}
        source_hashes = {record["sample_id"]: digest(record) for record in self.store.read_records(dataset_id)}
        return [_comparison_item(item, bound_reviews, source_hashes) for item in items]


def _comparison_item(item, reviews, source_hashes):
    sample_id, input_hash = item["sample_id"], item["input_hash"]
    response_hash = _response_hash(item)
    eligible = response_hash is not None and input_hash == source_hashes.get(sample_id)
    review = reviews.get((sample_id, input_hash, response_hash)) if eligible else None
    human_status = review["status"] if review is not None else None
    machine_status = None
    if item["status"] == "failed":
        machine_status = "technical_error"
    elif item["status"] == "completed" and isinstance(item["result"], dict):
        machine_status = (item["result"].get("verdict") or {}).get("status")

    if not eligible:
        outcome = "ineligible"
    elif review is None:
        outcome = "unreviewed"
    elif machine_status not in _DECISIONS or human_status not in _DECISIONS:
        outcome = "not_jointly_decided"
    elif machine_status == human_status:
        outcome = "agreement"
    else:
        outcome = "false_pass" if machine_status == "pass" else "false_fail"
    return {
        "sample_id": sample_id, "input_hash": input_hash, "response_hash": response_hash, "eligible": eligible,
        "item_status": item["status"], "machine_status": machine_status, "human_status": human_status,
        "review": review, "outcome": outcome,
    }


def _rate(count, denominator):
    return count / denominator if denominator else None
