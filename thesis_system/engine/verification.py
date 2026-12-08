"""Versioned, deterministic stages applied to frozen hybrid verdicts."""

import json
import uuid
from contextlib import closing
from hashlib import sha256
from pathlib import Path

from thesis_system import monetary_difference
from thesis_system.contracts import canonical_json, digest


_STAGES = {monetary_difference.VERIFIER_VERSION: monetary_difference.overlay_difference}
STAGE_IDS = tuple(_STAGES)
_SCHEMA_VERSION = "archived-verification/1"
_TERMINAL = {"completed", "failed"}
_VERDICTS = {"pass", "fail", "unresolved"}
_FINAL_REASONS = {
    "amount_mismatch": "回答的最终金额与引用资料复算的两期差额不符。",
    "percentage_instead_of_amount": "问题要求两期金额差额，回答给出了百分比。",
    "missing_or_multiple_cited_tables": "未能从原回答引用中确定唯一的表格。",
    "malformed_cited_table": "原回答引用的表格无法读取。",
    "metric_row_not_found": "引用表格中未找到可确认的指标行。",
    "ambiguous_metric_row": "引用表格中有多条可能的指标行。",
    "ambiguous_year_columns": "无法从表格确定两个年份各自对应的列。",
    "monetary_unit_unconfirmed": "无法确认表格指标的金额单位。",
    "conflicting_monetary_units": "资料中的金额单位存在冲突。",
    "amount_scale_unconfirmed": "无法确认表格金额的数量级。",
    "operand_not_a_plain_number": "至少一个年份的表格单元格无法解析为单一数值。",
    "direction_disagrees_with_question": "表格金额变化方向与问题表达不一致。",
    "final_amount_not_unique": "回答缺少可解析的唯一最终金额。",
    "answer_currency_ambiguous": "回答与表格之间的币种关系不明确。",
    "answer_scale_ambiguous": "回答未给出可确认的金额数量级。",
}


def is_verification(config):
    return "verification" in config


def eligible_verification_source(run):
    config = run["config"]
    return bool(
        run["status"] in _TERMINAL and run["total"]
        and run["completed"] + run["failed"] == run["total"]
        and config.get("provider") == "mlx-smoke" and config.get("profile") == "tatqa/1"
        and config.get("judge_mode") == "hybrid" and not is_verification(config)
    )


def _stage_config(stage):
    if stage not in STAGE_IDS:
        raise ValueError(f"未知复核阶段版本：{stage}")
    sources = ("verification.py", "monetary_difference.py", "tatqa.py", "evaluation.py")
    return {
        "schema_version": _SCHEMA_VERSION,
        "stage_id": stage,
        "implementation_sha256": digest({
            name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in sources
        }),
        "parameters": {"tolerance_in_table_units": str(monetary_difference.TOLERANCE)},
    }


def _response_hash(response):
    return sha256(response.encode("utf-8")).hexdigest()


def _evaluation_samples(store, run):
    return {
        sample["sample_id"]: sample for sample in store.read_records(run["dataset_id"])
        if sample["split"] == run["config"]["split"]
    }


def _freeze_case(item, sample):
    if item["input_hash"] != digest(sample):
        raise ValueError(f"源运行的输入指纹不符：{item['sample_id']}")
    prediction = json.loads(item["prediction"]) if item["prediction"] is not None else None
    result = json.loads(item["result"]) if item["result"] is not None else None
    response = prediction.get("response") if isinstance(prediction, dict) else None
    if prediction is not None and (not isinstance(response, str) or not response.strip()):
        raise ValueError(f"源运行的归档原答不合法：{item['sample_id']}")
    if result is not None and (not isinstance(result, dict) or result.get("response") != response or not response):
        raise ValueError(f"源运行的结果与归档原答不一致：{item['sample_id']}")
    if item["status"] == "completed" and (
        result is None or not isinstance(result.get("verdict"), dict) or result["verdict"].get("status") not in _VERDICTS
    ):
        raise ValueError(f"源运行的已完成样本缺少原答或有效判定：{item['sample_id']}")
    if item["status"] == "failed" and not item["error"]:
        raise ValueError(f"源运行的技术失败缺少错误记录：{item['sample_id']}")
    return {
        "sample_id": item["sample_id"], "input_hash": item["input_hash"], "status": item["status"],
        "attempts": item["attempts"], "result": result, "error": item["error"], "prediction": prediction,
        "response_hash": _response_hash(response) if response is not None else None,
    }


def _prediction_origin(db, source):
    run_id, config = source["run_id"], source["config"]
    visited = set()
    while run_id not in visited:
        visited.add(run_id)
        parent_id = config.get("prediction_run_id")
        if parent_id is None:
            return run_id, config["prompt_version"]
        parent = db.execute("SELECT dataset_id, config FROM runs WHERE run_id = ?", (parent_id,)).fetchone()
        if parent is None or parent["dataset_id"] != source["dataset_id"]:
            raise ValueError("源运行的原答来源缺失或使用不同数据版本。")
        run_id, config = parent_id, json.loads(parent["config"])
    raise ValueError("源运行的原答来源成环。")


def create_verification(store, source_run_id, stage=STAGE_IDS[0]):
    """Queue a run using a transactionally frozen copy of terminal source items."""
    stage_config = _stage_config(stage)
    with closing(store._connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        source = db.execute(store._RUN_QUERY + " WHERE run_id = ? GROUP BY run_id", (source_run_id,)).fetchone()
        if source is None:
            raise ValueError(f"源运行不存在：{source_run_id}")
        source = {**dict(source), "config": json.loads(source["config"])}
        if not eligible_verification_source(source):
            raise ValueError("差额核验需要所有样本均已处理结束的 TAT-QA 混合评测运行。")
        samples = _evaluation_samples(store, source)
        source_items = db.execute(
            """
            SELECT run_items.*, run_predictions.prediction FROM run_items
            LEFT JOIN run_predictions USING (run_id, sample_id)
            WHERE run_items.run_id = ? ORDER BY sample_id
            """,
            (source_run_id,),
        ).fetchall()
        if set(samples) != {item["sample_id"] for item in source_items}:
            raise ValueError("源运行的样本与所登记快照的切分不一致。")
        origin, prompt_version = _prediction_origin(db, source)
        cases = [_freeze_case(item, samples[item["sample_id"]]) for item in source_items]
        snapshot = {
            "schema_version": _SCHEMA_VERSION, "source_run_id": source_run_id,
            "source_run_fingerprint": source["fingerprint"], "source_run_status": source["status"],
            "dataset_id": source["dataset_id"], "items": cases,
        }
        snapshot_sha = digest(snapshot)
        config = {
            **source["config"], "prediction_run_id": origin, "prediction_prompt_version": prompt_version,
            "evaluation_source_run_id": source_run_id, "evaluation_source_sha256": snapshot_sha,
            "verification": stage_config,
        }
        fingerprint = digest([source["dataset_id"], config])
        existing = db.execute("SELECT run_id FROM runs WHERE fingerprint = ?", (fingerprint,)).fetchone()
        if existing is not None:
            run_id = existing["run_id"]
        else:
            run_id = "run_" + uuid.uuid4().hex
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS verification_sources (
                    run_id TEXT PRIMARY KEY REFERENCES runs(run_id),
                    source_run_id TEXT NOT NULL REFERENCES runs(run_id),
                    snapshot_hash TEXT NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            db.execute(
                "INSERT INTO runs (run_id, fingerprint, dataset_id, config, status) VALUES (?, ?, ?, ?, 'queued')",
                (run_id, fingerprint, source["dataset_id"], canonical_json(config)),
            )
            db.executemany(
                "INSERT INTO run_items (run_id, sample_id, input_hash) VALUES (?, ?, ?)",
                ((run_id, case["sample_id"], case["input_hash"]) for case in cases),
            )
            db.executemany(
                "INSERT INTO run_predictions (run_id, sample_id, prediction) VALUES (?, ?, ?)",
                ((run_id, case["sample_id"], canonical_json(case["prediction"])) for case in cases
                 if case["prediction"] is not None),
            )
            db.execute(
                "INSERT INTO verification_sources (run_id, source_run_id, snapshot_hash, payload) VALUES (?, ?, ?, ?)",
                (run_id, source_run_id, snapshot_sha, canonical_json(snapshot)),
            )
    return store.get_run(run_id)


def _read_snapshot(store, run):
    with closing(store._connect()) as db:
        row = db.execute(
            "SELECT source_run_id, snapshot_hash, payload FROM verification_sources WHERE run_id = ?", (run["run_id"],),
        ).fetchone()
    config = run["config"]
    if row is None:
        raise ValueError("差额核验缺少所绑定的源裁判快照。")
    payload = json.loads(row["payload"])
    if (row["source_run_id"] != config["evaluation_source_run_id"] or payload["source_run_id"] != row["source_run_id"]
            or row["snapshot_hash"] != config["evaluation_source_sha256"] or digest(payload) != row["snapshot_hash"]
            or payload["schema_version"] != _SCHEMA_VERSION or payload["dataset_id"] != run["dataset_id"]):
        raise ValueError("差额核验的源裁判快照指纹不符。")
    return {case["sample_id"]: case for case in payload["items"]}


def require_frozen_source(store, verification_run, source_run, source_items):
    """A direct comparison must use the verdicts this check actually consumed."""
    if verification_run["config"].get("evaluation_source_run_id") != source_run["run_id"]:
        return
    cases = _read_snapshot(store, verification_run)
    fields = ("input_hash", "status", "attempts", "result", "error")
    if cases.keys() != source_items.keys() or any(
        any(case[field] != source_items[sample_id][field] for field in fields)
        for sample_id, case in cases.items()
    ):
        raise ValueError("来源裁判结果在核验后发生了变化。可在核验报告查看原判，或对当前结果重新提交核验。")


def _verified_result(sample, case, config):
    prediction = case["prediction"]
    base = case["result"]
    if prediction is None:
        return None
    response = prediction["response"]
    base_verdict = (base or {}).get("verdict")
    if case["status"] == "failed":
        base_state = "technical_error"
    else:
        base_state = base_verdict["status"]
    stage = config["verification"]["stage_id"]
    if base_state == "technical_error":
        verification = {
            "state": base_state, "question_matched": False, "applicable": False, "triggered": False,
            "reason": "source_technical_error", "trace": {},
        }
    else:
        verification = {"trace": {}, **_STAGES[stage](sample, response, base_state)}
    changed = verification["state"] != base_state
    verdict = base_verdict or {"status": "unresolved", "reason": case["error"], "evidence_ids": []}
    if changed:
        trace = verification["trace"]
        evidence = sorted({value for value in (trace.get("evidence_id"), *trace.get("scale_sources", ())) if value})
        verdict = {
            "status": verification["state"], "reason": _FINAL_REASONS[verification["reason"]],
            "evidence_ids": evidence, "method": stage, "checks": verdict.get("checks", {}),
        }
    return {
        **(base or {}), "response": response,
        "provider_metrics": (base or {}).get("provider_metrics", {key: val for key, val in prediction.items() if key != "response"}),
        "verdict": verdict, "base_verdict": base_verdict,
        "verification": {
            **verification, "stage_id": stage, "base_state": base_state, "changed": changed,
            "source_run_id": config["evaluation_source_run_id"], "source_snapshot_sha256": config["evaluation_source_sha256"],
            "input_hash": case["input_hash"], "response_hash": case["response_hash"],
            "judge_output_reused": bool(base and "judge_raw" in base), "new_generation_calls": 0, "new_judge_calls": 0,
        },
    }


def process_verification(store, run_id):
    """Process an already claimed stage run without invoking any model provider."""
    run, items = store.read_run_with_items(run_id)
    config = run["config"]
    if run["status"] != "running" or not is_verification(config):
        raise ValueError("仅可处理已领取的差额核验任务。")
    if config["verification"] != _stage_config(config["verification"]["stage_id"]):
        raise ValueError("差额核验的实现版本已变化，请使用对应代码或重新提交。")
    if digest([run["dataset_id"], config]) != run["fingerprint"]:
        raise ValueError("差额核验的运行指纹不符。")
    cases = _read_snapshot(store, run)
    samples = _evaluation_samples(store, run)
    if set(cases) != set(samples) or {item["sample_id"] for item in items} != set(samples):
        raise ValueError("差额核验的输入、源裁判快照及样本列表不一致。")
    for item in items:
        if item["status"] != "pending":
            continue
        sample_id = item["sample_id"]
        sample, case = samples[sample_id], cases[sample_id]
        if case["input_hash"] != item["input_hash"] or digest(sample) != item["input_hash"]:
            raise ValueError(f"差额核验的样本指纹不符：{sample_id}")
        prediction = store.read_prediction(run_id, sample_id)
        if prediction != case["prediction"] or prediction is not None and _response_hash(prediction["response"]) != case["response_hash"]:
            raise ValueError(f"差额核验的原答指纹不符：{sample_id}")
        store.start_item(run_id, sample_id)
        result = _verified_result(sample, case, config)
        store.finish_item(run_id, sample_id, result=result, error=case["error"])
