"""Connect development errors to SFT updates and publish reviewed training data."""

from __future__ import annotations

import ast
import json
import operator
import re
from collections import Counter, defaultdict
from contextlib import closing
from decimal import Decimal, DecimalException, localcontext
from pathlib import Path

from thesis_system.engine import monetary_difference, tatqa
from thesis_system.engine.contracts import canonical_json, digest, validate_dataset
from thesis_system.engine.diagnosis import ReferenceIndex
from thesis_system.engine.sft_compare import _target_assessment, scoring_identity
from thesis_system.sft import data as sft_data
from thesis_system.sft import training
from thesis_system.storage.store import jsonl


DIAGNOSIS_SCHEMA = "sft-diagnosis/1"
REPAIR_SCHEMA = "sft-repair/1"
STRATEGIES = ("general_quality", "diagnosis")
_LIMITATIONS = (
    "实际参与更新和出现同类缺陷是两项可回查证据。单条训练记录对单次生成错误的因果贡献需另行检验。"
)
_OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_NUMBER = re.compile(r"(?<![\w.])[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!(?:\w|\.+\w))")


def _json(path_or_data):
    if isinstance(path_or_data, (str, Path)):
        return json.loads(Path(path_or_data).read_text(encoding="utf-8"))
    return path_or_data


def _fingerprinted(value, *, field, prefix=""):
    if not isinstance(value, dict):
        raise ValueError("归档记录必须为 JSON 对象。")
    data = {key: row for key, row in value.items() if key != field}
    if value.get(field) != prefix + digest(data):
        raise ValueError(f"归档记录的 {field} 指纹不一致。")
    return data


def _report_archived_predictions(report, predictions, records):
    by_id = {record["sample_id"]: record for record in records}
    expected = {row["sample_id"]: row for row in predictions}
    samples = {row["sample_id"]: row for row in report["items"]}
    if len(samples) != len(report["items"]) or by_id.keys() != samples.keys() or expected.keys() != samples.keys():
        raise ValueError("开发集报告、逐题回答与冻结的题集不对应。")
    for sample_id, item in samples.items():
        prediction = expected[sample_id]
        input_hash = digest(by_id[sample_id])
        failed = prediction["status"] == "failed"
        error = (prediction.get("error") or "生成失败") if failed else None
        response = None if failed else prediction.get("response")
        if (prediction.get("input_hash") != input_hash or item.get("input_sha256") != input_hash
                or item.get("response") != response or item.get("status") != prediction["status"]
                or item.get("finish_reason") != prediction.get("finish_reason") or item.get("error") != error):
            raise ValueError(f"开发集报告与训练运行的回答记录不符：{sample_id}")
    return samples


def diagnose_training(store, *, protocol_id, report, bundle, archive, top_k=8):
    """Retrieve only records with verified participation in completed optimizer updates."""
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise ValueError("每个失败案例的检索条数须为 1 至 100。")
    protocol = sft_data.load_protocol(store, protocol_id)
    report = _json(report)
    _fingerprinted(report, field="report_id")
    if (report.get("protocol_id") != protocol_id or report.get("split") != "feedback"
            or report.get("scoring") != protocol["scoring"] or protocol["scoring"] != scoring_identity()):
        raise ValueError("诊断需要同一冻结协议下的开发集评分报告。")
    archive, bundle = Path(archive), Path(bundle)
    evaluation_path = bundle / "evaluation.jsonl"
    run = training.verify_training_artifacts(bundle, archive, evaluation=evaluation_path)
    archive_manifest = training.read_json(archive / "artifact_manifest.json")
    if run["mode"] != "train" or report["archive"]["archive_id"] != digest(archive_manifest["files"]):
        raise ValueError("诊断报告需要绑定到包含优化器更新的对应训练归档。")
    dataset, dev = protocol["datasets"]["train"], protocol["datasets"]["dev"]
    if (run["dataset_id"] != dataset["dataset_id"] or run["snapshot_sha256"] != dataset["snapshot_hash"]
            or run["evaluation"]["snapshot_sha256"] != dev["snapshot_hash"]
            or run["evaluation"]["settings"] != protocol["generation"]):
        raise ValueError("此次诊断需要冻结父训练快照在开发集上的归档训练运行。")

    records = store.read_records(dataset["dataset_id"])
    training_records = {record["sample_id"]: record for record in records}
    dev_records = store.read_records(dev["dataset_id"])
    dev_by_id = {record["sample_id"]: record for record in dev_records}
    predicted = training.read_jsonl(archive / "predictions.jsonl")
    archived_items = _report_archived_predictions(report, predicted, dev_records)
    gold = sft_data.read_protocol_gold(store, protocol_id, "dev")
    numeric = tatqa.score_predictions({"items": [
        {"sample_id": item["sample_id"], "input_hash": item["input_hash"],
         "result": {"response": item.get("response"), "provider_metrics": {"finish_reason": item.get("finish_reason")}}}
        for item in predicted
    ]}, gold)
    oracle = {row["sample_id"]: row for row in gold}
    for score in numeric["items"]:
        item = archived_items[score["sample_id"]]
        assessment = _target_assessment(oracle[score["sample_id"]], score, protocol["target_errors"])
        if item["numeric_status"] != score["status"] or item["target_assessment"] != assessment:
            raise ValueError(f"报告中的目标或数值判定无法重放：{score['sample_id']}")

    consumption = training.read_jsonl(archive / "consumption.jsonl")
    usage = {}
    for row in consumption:
        sample_id = row["sample_id"]
        record = training_records.get(sample_id)
        if record is None or digest(record) != row["source_record_sha256"]:
            raise ValueError(f"训练消费记录与父快照不符：{sample_id}")
        sample_usage = usage.setdefault(sample_id, {
            "sample_id": sample_id, "record_sha256": digest(record), "optimizer_steps": [], "supervised_tokens": 0,
        })
        sample_usage["optimizer_steps"].append(row["optimizer_step"])
        sample_usage["supervised_tokens"] += row["supervised_tokens"]
    index = ReferenceIndex([training_records[sample_id] for sample_id in sorted(usage)])
    findings = []
    for sample_id, item in sorted(archived_items.items()):
        targets = [target for target, status in item["target_assessment"].items() if status == "error"]
        if item["status"] != "completed" or item["finish_reason"] == "length":
            status, candidates = "technical_failure", []
        elif targets:
            candidates = [
                {"sample_id": record["sample_id"], "record_sha256": digest(record), "score": score}
                for record, score in index.search(dev_by_id[sample_id], limit=top_k)
            ]
            status = "requires_evidence_review" if candidates else "coverage_gap_hint"
        else:
            continue
        findings.append({
            "sample_id": sample_id, "input_hash": item["input_sha256"], "numeric_status": item["numeric_status"],
            "target_errors": targets, "response": item["response"], "candidates": candidates, "status": status,
        })

    payload = {
        "schema_version": DIAGNOSIS_SCHEMA, "protocol_id": protocol_id, "score_report_id": report["report_id"],
        "dataset_id": dataset["dataset_id"], "snapshot_sha256": dataset["snapshot_hash"],
        "bundle_sha256": run["bundle_sha256"], "training_archive_sha256": training.sha256_file(archive / "artifact_manifest.json"),
        "consumption_sha256": digest(consumption), "usage": [usage[key] for key in sorted(usage)],
        "top_k": top_k, "findings": findings, "limitations": _LIMITATIONS,
    }
    diagnosis_id = "sftd_" + digest(payload)
    sft_data._save_record(store, "diagnoses", diagnosis_id, payload)
    return {**payload, "diagnosis_id": diagnosis_id}


def _diagnosis_rank(diagnosis, eligible):
    queries = defaultdict(dict)
    for finding in diagnosis["findings"]:
        for item in finding["candidates"]:
            sample_id = item["sample_id"]
            if sample_id not in eligible or item["record_sha256"] != digest(eligible[sample_id]):
                raise ValueError(f"诊断候选缺少对应的训练消费记录：{sample_id}")
            queries[sample_id][finding["sample_id"]] = item["score"]
    order = sorted(eligible, key=lambda sample: (
        -len(queries[sample]), -max(queries[sample].values(), default=0), _quality_rank(eligible[sample]),
    ))
    return order, queries


def _quality_rank(record):
    """Prioritize record-intrinsic formatting and unit signals without development feedback."""
    parsed = tatqa.parse_numeric_response(record["answer"])
    unit_conflict = parsed is not None and (parsed[1] == "percent") != bool(sft_data._PERCENT.search(record["question"]))
    return parsed is not None, not unit_conflict, digest(["sft-quality-rank/1", record["sample_id"]])


def _arithmetic_reference(record, gold, evidence):
    reference = gold.get("derivation")
    if not isinstance(reference, str) or not 1 <= len(reference) <= 180:
        return None
    source = re.sub(r"(?<=\d),(?=\d{3}(?:[^\d]|$))", "", reference).strip()
    if re.fullmatch(r"[\d.() +*/-]+", source) is None:
        return None
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError:
        return None
    mentioned = defaultdict(set)
    for part in evidence:
        for value in _NUMBER.findall(part["text"]):
            mentioned[Decimal(value.replace(",", "").replace("−", "-"))].add(part["evidence_id"])
    operands = []
    used_percent_constant = False

    def compute(node, *, conversion=False):
        nonlocal used_percent_constant
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS:
            percent_multiplier = (node is tree.body and isinstance(node.op, ast.Mult) and gold["scale"] == "percent")
            return _OPERATIONS[type(node.op)](
                compute(node.left, conversion=percent_multiplier),
                compute(node.right, conversion=percent_multiplier),
            )
        sign = 1
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            sign = -1 if isinstance(node.op, ast.USub) else 1
            node = node.operand
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            number = sign * Decimal(ast.get_source_segment(source, node))
            ids = mentioned[number]
            if not ids and not (number == 100 and conversion):
                raise ValueError("算式操作数缺少证据。")
            if not ids and number == 100 and conversion:
                used_percent_constant = True
            operands.append({"value": str(number), "evidence_ids": sorted(ids)})
            return number
        raise ValueError("不支持的算式。")

    percent_scaled = False
    try:
        with localcontext() as context:
            context.prec = 40
            value = compute(tree.body)
            if not operands or not any(item["evidence_ids"] for item in operands):
                return None
            expected = Decimal(gold["value"])
            if abs(value - expected) > Decimal("0.01"):
                has_division = any(isinstance(node, ast.Div) for node in ast.walk(tree))
                if (gold["scale"] == "percent" and has_division and not used_percent_constant
                        and abs(value * Decimal(100) - expected) <= Decimal("0.01")):
                    value = value * Decimal(100)
                    percent_scaled = True
                else:
                    return None
    except (ValueError, DecimalException, TypeError):
        return None

    if gold["scale"] == "percent":
        if not sft_data._PERCENT.search(record["question"]):
            return None
    elif gold["scale"] and gold["scale"] not in monetary_difference._scale(
        [record["question"], *(part["text"] for part in evidence)]
    ):
        return None
    result = {"method": "replay_published_arithmetic", "formula": source, "recomputed": str(value), "operands": operands}
    if percent_scaled:
        result["percent_ratio_scaled"] = True
    return result


def _verify_from_material(record, gold, evidence):
    year = sft_data._year_alternatives(record, gold) if gold.get("year_alternatives") else None
    if year:
        _, trace = year
        return {"method": "year_column_arithmetic", "trace": trace}
    return _arithmetic_reference(record, gold, evidence)


def _audit(record, gold, feedback):
    sample_id = record["sample_id"]
    review = {"sample_id": sample_id, "record_sha256": digest(record), "supporting_dev_samples": sorted(feedback)}
    if gold is None:
        return {**review, "status": "insufficient_evidence", "reason": "训练记录缺少独立复核值。"}
    score = tatqa._score_item({
        "input_hash": gold["input_hash"], "result": {"response": record["answer"]},
    }, gold)
    targets = [key for key, state in _target_assessment(gold, score, sft_data.TARGETS).items() if state == "error"]
    if score["status"] == "pass":
        return {**review, "status": "numeric_match", "score": score, "target_errors": targets}
    if score["status"] == "unresolved":
        return {**review, "status": "manual_review", "score": score, "target_errors": targets}
    evidence = [part for part in record["context"] if part["evidence_id"] in gold.get("evidence_ids", [])]
    verification = _verify_from_material(record, gold, evidence)
    if not evidence or verification is None:
        return {**review, "status": "manual_review", "score": score, "target_errors": targets}
    revised = sft_data._format_answer(gold["value"], gold["scale"], [part["evidence_id"] for part in evidence])
    patch = {
        "sample_id": sample_id, "before": record["answer"], "after": revised,
        "before_sha256": digest(record), "after_sha256": digest({**record, "answer": revised}),
        "target_errors": targets, "reason": score["reason"], "verification": verification, "evidence": evidence,
    }
    return {**review, "status": "verified_defect", "score": score, "target_errors": targets, "patch": patch}


def _stored_diagnosis(store, diagnosis, protocol_id):
    supplied = _json(diagnosis)
    if not isinstance(supplied, dict):
        raise ValueError("需要本工作区已核验的训练诊断记录。")
    payload = _fingerprinted(supplied, field="diagnosis_id", prefix="sftd_")
    if (payload.get("schema_version") != DIAGNOSIS_SCHEMA or payload.get("protocol_id") != protocol_id
            or payload != sft_data._read_record(store, "diagnoses", supplied["diagnosis_id"], "sftd_")):
        raise ValueError("诊断记录与本工作区的已核验记录不一致。")
    return supplied


def plan_training_repair(store, *, protocol_id, diagnosis, strategy, budget):
    """Audit each reviewed record under rules common to both ranking strategies."""
    if strategy not in STRATEGIES or type(budget) is not int or not 1 <= budget <= 5000:
        raise ValueError("请选择有效修复策略及 1 至 5000 的审核预算。")
    protocol = sft_data.load_protocol(store, protocol_id)
    diagnosis = _stored_diagnosis(store, diagnosis, protocol_id)
    parent = protocol["datasets"]["train"]
    if diagnosis["dataset_id"] != parent["dataset_id"] or diagnosis["snapshot_sha256"] != parent["snapshot_hash"]:
        raise ValueError("诊断结果与冻结的父训练数据不一致。")
    records = {row["sample_id"]: row for row in store.read_records(parent["dataset_id"])}
    eligible = {}
    for index in diagnosis["usage"]:
        record = records.get(index["sample_id"])
        if record is None or index["record_sha256"] != digest(record) or index["supervised_tokens"] < 1:
            raise ValueError("审核候选缺少可核验的实际训练消费。")
        eligible[index["sample_id"]] = record
    if strategy == "diagnosis":
        ranked, queries = _diagnosis_rank(diagnosis, eligible)
    else:
        ranked, queries = sorted(eligible, key=lambda sample: _quality_rank(eligible[sample])), {}
    gold = {row["sample_id"]: row for row in sft_data.read_training_gold(store, protocol_id)}
    reviews = [_audit(eligible[sample], gold.get(sample), queries.get(sample, {})) for sample in ranked[:budget]]
    findings_by_id = {finding["sample_id"]: set(finding["target_errors"]) for finding in diagnosis["findings"]}
    for review in reviews:
        development_targets = set().union(*(findings_by_id[sample] for sample in review["supporting_dev_samples"]))
        review["matching_target_errors"] = sorted(development_targets & set(review.get("target_errors", [])))
    payload = {
        "schema_version": REPAIR_SCHEMA, "protocol_id": protocol_id, "diagnosis_id": diagnosis["diagnosis_id"],
        "consumption_sha256": diagnosis["consumption_sha256"], "strategy": strategy,
        "parent_dataset_id": parent["dataset_id"], "parent_snapshot_sha256": parent["snapshot_hash"],
        "budget": budget, "reviewed_count": len(reviews), "eligible_count": len(eligible), "reviews": reviews,
        "patches": [item["patch"] for item in reviews if "patch" in item],
        "outcomes": dict(Counter(item["status"] for item in reviews)), "limitations": _LIMITATIONS,
    }
    repair_id = "sftr_" + digest(payload)
    sft_data._save_record(store, "repair_plans", repair_id, payload)
    return {**payload, "repair_id": repair_id}


def _manual_patches(reviews, records, automatic, submission):
    if submission is None:
        return automatic
    submission = _json(submission)
    if not isinstance(submission, dict) or (set(submission) - {"reject", "patches"}):
        raise ValueError("人工复核应为含 reject 和 patches 的 JSON 对象。")
    rejected = submission.get("reject", [])
    manuals = submission.get("patches", [])
    if (not isinstance(rejected, list) or any(not isinstance(sample, str) for sample in rejected)
            or not isinstance(manuals, list) or not set(rejected) <= automatic.keys()):
        raise ValueError("人工复核只能拒绝自动补丁或提交预算内的人工补丁。")
    revisions = {sample: patch for sample, patch in automatic.items() if sample not in rejected}
    edited = set()
    for patch in manuals:
        sample = patch.get("sample_id") if isinstance(patch, dict) else None
        if not isinstance(sample, str) or sample not in reviews or sample in edited:
            raise ValueError(f"人工补丁超出审核范围或重复：{sample!r}")
        record = records[sample]
        after, reason, reviewer = (patch.get(key) for key in ("after", "reason", "reviewer"))
        ids = patch.get("evidence_ids")
        if (any(not isinstance(text, str) or not text.strip() for text in (after, reason, reviewer))
                or after == record["answer"] or patch.get("before_sha256") != digest(record)
                or not isinstance(ids, list) or not ids or any(not isinstance(item, str) for item in ids)):
            raise ValueError(f"人工补丁需要绑定原记录、写明修复理由和复核者，并引用原材料：{sample}")
        evidence = [part for part in record["context"] if part["evidence_id"] in ids]
        if len(evidence) != len(ids):
            raise ValueError(f"人工补丁引用的证据标识无效：{sample}")
        revisions[sample] = {
            "sample_id": sample, "before": record["answer"], "after": after,
            "before_sha256": digest(record), "after_sha256": digest({**record, "answer": after}),
            "reason": reason, "verification": {"method": "human_review", "reviewer": reviewer}, "evidence": evidence,
        }
        edited.add(sample)
    return revisions


def publish_training_repair(store, *, protocol_id, plan, review=None):
    """Publish a content-addressed child and keep the audit trail for zero-change outcomes."""
    supplied = _json(plan)
    payload = _fingerprinted(supplied, field="repair_id", prefix="sftr_")
    if (payload.get("schema_version") != REPAIR_SCHEMA or payload.get("protocol_id") != protocol_id
            or payload != sft_data._read_record(store, "repair_plans", supplied["repair_id"], "sftr_")):
        raise ValueError("修复计划与本工作区的已核验记录不一致。")
    protocol = sft_data.load_protocol(store, protocol_id)
    parent = protocol["datasets"]["train"]
    parent_id = parent["dataset_id"]
    if payload["parent_dataset_id"] != parent_id or payload["parent_snapshot_sha256"] != parent["snapshot_hash"]:
        raise ValueError("修复计划与冻结训练父快照不一致。")
    original = store.read_records(parent_id)
    records = {row["sample_id"]: row for row in original}
    automatic = {patch["sample_id"]: patch for patch in payload["patches"]}
    revisions = _manual_patches({item["sample_id"] for item in payload["reviews"]}, records, automatic, review)
    child = [{**row, "answer": revisions[row["sample_id"]]["after"]} if row["sample_id"] in revisions else row for row in original]
    validate_dataset(child, "sft_train")
    state = store._stage_snapshot(jsonl(child), "sft_train", parent_id=parent_id)
    published = {
        "protocol_id": protocol_id, "repair_id": supplied["repair_id"], "diagnosis_id": payload["diagnosis_id"],
        "parent_dataset_id": parent_id, "parent_snapshot_sha256": parent["snapshot_hash"],
        "child_dataset_id": state["dataset_id"], "child_snapshot_sha256": state["snapshot_hash"],
        "strategy": supplied["strategy"], "budget": supplied["budget"], "reviewed_count": supplied["reviewed_count"],
        "consumption_sha256": payload["consumption_sha256"], "patch_count": len(revisions),
        "patches": [revisions[sample] for sample in sorted(revisions)],
        "outcome": "published" if revisions else "no_changes",
    }
    publication_id = "sftpub_" + digest(published)
    with closing(store._connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS sft_repair_publications (
                publication_id TEXT PRIMARY KEY,
                protocol_id TEXT NOT NULL,
                child_dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id),
                payload TEXT NOT NULL
            )
            """
        )
        store._register_snapshot(db, state, parent_id=parent_id)
        db.execute(
            "INSERT OR IGNORE INTO sft_repair_publications VALUES (?, ?, ?, ?)",
            (publication_id, protocol_id, state["dataset_id"], canonical_json(published)),
        )
    return {**published, "publication_id": publication_id}


def list_training_publications(store, protocol_id):
    with closing(store._connect()) as db:
        ready = db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sft_repair_publications'").fetchone()
        if not ready:
            return []
        rows = db.execute(
            "SELECT publication_id, child_dataset_id, payload FROM sft_repair_publications "
            "WHERE protocol_id = ? ORDER BY publication_id", (protocol_id,),
        ).fetchall()
    result = []
    for row in rows:
        payload = json.loads(row["payload"])
        if (row["publication_id"] != "sftpub_" + digest(payload) or payload["protocol_id"] != protocol_id
                or payload["child_dataset_id"] != row["child_dataset_id"]):
            raise ValueError(f"SFT 发布记录指纹校验失败：{row['publication_id']}")
        result.append({**payload, "publication_id": row["publication_id"]})
    return result
