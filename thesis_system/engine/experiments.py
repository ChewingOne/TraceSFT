"""Pair evaluation decisions over the same archived inputs and answers."""

import math
from collections import Counter
from hashlib import sha256

from thesis_system.engine.contracts import digest
from thesis_system.engine.verification import is_verification, require_frozen_source


STATES = ("pass", "fail", "unresolved", "technical_error", "incomplete")
DECISIONS = {"pass", "fail"}


def _index(records):
    return {record["sample_id"]: record for record in records}


def _archive(store, run_id):
    run, items = store.read_run_with_items(run_id)
    if run["status"] not in {"completed", "failed"}:
        raise ValueError("配对实验只接受已结束的评测运行。")
    if not items:
        raise ValueError("评测运行没有归档样本。")
    return run, _index(items)


def _prediction(store, item):
    result = item["result"] or {}
    response = result.get("response")
    if isinstance(response, str) and response.strip():
        return response, result.get("provider_metrics", {})
    archive = store.read_prediction(item["run_id"], item["sample_id"]) or {}
    response = archive.get("response")
    if not isinstance(response, str) or not response.strip():
        raise ValueError(f"样本 {item['sample_id']} 缺少已归档的回答。")
    return response, {key: value for key, value in archive.items() if key != "response"}


def _machine_item(item, generation):
    result = item["result"] or {}
    verdict = result.get("verdict", {})
    if item["status"] == "failed":
        state = "technical_error"
    elif item["status"] == "completed":
        state = verdict.get("status")
        if state not in STATES[:3]:
            raise ValueError(f"样本 {item['sample_id']} 的已完成判定缺少有效状态。")
    else:
        state = "incomplete"
    judge = result.get("judge_metrics", {})
    machine = {
        "state": state,
        "reason": item.get("error") or verdict.get("reason"),
        "method": verdict.get("method"),
        "evidence_ids": verdict.get("evidence_ids", []),
        "attempts": item["attempts"],
        "generation_finish_reason": generation.get("finish_reason"),
        "generation_tokens": generation.get("generation_tokens"),
        "generation_latency_ms": generation.get("latency_ms"),
        "judge_output_archived": "judge_raw" in result,
        "judge_output_tokens": judge.get("generation_tokens"),
        "judge_latency_ms": judge.get("latency_ms"),
    }
    if verification := result.get("verification"):
        machine["verification"] = verification
    return machine


def _review_for(sample_id, input_hash, response_hash, sources):
    records = [source[sample_id] for source in sources if sample_id in source]
    bound = [
        row for row in records if row["input_hash"] == input_hash and row["response_hash"] == response_hash
    ]
    statuses = {row["status"] for row in bound}
    return {
        "status": next(iter(statuses)) if len(statuses) == 1 else None,
        "conflict": len(statuses) > 1,
        "labels": bound,
        "ignored_unbound_labels": len(records) - len(bound),
    }


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _review_metrics(items, lane):
    labeled = [row for row in items if row["review"]["status"] in DECISIONS]
    counts = Counter((row["review"]["status"], row[lane]["state"]) for row in labeled)
    jointly_decided = sum(counts[(human, machine)] for human in DECISIONS for machine in DECISIONS)
    agreement = counts[("pass", "pass")] + counts[("fail", "fail")]
    human_fail = sum(counts[("fail", state)] for state in STATES)
    human_pass = len(labeled) - human_fail
    joint_human_fail = sum(counts[("fail", state)] for state in DECISIONS)
    joint_human_pass = jointly_decided - joint_human_fail
    return {
        "jointly_decided": jointly_decided,
        "agreement_count": agreement,
        "agreement": _ratio(agreement, jointly_decided),
        "false_pass": counts[("fail", "pass")],
        "false_fail": counts[("pass", "fail")],
        "false_pass_denominator": joint_human_fail,
        "false_fail_denominator": joint_human_pass,
        "false_pass_rate": _ratio(counts[("fail", "pass")], joint_human_fail),
        "false_fail_rate": _ratio(counts[("pass", "fail")], joint_human_pass),
        "human_fail_denominator": human_fail,
        "human_pass_denominator": human_pass,
        "machine_undecided_on_reviewed": len(labeled) - jointly_decided,
    }


def _cost(items, lane, run):
    archived_fields = ("generation_tokens", "generation_latency_ms", "judge_output_tokens", "judge_latency_ms")
    replay = bool(run["config"].get("prediction_run_id"))
    generation_cost_zero = replay or run["config"]["provider"] in {"rules", "fixture-defect"}
    summary = {
        "generation_replayed": replay,
        "new_generation_tokens_known": 0 if generation_cost_zero else None,
        "new_generation_latency_ms_known": 0 if generation_cost_zero else None,
        "judge_outputs_archived": sum(row[lane]["judge_output_archived"] for row in items),
    }
    for field in archived_fields:
        values = [row[lane][field] for row in items]
        numeric = [value for value in values if type(value) in (int, float) and math.isfinite(value)]
        summary[field] = {"sum": sum(numeric) if numeric else None, "recorded": len(numeric)}
    if is_verification(run["config"]) or "judge_archive" in run["config"]:
        summary["new_generation_calls"] = 0
        summary["new_judge_calls"] = 0
        summary["judge_outputs_reused"] = summary["judge_outputs_archived"]
    return summary


def _metrics(items, base_run, candidate_run):
    base = Counter(row["base"]["state"] for row in items)
    candidate = Counter(row["candidate"]["state"] for row in items)
    changed = sum(row["base"]["state"] != row["candidate"]["state"] for row in items)
    jointly_decided = [row for row in items if row["base"]["state"] in DECISIONS and row["candidate"]["state"] in DECISIONS]
    joint_agreement = sum(row["base"]["state"] == row["candidate"]["state"] for row in jointly_decided)
    reviewed = sum(bool(row["review"]["labels"]) for row in items)
    usable = sum(row["review"]["status"] in DECISIONS for row in items)
    return {
        "total": len(items),
        "changed": changed,
        "unchanged": len(items) - changed,
        "jointly_decided": len(jointly_decided),
        "joint_decision_agreement": _ratio(joint_agreement, len(jointly_decided)),
        "base_states": {state: base[state] for state in STATES},
        "candidate_states": {state: candidate[state] for state in STATES},
        "review": {
            "covered": reviewed,
            "coverage": reviewed / len(items),
            "decisive": usable,
            "conflicts": sum(row["review"]["conflict"] for row in items),
            "base": _review_metrics(items, "base"),
            "candidate": _review_metrics(items, "candidate"),
        },
        "base_cost": _cost(items, "base", base_run),
        "candidate_cost": _cost(items, "candidate", candidate_run),
    }


def _pair_item(store, base_item, candidate_item, base_sample, candidate_sample, reviews):
    sample_id = base_item["sample_id"]
    input_hash = base_item["input_hash"]
    archived = (base_sample, candidate_sample)
    if candidate_item["input_hash"] != input_hash or any(sample is None or digest(sample) != input_hash for sample in archived):
        raise ValueError(f"样本 {sample_id} 的输入指纹不同或与快照不一致。")
    base_answer, base_generation = _prediction(store, base_item)
    candidate_answer, candidate_generation = _prediction(store, candidate_item)
    if base_answer != candidate_answer:
        raise ValueError(f"样本 {sample_id} 的归档回答不同。请对同一批已保存回答复评。")
    answer_hash = sha256(base_answer.encode("utf-8")).hexdigest()
    return {
        "sample_id": sample_id,
        "input_hash": input_hash,
        "response_hash": answer_hash,
        "question": base_sample["question"],
        "response": base_answer,
        "source": base_sample["source"],
        "task": base_sample["task"],
        "base": _machine_item(base_item, base_generation),
        "candidate": _machine_item(candidate_item, candidate_generation),
        "review": _review_for(sample_id, input_hash, answer_hash, reviews),
    }


def compare_pairs(store, base_run_id, candidate_run_id):
    """Compare two runs only when each sample, input hash and raw answer match."""
    from thesis_system.engine.review import ReviewService

    if base_run_id == candidate_run_id:
        raise ValueError("请选择两项不同的运行进行配对。")
    base, base_items = _archive(store, base_run_id)
    candidate, candidate_items = _archive(store, candidate_run_id)
    require_frozen_source(store, candidate, base, base_items)
    require_frozen_source(store, base, candidate, candidate_items)
    if base_items.keys() != candidate_items.keys():
        raise ValueError("两项运行的样本 ID 集合不同，无法配对。")
    base_samples = _index(store.read_records(base["dataset_id"]))
    same_version = base["dataset_id"] == candidate["dataset_id"]
    candidate_samples = base_samples if same_version else _index(store.read_records(candidate["dataset_id"]))
    base_source = base["config"].get("prediction_run_id")
    candidate_source = candidate["config"].get("prediction_run_id")
    common_source = None
    if candidate_source == base_run_id:
        common_source = base_run_id
    elif base_source == candidate_run_id or base_source == candidate_source:
        common_source = base_source
    review_runs = list(dict.fromkeys(run_id for run_id in (base_run_id, candidate_run_id, common_source) if run_id))
    review_service = ReviewService(store)
    reviews = [_index(review_service.list_reviews(run_id)) for run_id in review_runs]
    items = [
        _pair_item(
            store, base_items[sample_id], candidate_items[sample_id],
            base_samples.get(sample_id), candidate_samples.get(sample_id), reviews,
        )
        for sample_id in sorted(base_items)
    ]
    counts = Counter((row["base"]["state"], row["candidate"]["state"]) for row in items)
    report = {
        "schema_version": "grounded-qa-paired/1",
        "base_run": base,
        "candidate_run": candidate,
        "alignment": {
            "paired_samples": len(items),
            "same_dataset_version": same_version,
            "candidate_replays_base": candidate_source == base_run_id,
            "common_prediction_source": common_source,
            "review_source_run_ids": review_runs,
            "same_profile": base["config"].get("profile") == candidate["config"].get("profile"),
            "same_implementation": base["config"].get("implementation_hash") == candidate["config"].get("implementation_hash"),
            "paired_input_response_hash": digest([(row["sample_id"], row["input_hash"], row["response_hash"]) for row in items]),
        },
        "metrics": _metrics(items, base, candidate),
        "transitions": [
            {"base_state": before, "candidate_state": after, "count": counts[(before, after)]}
            for before in STATES for after in STATES if counts[(before, after)]
        ],
        "items": items,
        "disagreement_examples": [
            row for row in items if _has_disagreement(row)
        ][:10],
        "scope_notes": [
            "一致率以双方均有通过或不通过判定的样本为分母。",
            "人工复核使用两次运行及其共同回答来源的最新匹配记录。冲突标签参与覆盖统计，暂不进入一致率。",
            "生成时延及 token 来自归档回答。复评新增生成用量为零，Judge 用量按可查归档统计。",
            "失败重试可能增加实际调用量，归档中的 Judge 输出只保留最后一次。",
        ],
    }
    verification_runs = {
        lane: {key: run["config"][key] for key in ("verification", "evaluation_source_run_id", "evaluation_source_sha256")}
        for lane, run in (("base", base), ("candidate", candidate)) if is_verification(run["config"])
    }
    if verification_runs:
        report["verification_runs"] = verification_runs
        report["scope_notes"].append("归档差额核验沿用来源裁判输出，本次新增生成和裁判调用均为零。")
    if any("judge_archive" in run["config"] for run in (base, candidate)):
        report["scope_notes"].append("导入的 E7 记录保留实验当时的 API 用量与延迟，工作台导入新增调用为零。")
    return report


def _has_disagreement(row):
    base, candidate, review = row["base"]["state"], row["candidate"]["state"], row["review"]
    human_disagrees = base in DECISIONS and review["status"] in DECISIONS and base != review["status"]
    return base != candidate or review["conflict"] or human_disagrees
