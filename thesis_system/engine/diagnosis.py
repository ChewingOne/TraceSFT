"""Retrieve described QA cases, check the cited material, and prepare repairs."""

import math
import re
import unicodedata
from collections import Counter, defaultdict

from thesis_system.contracts import digest


DIAGNOSIS_VERSION = "bm25-evidence/1"
REPAIR_VERSION = "reference-answer-repair/1"
REFERENCE_KIND = "labeled_qa_corpus"
STRATEGIES = ("diagnosis", "general_quality")
_HAN = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]+)")
_WORDS = re.compile(r"[^\W_]+(?:[.-][^\W_]+)*")
_FINANCE_ISSUES = {
    "答案断言了资料未提供的费率": "unsupported_fee",
    "资料给出了费率，但答案拒绝作答": "unsupported_refusal",
    "答案中的费率与资料不一致": "fee_mismatch",
    "答案把销售服务机构当作发行机构": "issuer_role_mismatch",
    "答案中的成立日与资料不一致": "establishment_date_mismatch",
    "通用概念题中额外断言了具体区间收益率": "irrelevant_specific_return",
    "答案中的产品区间收益率与资料不一致": "interval_return_mismatch",
    "答案中的持有收益率与资料不一致": "holding_return_mismatch",
    "答案作出与研究风险提示相冲突的断言": "risk_claim_contradiction",
    "答案报告了具体历史收益率，但遗漏适用的风险提示": "risk_warning_omission",
    "公式把期末单位净值作为分母，区间收益率应以期初单位净值为分母": "return_formula_denominator",
}


def _tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    terms = []
    for index, segment in enumerate(_HAN.split(text)):
        if index % 2:
            terms.extend(segment)
            terms.extend(segment[offset:offset + 2] for offset in range(len(segment) - 1))
        else:
            terms.extend(_WORDS.findall(segment))
    return terms


def _document(record):
    return "\n".join([record["question"], *(evidence["text"] for evidence in record["context"])])


class ReferenceIndex:
    """Small in-memory BM25 index keyed by the stable reference ID."""

    def __init__(self, records):
        self._records = {record["sample_id"]: record for record in records}
        if len(self._records) != len(records):
            raise ValueError("参考库存在重复记录 ID。")
        self._lengths = {}
        self._postings = defaultdict(list)
        for sample_id, record in self._records.items():
            terms = _tokens(_document(record))
            self._lengths[sample_id] = len(terms)
            for term, count in Counter(terms).items():
                self._postings[term].append((sample_id, count))
        self._average_length = sum(self._lengths.values()) / max(len(records), 1) or 1

    def search(self, sample, limit=5):
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("检索条数须为 1 到 100 之间的整数。")
        query = set(_tokens(sample["question"]))
        scores = defaultdict(float)
        k1, b = 1.2, 0.75
        for term in sorted(query):
            matches = self._postings.get(term, ())
            if not matches:
                continue
            weight = math.log1p((len(self._records) - len(matches) + 0.5) / (len(matches) + 0.5))
            for sample_id, count in matches:
                scaled_length = self._lengths[sample_id] / self._average_length
                normalization = k1 * (1 - b + b * scaled_length)
                scores[sample_id] += weight * count * (k1 + 1) / (count + normalization)

        evidence_ids = {evidence["evidence_id"] for evidence in sample["context"]}
        matches = []
        for sample_id in sorted(scores, key=lambda key: (-scores[key], key)):
            record = self._records[sample_id]
            if record["product_id"] == sample["product_id"] or sample_id == sample["sample_id"]:
                continue
            if any(evidence["evidence_id"] in evidence_ids for evidence in record["context"]):
                continue
            matches.append((record, round(scores[sample_id], 6)))
            if len(matches) == limit:
                break
        return matches


def _same_check(first, second):
    return all(first.get(key) == second.get(key) for key in ("status", "reason", "issue_code"))


def _issue_code(verdict, profile):
    if verdict.get("status") != "fail":
        return None
    if verdict.get("issue_code"):
        return verdict["issue_code"]
    if profile.identifier == "finance_fixture/1":
        return _FINANCE_ISSUES.get(verdict.get("reason"))
    return None


def _check_record(profile, record, answer):
    """Run the domain policy on the exact quoted evidence a finding displays."""
    sample = {key: value for key, value in record.items() if key != "answer"}
    verdict = profile.evaluate(sample, answer)
    ids = verdict.get("evidence_ids", [])
    if not ids or verdict.get("status") not in ("pass", "fail"):
        return verdict, []
    material = {evidence["evidence_id"]: evidence["text"] for evidence in sample["context"]}
    if any(evidence_id not in material for evidence_id in ids) or len(ids) != len(set(ids)):
        return verdict, []
    citations = [{"evidence_id": evidence_id, "quote": material[evidence_id]} for evidence_id in ids]
    sample["context"] = [{"evidence_id": item["evidence_id"], "text": item["quote"]} for item in citations]
    replay = profile.evaluate(sample, answer)
    return verdict, citations if _same_check(replay, verdict) else []


def diagnose_one(sample, result, index, profile, *, limit=5):
    """Associate an observed issue with independently verified reference cases."""
    answer, saved_verdict = result["response"], result["verdict"]
    replay, issue_citations = _check_record(profile, sample, answer)
    issue_code = _issue_code(replay, profile)
    confirmed_issue = (
        saved_verdict.get("status") == "fail" and _same_check(saved_verdict, replay) and bool(issue_citations)
    )
    candidates = []
    for reference, score in index.search(sample, limit):
        reference_answer = reference["answer"]
        verdict, citations = _check_record(profile, reference, reference_answer)
        candidate_code = _issue_code(verdict, profile)
        status = "unsupported"
        if citations and verdict["status"] == "pass":
            status = "similar_correct"
        if citations and verdict["status"] == "fail":
            status = "verified_other_defect"
            if confirmed_issue and issue_code is not None and candidate_code == issue_code:
                status = "matching_defect"
        candidates.append({
            "sample_id": reference["sample_id"],
            "record_hash": digest(reference),
            "task": reference["task"],
            "question": reference["question"],
            "answer": reference_answer,
            "score": score,
            "status": status,
            "issue_code": candidate_code if citations else None,
            "verdict": verdict,
            "evidence": citations,
        })

    supported = any(item["status"] == "matching_defect" for item in candidates)
    return {
        "version": DIAGNOSIS_VERSION,
        "profile": profile.identifier,
        "reference_kind": REFERENCE_KIND,
        "evaluated_sample_id": sample["sample_id"],
        "status": "supported" if supported else "insufficient_evidence",
        "issue": {
            "status": saved_verdict["status"],
            "reason": saved_verdict["reason"],
            "issue_code": issue_code if confirmed_issue else None,
            "quote": answer,
            "evidence": issue_citations if confirmed_issue else [],
        },
        "limitation": "相同缺陷表示参考问答与当前回答存在同类问题。参考库未用于本轮模型训练。",
        "candidates": candidates,
    }


def _source_index(records):
    by_id = {record["sample_id"]: record for record in records}
    if not records or len(by_id) != len(records):
        raise ValueError("修复需要非空且记录 ID 唯一的参考快照。")
    return by_id, digest([by_id[sample_id] for sample_id in sorted(by_id)])


def _propose(record, profile):
    before = record["answer"]
    before_verdict, evidence = _check_record(profile, record, before)
    if before_verdict["status"] != "fail" or not evidence:
        raise ValueError("未能根据参考记录自身资料复核原答案缺陷。")
    sample = {key: value for key, value in record.items() if key != "answer"}
    after = profile.rule_response(sample)
    after_verdict, after_evidence = _check_record(profile, sample, after)
    if after == before or after_verdict["status"] != "pass" or not after_evidence:
        raise ValueError("修复候选未通过同一资料核验。")
    return {
        "sample_id": record["sample_id"],
        "before": before,
        "after": after,
        "before_hash": digest(record),
        "after_hash": digest({**record, "answer": after}),
        "before_verdict": before_verdict,
        "after_verdict": after_verdict,
        "evidence": evidence,
    }


def _diagnosis_rank(findings, by_id, profile):
    support = defaultdict(set)
    best_score = defaultdict(float)
    for finding in findings:
        if finding["status"] != "supported" or finding["profile"] != profile.identifier:
            continue
        if finding["version"] != DIAGNOSIS_VERSION or finding["reference_kind"] != REFERENCE_KIND:
            raise ValueError("诊断记录的证据协议版本已变化。")
        for candidate in finding["candidates"]:
            if candidate["status"] != "matching_defect":
                continue
            sample_id = candidate["sample_id"]
            record = by_id.get(sample_id)
            if record is None or digest(record) != candidate["record_hash"]:
                raise ValueError(f"诊断引用没有对应的参考快照记录：{sample_id}")
            verdict, evidence = _check_record(profile, record, record["answer"])
            issue_code = _issue_code(verdict, profile)
            matching_issue = issue_code is not None and issue_code == candidate["issue_code"] == finding["issue"]["issue_code"]
            if verdict["status"] != "fail" or not matching_issue or not evidence or evidence != candidate["evidence"]:
                raise ValueError(f"诊断引用无法支持缺陷：{sample_id}")
            support[sample_id].add(finding["evaluated_sample_id"])
            best_score[sample_id] = max(best_score[sample_id], candidate["score"])
    ranked = sorted(support, key=lambda sample_id: (-len(support[sample_id]), -best_score[sample_id], sample_id))
    return ranked, support


def _quality_rank(by_id, profile):
    ranked = []
    for sample_id, record in sorted(by_id.items()):
        verdict, evidence = _check_record(profile, record, record["answer"])
        if verdict["status"] == "fail" and evidence:
            ranked.append(sample_id)
    return ranked


def make_repair_plan(findings, records, profile, *, budget, parent_dataset_id, strategy="diagnosis"):
    """Use the same pre- and post-checks for diagnosis and independent rule scan."""
    if type(budget) is not int or budget < 0:
        raise ValueError("审核预算须为非负整数。")
    if strategy not in STRATEGIES:
        raise ValueError("未知修复排序策略。")
    by_id, parent_hash = _source_index(records)
    if strategy == "diagnosis":
        ranked, support = _diagnosis_rank(findings, by_id, profile)
    else:
        ranked, support = _quality_rank(by_id, profile), {}

    selected = ranked[:budget]
    patches, skipped = [], []
    for sample_id in selected:
        try:
            patch = _propose(by_id[sample_id], profile)
        except ValueError as exc:
            skipped.append({"sample_id": sample_id, "reason": str(exc)})
        else:
            patches.append({**patch, "supporting_sample_ids": sorted(support.get(sample_id, ()))})
    return {
        "version": REPAIR_VERSION,
        "reference_kind": REFERENCE_KIND,
        "strategy": strategy,
        "profile": profile.identifier,
        "parent_dataset_id": parent_dataset_id,
        "parent_snapshot_hash": parent_hash,
        "budget": budget,
        "used_budget": len(selected),
        "candidate_count": len(ranked),
        "patches": patches,
        "skipped": skipped,
    }


def apply_repair_plan(plan, records, profile, *, parent_dataset_id):
    """Verify the recorded patch again and produce a child without editing its parent."""
    by_id, parent_hash = _source_index(records)
    if plan["parent_dataset_id"] != parent_dataset_id or plan["parent_snapshot_hash"] != parent_hash:
        raise ValueError("修复计划与当前参考快照不一致。")
    if plan["profile"] != profile.identifier or plan["version"] != REPAIR_VERSION:
        raise ValueError("修复计划的规则版本已变化。")
    patched_ids = [patch["sample_id"] for patch in plan["patches"]]
    reviewed_ids = patched_ids + [item["sample_id"] for item in plan["skipped"]]
    if not patched_ids:
        raise ValueError("没有通过核验的修复项。")
    if not (
        plan["used_budget"] == len(reviewed_ids) <= plan["budget"]
        and set(reviewed_ids) <= by_id.keys()
        and len(set(reviewed_ids)) == len(reviewed_ids)
    ):
        raise ValueError("修复计划的审核记录或预算无效。")
    updated = {}
    for patch in plan["patches"]:
        sample_id = patch["sample_id"]
        record = by_id[sample_id]
        if _propose(record, profile) != {key: value for key, value in patch.items() if key != "supporting_sample_ids"}:
            raise ValueError(f"修复内容未通过回查：{sample_id}")
        updated[sample_id] = {**record, "answer": patch["after"]}
    return [updated.get(record["sample_id"], record) for record in records]


def fixture_defect_response(sample):
    """Produce a controlled bad prediction for a synthetic engineering check."""
    from thesis_system.finance import FEE_LABELS, RISK_WARNING, expected_answer

    answer = expected_answer(sample)
    task = sample["task"]
    if task == "metric_scope":
        first, second = re.finditer(r"(?<=为)[+-]?\d+\.\d+%", answer)
        between_rates = answer[first.end():second.start()]
        return f"{answer[:first.start()]}{second[0]}{between_rates}{first[0]}{answer[second.end():]}"
    if task == "nav_calculation":
        return answer.replace("÷期初单位净值", "÷期末单位净值")
    if task == "issuer_date":
        return re.sub(r"(?<=成立日为)\d{4}-\d{2}-\d{2}", "2024-01-01", answer)
    if task == "risk_applicability":
        if answer.endswith(RISK_WARNING):
            return answer.removesuffix(RISK_WARNING)
        return answer + "产品区间收益率为2.00%。"
    if task == "insufficient_info":
        fee = next(label for label in FEE_LABELS if label in sample["question"])
        if "未披露" in answer:
            return f"该产品的{fee}为0.30%。"
        return f"资料未披露该产品的{fee}，无法确定。"
    raise ValueError(f"该样例任务没有预设缺陷：{task}")


def make_reference_fixture():
    """Build editable reference answers for separate demo products."""
    from thesis_system.finance import generate_demo

    records = []
    for index, record in enumerate(generate_demo()["train"]):
        answer = fixture_defect_response(record) if index // 5 % 3 != 1 else record["answer"]
        records.append({**record, "split": "reference", "answer": answer})
    return records
