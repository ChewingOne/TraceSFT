"""Pinned TAT-QA transfer fixtures and an independent numeric smoke scorer."""

import csv
import io
import json
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from urllib.request import urlopen

from thesis_system.contracts import digest, validate_dataset


REVISION = "870accc41953dcde885aabeb963d94aabdc0fbc3"
SOURCE_SHA256 = "c4d08418359c1d76468dec420ee748a37f48c06b63cb8ec2766f19d5d314b597"
SOURCE_URL = f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{REVISION}/dataset_raw/tatqa_dataset_test_gold.json"
SOURCE_SIZE = 2_167_546
SOURCE = {"kind": "public", "dataset": "TAT-QA", "revision": REVISION}
TASK = "grounded_numeric"
SELECTION_VERSION = "tatqa-smoke/1"
FORMAL_SELECTION_VERSION = "tatqa-held-out/1"
SCORER_VERSION = "tatqa-numeric/1"
ANSWER_TYPES = ("arithmetic", "count")
MAX_CONTEXT_CHARACTERS = 4500
SCALES = {"": Decimal(1), "thousand": Decimal(1000), "million": Decimal(1000000), "billion": Decimal(1000000000)}
ATTRIBUTION = {
    "title": "TAT-QA: A Question Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
    "authors": ["Fengbin Zhu", "Wenqiang Lei", "Youcheng Huang", "Chao Wang", "Shuo Zhang", "Jiancheng Lv", "Fuli Feng", "Tat-Seng Chua"],
    "publication": "ACL-IJCNLP 2021",
    "citation_url": "https://aclanthology.org/2021.acl-long.254/",
    "source_url": SOURCE_URL,
    "source_revision": REVISION,
    "source_sha256": SOURCE_SHA256,
    "source_split": "test_gold",
    "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "changes": "Selected a small stratified subset, rendered full tables as TSV, assigned evidence identifiers, and separated evaluation labels from runtime inputs.",
}

_CITATION = re.compile(r"\[[A-Za-z0-9][A-Za-z0-9._-]*\]")
_ANSWER_LABEL = re.compile(r"^(?:final\s+answer|answer|最终答案|最终回答|答案)\s*[:：]\s*", re.I)
_NUMBER = re.compile(
    r"\s*(?P<opening>\()?\s*(?P<sign>[+-]?)\s*(?:\$\s*)?"
    r"(?P<value>(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+))\s*"
    r"(?P<scale>%|percent|thousand|million|billion)?\s*(?P<closing>\))?\s*",
    re.I,
)


def _check_source(data: bytes) -> None:
    if len(data) != SOURCE_SIZE or sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("TAT-QA 来源文件与锁定版本的大小或 SHA-256 不一致。")


def fetch_source() -> bytes:
    with urlopen(SOURCE_URL, timeout=30) as response:
        data = response.read(SOURCE_SIZE + 1)
    _check_source(data)
    return data


def _context(document: dict) -> list[dict[str, str]]:
    table = document["table"]
    prefix = f"tatqa-{table['uid'][:12]}"
    rendered = io.StringIO()
    writer = csv.writer(rendered, delimiter="\t", lineterminator="\n")
    writer.writerows(table["table"])
    evidence = [{"evidence_id": f"{prefix}-table", "text": "Table (TSV)\n" + rendered.getvalue()}]
    evidence.extend(
        {"evidence_id": f"{prefix}-p{paragraph['order']}", "text": paragraph["text"]}
        for paragraph in sorted(document["paragraphs"], key=lambda row: row["order"])
        if paragraph["text"].strip()
    )
    return evidence


def _rank(seed: str, question_id: str) -> bytes:
    return sha256(f"{SELECTION_VERSION}/{seed}/{question_id}".encode("utf-8")).digest()


def _select(candidates, count: int, used_contexts: set[str], seed: str):
    pools = {
        answer_type: iter(sorted(candidates[answer_type], key=lambda row: _rank(seed, row[1]["uid"])))
        for answer_type in ANSWER_TYPES
    }
    selected = []
    for index in range(count):
        answer_type = ANSWER_TYPES[index % len(ANSWER_TYPES)]
        for context_id, question, evidence in pools[answer_type]:
            if context_id not in used_contexts:
                used_contexts.add(context_id)
                selected.append((context_id, question, evidence))
                break
        else:
            raise ValueError(f"TAT-QA 剩余独立上下文不足以抽取 {answer_type} 样本。")
    return selected


def _sample(context_id: str, question: dict, evidence: list[dict], split: str) -> dict:
    return {
        "sample_id": f"tatqa-{question['uid']}",
        "product_id": f"tatqa-{context_id}",
        "split": split,
        "question": question["question"],
        "context": evidence,
        "source": dict(SOURCE),
        "task": TASK,
    }


def _candidates(data: bytes):
    _check_source(data)
    documents = json.loads(data, parse_float=Decimal)
    candidates = {answer_type: [] for answer_type in ANSWER_TYPES}
    for document in documents:
        evidence = _context(document)
        length = sum(len(row["text"]) + len(row["evidence_id"]) for row in evidence)
        for question in document["questions"]:
            answer_type = question["answer_type"]
            if answer_type in candidates and length + len(question["question"]) <= MAX_CONTEXT_CHARACTERS:
                candidates[answer_type].append((document["table"]["uid"], question, evidence))
    return candidates


def _oracle_row(sample, question):
    return {
        "sample_id": sample["sample_id"], "input_hash": digest(sample), "value": str(question["answer"]),
        "scale": question["scale"], "answer_type": question["answer_type"],
    }


def build_fixture(data: bytes, count: int = 10, reference_count: int = 10) -> dict:
    """Build disjoint evaluation prompts, reference candidates and private labels."""
    if any(type(size) is not int or not 2 <= size <= 20 for size in (count, reference_count)):
        raise ValueError("TAT-QA 评测题和参考候选数量各须为 2 至 20。")
    candidates = _candidates(data)

    used_contexts: set[str] = set()
    evaluation, oracle = [], []
    for context_id, question, evidence in _select(candidates, count, used_contexts, "evaluation"):
        sample = _sample(context_id, question, evidence, "transfer")
        evaluation.append(sample)
        oracle.append(_oracle_row(sample, question))

    reference = []
    for context_id, question, evidence in _select(candidates, reference_count, used_contexts, "reference"):
        sample = _sample(context_id, question, evidence, "reference")
        scale = {"": "", "percent": "%"}.get(question["scale"], f" {question['scale']}")
        reference.append({**sample, "answer": f"Final answer: {question['answer']}{scale}"})

    return {
        "eval": validate_dataset(evaluation, "eval_input"),
        "reference": reference,
        "oracle": oracle,
        "attribution": {
            **ATTRIBUTION,
            "selection_version": SELECTION_VERSION,
            "evaluation_count": len(evaluation),
            "reference_count": len(reference),
            "max_rendered_characters": MAX_CONTEXT_CHARACTERS,
        },
    }


def build_held_out_fixture(data: bytes, *, arithmetic=60, count=20, exclude_products=()) -> dict:
    """Sample by task before inference, without reusing any default demo context."""
    limits = {"count": count, "arithmetic": arithmetic}
    if any(type(value) is not int or value < 1 for value in limits.values()):
        raise ValueError("两类冻结题目各至少需要一条。")
    candidates = _candidates(data)
    demo = build_fixture(data)
    excluded = {sample["product_id"] for sample in demo["eval"] + demo["reference"]} | set(exclude_products)
    used = set(excluded)
    evaluation, oracle = [], []
    for answer_type, limit in limits.items():
        ranked = sorted(candidates[answer_type], key=lambda row: sha256(
            f"{FORMAL_SELECTION_VERSION}/{answer_type}/{row[1]['uid']}".encode("utf-8")
        ).digest())
        selected = 0
        for context_id, question, evidence in ranked:
            product = f"tatqa-{context_id}"
            if product in used:
                continue
            used.add(product)
            sample = _sample(context_id, question, evidence, "model_test")
            evaluation.append(sample)
            oracle.append(_oracle_row(sample, question))
            selected += 1
            if selected == limit:
                break
        if selected != limit:
            raise ValueError(f"符合长度和隔离条件的 {answer_type} 题仅有 {selected} 条。")
    return {
        "eval": validate_dataset(evaluation, "eval_input"), "oracle": oracle,
        "selection": {
            **ATTRIBUTION, "selection_version": FORMAL_SELECTION_VERSION, "counts_by_type": limits,
            "excluded_product_ids": sorted(excluded), "max_rendered_characters": MAX_CONTEXT_CHARACTERS,
        },
    }


def parse_numeric_response(text: str) -> tuple[Decimal, str] | None:
    """Parse a labeled final line or a stand-alone numeric reply."""
    lines = []
    for line in text.splitlines():
        clean = _CITATION.sub("", line).strip().replace("**", "").replace("`", "").replace("−", "-")
        clean = re.sub(r"^(?:[-#]+\s+)", "", clean.strip())
        if clean:
            lines.append(clean)
    labeled = [_ANSWER_LABEL.sub("", line) for line in lines if _ANSWER_LABEL.match(line)]
    if len(labeled) == 1:
        candidate = labeled[0]
    elif not labeled and len(lines) == 1:
        candidate = lines[0]
    else:
        return None
    candidate = re.sub(r"^(?:about|approximately)\s+", "", candidate.strip(), flags=re.I).rstrip(".。")
    match = _NUMBER.fullmatch(candidate)
    if match is None or bool(match["opening"]) != bool(match["closing"]) or (match["opening"] and match["sign"]):
        return None
    value = Decimal(match["value"].replace(",", ""))
    if match["sign"] == "-" or match["opening"]:
        value = -value
    scale = (match["scale"] or "").lower()
    return value, "percent" if scale == "%" else scale


def _score_item(item: dict, gold: dict) -> dict:
    if item.get("input_hash") != gold["input_hash"]:
        raise ValueError(f"TAT-QA 答案与本次输入指纹不一致：{gold['sample_id']}")
    expected = Decimal(gold["value"])
    expected_scale = gold["scale"]
    answer_type = gold["answer_type"]
    if not expected.is_finite() or expected_scale not in {*SCALES, "percent"} or answer_type not in ANSWER_TYPES:
        raise ValueError(f"TAT-QA 私有评分标签不合法：{gold['sample_id']}")
    result = {"sample_id": gold["sample_id"], "answer_type": answer_type, "expected": str(expected), "expected_scale": expected_scale}
    prediction = item.get("result") or {}
    response = prediction.get("response")
    if not isinstance(response, str) or not response.strip():
        return {**result, "status": "unresolved", "reason": "预测未完成"}
    if prediction.get("provider_metrics", {}).get("finish_reason") == "length":
        return {**result, "status": "unresolved", "reason": "生成达到长度上限"}
    parsed = parse_numeric_response(response)
    if parsed is None:
        return {**result, "status": "unresolved", "reason": "未提取到唯一的最终数值"}

    actual, actual_scale = parsed
    result.update(actual=str(actual), actual_scale=actual_scale)
    if expected_scale == "percent" or actual_scale == "percent":
        if expected_scale != actual_scale:
            if not actual_scale:
                return {**result, "status": "unresolved", "reason": "百分比回答缺少可识别单位"}
            return {**result, "status": "fail", "reason": "数值单位不一致"}
        distance = abs(actual - expected)
        tolerance = Decimal("0.01")
    else:
        tolerance = Decimal(0) if answer_type == "count" else Decimal("0.01") * SCALES[expected_scale]
        if expected_scale and not actual_scale and abs(actual - expected) <= Decimal("0.01"):
            return {**result, "status": "unresolved", "reason": "回答省略了数值的数量级"}
        distance = abs(actual * SCALES[actual_scale] - expected * SCALES[expected_scale])

    matched = distance <= tolerance
    return {**result, "status": "pass" if matched else "fail", "reason": "归一化数值一致" if matched else "归一化数值不一致"}


def _indexed(rows, kind: str) -> dict:
    indexed = {}
    for row in rows:
        sample_id = row["sample_id"]
        if sample_id in indexed:
            raise ValueError(f"{kind}存在重复的样本 ID：{sample_id}")
        indexed[sample_id] = row
    return indexed


def _metrics(items: list[dict]) -> dict:
    counts = Counter(item["status"] for item in items)
    total = len(items)
    return {
        "total": total,
        "pass": counts["pass"],
        "fail": counts["fail"],
        "unresolved": counts["unresolved"],
        "coverage": (counts["pass"] + counts["fail"]) / total if total else None,
        "correct_over_total": counts["pass"] / total if total else None,
    }


def score_predictions(report: dict, oracle_rows: list[dict]) -> dict:
    """Score an exported evaluation run in a separate step using its private sidecar."""
    try:
        predictions = _indexed(report["items"], "预测报告")
        gold = _indexed(oracle_rows, "私有评分数据")
        if not gold or predictions.keys() != gold.keys():
            raise ValueError("预测报告与 TAT-QA 私有评分数据未覆盖相同的样本。")
        items = [_score_item(predictions[sample_id], gold[sample_id]) for sample_id in sorted(gold)]
    except (KeyError, TypeError, InvalidOperation) as exc:
        raise ValueError(f"TAT-QA 评分输入格式无效：{exc}") from exc
    return {
        "scorer_version": SCORER_VERSION,
        "scope": "stratified_numeric_integration_only",
        "source": dict(SOURCE),
        "run_id": report.get("run", {}).get("run_id"),
        "metrics": {
            **_metrics(items),
            "by_answer_type": {
                answer_type: _metrics([item for item in items if item["answer_type"] == answer_type])
                for answer_type in ANSWER_TYPES
            },
        },
        "items": items,
    }
