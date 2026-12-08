"""Runtime record validation and content identity for grounded text QA."""

import hashlib
import io
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict


ROLE_SPLITS = {
    "sft_train": frozenset({"train"}),
    "reference_qa": frozenset({"reference"}),
    "eval_input": frozenset({"tune", "feedback", "model_test", "judge", "transfer"}),
}
ANSWER_ROLES = {"sft_train", "reference_qa"}

RECORD_FIELDS = frozenset({"sample_id", "product_id", "split", "question", "context", "source", "task"})
SOURCE_FIELDS = frozenset({"kind", "dataset", "revision"})
EVIDENCE_FIELDS = frozenset({"evidence_id", "text"})
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


class Evidence(TypedDict):
    evidence_id: str
    text: str


class Source(TypedDict):
    kind: str
    dataset: str
    revision: str


class Sample(TypedDict):
    sample_id: str
    product_id: str
    split: str
    question: str
    context: list[Evidence]
    source: Source
    task: str


class TrainRecord(Sample):
    answer: str


class Verdict(TypedDict):
    status: Literal["pass", "fail", "unresolved"]
    reason: str
    evidence_ids: list[str]


@dataclass(frozen=True)
class DomainProfile:
    identifier: str
    source_file: str
    rule_response: Callable[[Sample], str]
    evaluate: Callable[[Sample, str], Verdict]


def canonical_json(value: Any) -> str:
    """Serialize JSON values with a stable representation across platforms."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _check_keys(value: Any, expected: frozenset[str], location: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{location} 必须是 JSON 对象")
    missing = expected - value.keys()
    extra = value.keys() - expected
    if missing or extra:
        raise ValueError(f"{location} 的字段无效，缺少 {sorted(missing)}，额外 {sorted(extra, key=str)}")


def _check_text(value: Any, location: str, *, identifier: bool = False) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location} 必须是非空文本")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{location} 包含无效的 Unicode 字符") from exc
    if identifier and IDENTIFIER.fullmatch(value) is None:
        raise ValueError(f"{location} 必须是 1–128 位字母、数字、句点、连字符或下划线，且以字母或数字开头")


def _validate_record(record: Any, role: str, location: str) -> None:
    required = RECORD_FIELDS | {"answer"} if role in ANSWER_ROLES else RECORD_FIELDS
    _check_keys(record, required, location)
    for field in ("sample_id", "product_id", "task"):
        _check_text(record[field], f"{location}.{field}", identifier=True)
    if not isinstance(record["split"], str) or record["split"] not in ROLE_SPLITS[role]:
        raise ValueError(f"{location}.split 必须是 {', '.join(sorted(ROLE_SPLITS[role]))} 之一")
    _check_text(record["question"], f"{location}.question")
    if role in ANSWER_ROLES:
        _check_text(record["answer"], f"{location}.answer")
    _check_keys(record["source"], SOURCE_FIELDS, f"{location}.source")
    for field in sorted(SOURCE_FIELDS):
        _check_text(record["source"][field], f"{location}.source.{field}")
    if not isinstance(record["context"], list) or not record["context"]:
        raise ValueError(f"{location}.context 必须是非空的证据对象数组")
    evidence_ids = set()
    for index, evidence in enumerate(record["context"]):
        evidence_location = f"{location}.context[{index}]"
        _check_keys(evidence, EVIDENCE_FIELDS, evidence_location)
        _check_text(evidence["evidence_id"], f"{evidence_location}.evidence_id", identifier=True)
        _check_text(evidence["text"], f"{evidence_location}.text")
        if evidence["evidence_id"] in evidence_ids:
            raise ValueError(f"{evidence_location}.evidence_id 在同一条样本内重复")
        evidence_ids.add(evidence["evidence_id"])


def validate_dataset(records: Any, role: str) -> list[dict[str, Any]]:
    """Validate runtime fields, unique samples and product/evidence split boundaries."""
    if not isinstance(role, str) or role not in ROLE_SPLITS:
        raise ValueError(f"未知运行数据角色 {role!r}，允许 {', '.join(sorted(ROLE_SPLITS))}")
    if not isinstance(records, list) or not records:
        raise ValueError("运行数据必须包含至少一条样本")
    sample_lines = {}
    product_locations = {}
    evidence_locations = {}
    for line, record in enumerate(records, start=1):
        location = f"第 {line} 行"
        _validate_record(record, role, location)
        sample_id = record["sample_id"]
        if sample_id in sample_lines:
            raise ValueError(f"{location} sample_id {sample_id!r} 与第 {sample_lines[sample_id]} 行重复")
        sample_lines[sample_id] = line

        product_id, split = record["product_id"], record["split"]
        first_split, first_location = product_locations.setdefault(product_id, (split, location))
        if first_split != split:
            raise ValueError(f"{location} 的产品组 {product_id!r} 与{first_location}处于不同 split")

        for evidence in record["context"]:
            evidence_id = evidence["evidence_id"]
            signature = (split, product_id, evidence["text"])
            first_signature, first_location = evidence_locations.setdefault(evidence_id, (signature, location))
            if first_signature != signature:
                raise ValueError(f"{location} 的证据 {evidence_id!r} 与{first_location}的内容或产品归属冲突")
    return records


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"重复 JSON 字段 {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"无效 JSON 常量 {value}")


def parse_dataset(data: bytes, role: str) -> list[dict[str, Any]]:
    """Parse strict UTF-8 JSONL and validate it before registration."""
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("数据必须采用 UTF-8 编码") from exc
    records = []
    for line_number, line in enumerate(io.StringIO(decoded), start=1):
        try:
            record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"第 {line_number} 行 JSON 无效，{exc}") from exc
        records.append(record)
    return validate_dataset(records, role)


def read_dataset(path: str | Path, role: str) -> list[dict[str, Any]]:
    return parse_dataset(Path(path).read_bytes(), role)


def require_disjoint(first, second):
    def identity_groups(records):
        return {
            "sample_id": {record["sample_id"] for record in records},
            "product_id": {record["product_id"] for record in records},
            "evidence_id": {evidence["evidence_id"] for record in records for evidence in record["context"]},
        }

    right = identity_groups(second)
    for kind, ids in identity_groups(first).items():
        overlap = ids & right[kind]
        if overlap:
            raise ValueError(f"数据快照的 {kind} 重叠：{', '.join(sorted(overlap)[:5])}")
