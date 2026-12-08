"""Frozen SFT data, public-source import and private numeric scoring labels."""

from __future__ import annotations

import csv
import io
import json
import math
import re
import unicodedata
from dataclasses import replace
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

from thesis_system import PROJECT_ROOT
from thesis_system.engine import monetary_difference, tatqa
from thesis_system.engine.contracts import canonical_json, digest, require_disjoint, validate_dataset
from thesis_system.sft import training
from thesis_system.storage.store import atomic_write, jsonl


PROTOCOL_SCHEMA = "sft-protocol/1"
SELECTION_VERSION = "tatqa-sft/1"
NEAR_DUPLICATE_CHECK = {"version": "context-word-shingles/1", "shingle_width": 3, "minimum_shingles": 8, "jaccard": 0.9}
TARGETS = {
    "unit_confusion": (
        "适用于冻结标签标出的货币金额或百分比题。明确写成另一单位族计一次目标错误。"
        "省略单位、无法提取数值及生成失败记为待定。分母为所有适用问题。"
    ),
    "year_column": (
        "适用于冻结标签包含经证据核实的错误年份候选值的题。"
        "答成这些候选值且数值评分为错计一次目标错误。分母为所有适用问题。"
    ),
}
TATQA_SOURCE = "tatqa"
TATQA_FILES = {
    "train": (12_845_647, "2df6e722cdbaaa37efcbfb280f5c9a15be29a6ec18f618ef936fe63cc6d07c69"),
    "dev": (1_637_431, "8da095a819af6db3c14877c6df2d4d29960e41d1a63dd1fa853507bd2a616af5"),
    "test_gold": (tatqa.SOURCE_SIZE, tatqa.SOURCE_SHA256),
}
HISTORICAL_INPUTS = (
    ".thesis/formal/evaluation/runtime/eval.jsonl",
    ".thesis/holdout-40/runtime/eval.jsonl",
    ".thesis/public/runtime/eval.jsonl",
    ".thesis/public/runtime/reference.jsonl",
)
_SPLITS = {"train": "train", "dev": "feedback", "test": "model_test"}
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_AMOUNT = re.compile(r"\b(?:amounts?|revenue|sales|costs?|cash|assets?|income|value|expense|debt|tax|capital|profits?|balance)\b", re.I)
_PERCENT = re.compile(r"%|\b(?:percentage|percent)\b", re.I)


def _read_jsonl(path):
    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("JSON 对象包含重复字段。")
        return result

    def invalid_constant(value):
        raise ValueError(f"无效 JSON 常量 {value}。")

    try:
        source = path.decode("utf-8") if isinstance(path, bytes) else Path(path).read_text(encoding="utf-8")
        return [
            json.loads(line, object_pairs_hook=unique_keys, parse_constant=invalid_constant)
            for line in io.StringIO(source)
        ]
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"JSONL 无法读取：{path}。{exc}") from exc


def _json_value(value):
    return (canonical_json(value) + "\n").encode("utf-8")


def _save_bytes(path, content):
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f"已归档的 SFT 记录内容不一致：{path}")
    if not path.exists():
        atomic_write(path, content)


def _save_record(store, category, record_id, payload):
    path = store.root / "sft" / category / f"{record_id}.json"
    _save_bytes(path, _json_value(payload))


def _read_record(store, category, record_id, prefix):
    if not isinstance(record_id, str) or re.fullmatch(prefix + r"[0-9a-f]{64}", record_id) is None:
        raise ValueError("SFT 记录标识无效。")
    path = store.root / "sft" / category / f"{record_id}.json"
    if not path.is_file():
        raise ValueError(f"SFT 记录不存在：{record_id}")
    record = json.loads(path.read_bytes())
    if record_id != prefix + digest(record):
        raise ValueError(f"SFT 记录指纹校验失败：{record_id}")
    return record



def _source_url(source_split):
    return f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{tatqa.REVISION}/dataset_raw/tatqa_dataset_{source_split}.json"


def _source_description(source_split):
    size, checksum = TATQA_FILES[source_split]
    return {"split": source_split, "url": _source_url(source_split), "sha256": checksum, "bytes": size}


def _public_source(cache_dir, source_split):
    metadata = _source_description(source_split)
    cache_dir = Path(cache_dir)
    candidates = [cache_dir / name for name in (
        f"{tatqa.REVISION}-{source_split}.json",
        f"tatqa_dataset_{source_split}.json",
        f"{source_split}.json",
    )]
    path = next((path for path in candidates if path.is_file()), candidates[0])
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(metadata["url"], timeout=30) as response:
            data = response.read(metadata["bytes"] + 1)
        if len(data) == metadata["bytes"] and sha256(data).hexdigest() == metadata["sha256"]:
            atomic_write(path, data)
    if len(data) != metadata["bytes"] or sha256(data).hexdigest() != metadata["sha256"]:
        raise ValueError(f"TAT-QA {source_split} 文件与锁定版本的大小或 SHA-256 不一致。")
    return json.loads(data, parse_float=Decimal)


def research_sources(scenario, *, cache_dir, preview_count=3):
    """Look up the verified source catalog and preview released validation records."""
    if not isinstance(scenario, str) or not scenario.strip():
        raise ValueError("场景必须为非空文本。")
    if type(preview_count) is not int or not 1 <= preview_count <= 10:
        raise ValueError("公开源预览条数须为 1 至 10。")
    matched = re.search(
        r"金融|财务|财报|报表|TAT[- ]?QA|financ|accounting|annual report|earnings|fiscal",
        scenario, re.I,
    )
    if not matched:
        return {
            "scenario": scenario, "candidates": [], "next": "upload",
            "missing": ["原始证据材料", "训练答案", "带有输入指纹的开发集和测试集评测标签"],
        }

    # Previews use development data. Their exact context groups are excluded
    # from automatically selected runs by the selection policy below.
    previews = _preview_documents(_public_source(cache_dir, "dev"))[:preview_count]
    return {
        "scenario": scenario,
        "candidates": [{
            "source_id": TATQA_SOURCE, "name": "TAT-QA", "revision": tatqa.REVISION,
            "attribution": {key: tatqa.ATTRIBUTION[key] for key in
                            ("title", "authors", "publication", "citation_url", "license", "license_url")},
            "files": [_source_description(split) for split in TATQA_FILES],
            "language": "en", "task": "grounded_numeric",
            "evidence_fields": ["table.table", "paragraphs[].text"],
            "label_fields": ["questions[].answer", "questions[].scale", "questions[].derivation"],
            "examples": [_preview_sample(document) for document in previews],
        }],
    }


def _preview_documents(documents):
    return [document for document in documents if any(question["answer_type"] in tatqa.ANSWER_TYPES
                                                       for question in document["questions"])][:10]


def _preview_sample(document):
    question = next(q for q in document["questions"] if q["answer_type"] in tatqa.ANSWER_TYPES)
    return {
        "source_split": "dev", "context_id": document["table"]["uid"], "question": question["question"],
        "answer": str(question["answer"]), "scale": question["scale"],
        "table_excerpt": document["table"]["table"][:3],
        "paragraph_excerpt": document["paragraphs"][0]["text"][:240],
    }


def _context_signatures(records):
    contexts = {}
    for record in records:
        texts = tuple(item["text"] for item in record["context"])
        contexts.setdefault((record["product_id"], texts), record)
    return [_context_signature(record) for record in contexts.values()]


def _context_signature(record):
    text = "\n".join(item["text"] for item in record["context"])
    words = tuple(_WORD.findall(unicodedata.normalize("NFKC", text).casefold()))
    return record["product_id"], digest(words), frozenset(zip(words, words[1:], words[2:]))


class _ContextIndex:
    def __init__(self, signatures=()):
        self.products = set()
        self.exact = {}
        self.shingles = []
        for signature in signatures:
            self.add(signature)

    def add(self, signature):
        product, exact, shingles = signature
        self.products.add(product)
        self.exact[exact] = product
        if len(shingles) >= NEAR_DUPLICATE_CHECK["minimum_shingles"]:
            self.shingles.append((product, shingles))

    def conflict(self, signature):
        product, exact, shingles = signature
        if product in self.products:
            return product, "product_id"
        if exact in self.exact:
            return self.exact[exact], "normalized_context"
        if len(shingles) >= NEAR_DUPLICATE_CHECK["minimum_shingles"]:
            for other, other_shingles in self.shingles:
                threshold = NEAR_DUPLICATE_CHECK["jaccard"]
                if min(len(shingles), len(other_shingles)) < threshold * max(len(shingles), len(other_shingles)):
                    continue
                common = len(shingles & other_shingles)
                if common >= threshold * (len(shingles) + len(other_shingles) - common):
                    return other, "near_duplicate_context"
        return None


def check_split_isolation(splits, *, history=()):
    """Reject shared sample/evidence/group identifiers and near-duplicate material."""
    checked = []
    index = _ContextIndex(_context_signatures(history))
    for split, records in splits.items():
        for previous in (*checked, history):
            require_disjoint(records, previous)
        signatures = _context_signatures(records)
        for signature in signatures:
            conflict = index.conflict(signature)
            if conflict:
                raise ValueError(f"{split} 的上下文组 {signature[0]} 与 {conflict[0]} 冲突（{conflict[1]}）。")
        for signature in signatures:
            index.add(signature)
        checked.append(records)


def _format_answer(value, scale, evidence_ids):
    suffix = "%" if scale == "percent" else f" {scale}" if scale else ""
    citations = " ".join(f"[{evidence_id}]" for evidence_id in evidence_ids)
    return f"Final answer: {Decimal(value):f}{suffix}\nEvidence: {citations}"


def _reference_rows(question, sample):
    gold = tatqa._oracle_row(sample, question)
    target_errors = []
    if question["scale"] == "percent" or (
        question["answer_type"] != "count" and _AMOUNT.search(question["question"])
        and not _PERCENT.search(question["question"])
        and question["scale"] in {"thousand", "million", "billion"}
    ):
        target_errors.append("unit_confusion")
    gold["unit_confusion_applicable"] = "unit_confusion" in target_errors
    gold["target_errors"] = target_errors
    trace = _year_alternatives(sample, gold)
    if trace:
        gold["year_alternatives"], gold["year_evidence"] = trace
        target_errors.append("year_column")
    supporting = []
    if "table" in question["answer_from"]:
        supporting.append(sample["context"][0]["evidence_id"])
    for part in sample["context"][1:]:
        if part["evidence_id"].rsplit("-p", 1)[-1] in question["rel_paragraphs"]:
            supporting.append(part["evidence_id"])
    if not supporting:
        supporting = [sample["context"][0]["evidence_id"]]
    return gold, supporting


def _year_alternatives(sample, gold):
    """Locate a two-year monetary operand pair and a supported substitute year."""
    verifier = monetary_difference
    target = verifier._question_target(sample["question"])
    if target is None or gold["scale"] not in tatqa.SCALES:
        return None
    table = sample["context"][0]
    if not table["text"].startswith("Table (TSV)\n"):
        return None
    _, reason, trace = verifier._find_operands(table, sample["context"], target)
    if reason != "recomputed":
        return None
    official_value = Decimal(gold["value"]) * tatqa.SCALES[gold["scale"]]
    if abs(Decimal(trace["difference"]) * tatqa.SCALES[trace["scale"]] - official_value) > (
        verifier.TOLERANCE * tatqa.SCALES[gold["scale"]]
    ):
        return None

    rows = list(csv.reader(io.StringIO(table["text"].split("\n", 1)[1]), delimiter="\t", strict=True))
    years = sorted({
        year for row in rows if row
        for _, year in (verifier._year_columns(row, target) or ())
    } - {target.first, target.second})
    alternatives = []
    for year in years:
        for wrong_target in (replace(target, first=year), replace(target, second=year)):
            _, wrong_reason, wrong_trace = verifier._find_operands(table, sample["context"], wrong_target)
            if wrong_reason != "recomputed" or wrong_trace["tsv_row"] != trace["tsv_row"]:
                continue
            value, scale = wrong_trace["difference"], wrong_trace["scale"]
            if abs(Decimal(value) * tatqa.SCALES[scale] - official_value) <= (
                verifier.TOLERANCE * tatqa.SCALES[gold["scale"]]
            ):
                continue
            alternatives.append({
                "value": value, "scale": scale, "year": year, "evidence_id": table["evidence_id"],
                "before_year": wrong_target.first, "after_year": wrong_target.second,
                "reason": f"表格第 {trace['tsv_row']} 行。以 {year} 年列代替所问年份后复算得 {value} {scale}。",
            })
    return (alternatives, trace) if alternatives else None


def _choose_tatqa(documents, split, count, blocked):
    pools = {"year_column": [], "unit_confusion": [], "other": []}
    for document in documents:
        evidence = tatqa._context(document)
        length = sum(len(part["text"]) + len(part["evidence_id"]) for part in evidence)
        for question in document["questions"]:
            if (question["answer_type"] not in tatqa.ANSWER_TYPES
                    or length + len(question["question"]) > tatqa.MAX_CONTEXT_CHARACTERS):
                continue
            sample = tatqa._sample(document["table"]["uid"], question, evidence, _SPLITS[split])
            gold, evidence_ids = _reference_rows(question, sample)
            labels = gold["target_errors"]
            category = ("year_column" if "year_column" in labels else
                        "unit_confusion" if labels else "other")
            pools[category].append((sample, gold, evidence_ids, question["derivation"]))
    for rows in pools.values():
        rows.sort(key=lambda item: digest([SELECTION_VERSION, split, item[0]["sample_id"]]))
    ranked = {category: iter(rows) for category, rows in pools.items()}
    runtime, oracle = [], []
    own_contexts = _ContextIndex()
    while len(runtime) < count and ranked:
        for category in tuple(ranked):
            for sample, gold, evidence_ids, derivation in ranked[category]:
                signature = _context_signature(sample)
                if blocked.conflict(signature) or own_contexts.conflict(signature):
                    continue
                own_contexts.add(signature)
                if split == "train":
                    sample = {**sample, "answer": _format_answer(gold["value"], gold["scale"], evidence_ids)}
                    gold = {**gold, "evidence_ids": evidence_ids, "derivation": derivation}
                runtime.append(sample)
                oracle.append(gold)
                break
            else:
                del ranked[category]
            if len(runtime) == count:
                break
    if len(runtime) != count:
        raise ValueError(f"TAT-QA {split} 仅有 {len(runtime)} 个满足分组隔离条件的数值问答。")
    return sorted(runtime, key=lambda row: row["sample_id"]), sorted(oracle, key=lambda row: row["sample_id"])


def _read_history(exclude_paths):
    paths = [Path(path) for path in exclude_paths]
    samples, references = [], []
    for path in paths:
        records = _read_jsonl(path)
        role = "reference_qa" if records and "answer" in records[0] else "eval_input"
        samples.extend(validate_dataset(records, role))
        resolved = path.resolve()
        displayed = str(resolved.relative_to(PROJECT_ROOT) if resolved.is_relative_to(PROJECT_ROOT) else resolved)
        references.append({"path": displayed, "sha256": sha256(path.read_bytes()).hexdigest()})
    return samples, references


def import_tatqa(store, *, cache_dir, confirm, train_count=32, dev_count=12, test_count=20, exclude_paths=None):
    """Import the locked official splits after an operator confirms the source."""
    if confirm != TATQA_SOURCE:
        raise ValueError("请先查看 TAT-QA 来源和样例，再确认导入 tatqa。")
    counts = {"train": train_count, "dev": dev_count, "test": test_count}
    if any(type(count) is not int or not 1 <= count <= 5000 for count in counts.values()):
        raise ValueError("每个切分的样本数须为 1 至 5000。")
    if exclude_paths is None:
        candidates = (PROJECT_ROOT / name for name in HISTORICAL_INPUTS)
        exclude_paths = [path for path in candidates if path.is_file()]
    history, historical_sources = _read_history(exclude_paths)
    inputs = {}
    oracles = {}
    official_dev = _public_source(cache_dir, "dev")
    preview_history = [
        {"product_id": "tatqa-" + document["table"]["uid"], "context": tatqa._context(document)}
        for document in _preview_documents(official_dev)
    ]
    blocked = _ContextIndex(_context_signatures([*history, *preview_history]))
    for split, documents in (
        ("test", _public_source(cache_dir, "test_gold")),
        ("dev", official_dev),
        ("train", _public_source(cache_dir, "train")),
    ):
        inputs[split], oracles[split] = _choose_tatqa(documents, split, counts[split], blocked)
        for signature in _context_signatures(inputs[split]):
            blocked.add(signature)
    check_split_isolation(inputs, history=history)
    datasets = {}
    for split in _SPLITS:
        dataset = store.register_bytes(jsonl(inputs[split]), "sft_train" if split == "train" else "eval_input")
        datasets[split] = {
            key: dataset[key] for key in ("dataset_id", "role", "schema_version", "snapshot_hash", "record_count", "splits")
        }
    manifest = {
        "selection_version": SELECTION_VERSION, "source_id": TATQA_SOURCE,
        "revision": tatqa.REVISION, "license": tatqa.ATTRIBUTION["license"],
        "license_url": tatqa.ATTRIBUTION["license_url"], "sources": [_source_description(split) for split in TATQA_FILES],
        "attribution": {key: tatqa.ATTRIBUTION[key] for key in ("title", "authors", "publication", "citation_url")},
        "counts": counts, "excluded_history": historical_sources, "datasets": datasets,
        "excluded_preview_contexts": sorted(row["product_id"] for row in preview_history),
        "oracle_sha256": {split: digest(rows) for split, rows in oracles.items()},
    }
    import_id = "sfti_" + digest(manifest)
    oracle_paths = {}
    for split, rows in oracles.items():
        path = store.root / "sft" / "private_oracle" / import_id / f"{split}.jsonl"
        _save_bytes(path, jsonl(rows))
        oracle_paths[split] = str(path)
    _save_record(store, "imports", import_id, manifest)
    return {**manifest, "import_id": import_id, "oracle_paths": oracle_paths}


def _oracle_rows(rows_or_path, records, *, training=False):
    rows = _read_jsonl(rows_or_path) if isinstance(rows_or_path, (str, Path, bytes)) else rows_or_path
    if not isinstance(rows, list) or not rows:
        raise ValueError("评测标签必须是非空 JSONL 数据。")
    expected = {
        record["sample_id"]: digest({key: value for key, value in record.items() if key != "answer"})
        for record in records
    }
    checked = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("每条评测标签须为 JSON 对象。")
        sample = row.get("sample_id")
        if (not isinstance(sample, str) or sample not in expected or sample in checked
                or row.get("input_hash") != expected[sample]):
            raise ValueError(f"评分标签的样本 ID 或输入指纹无效：{sample!r}")
        try:
            value = Decimal(str(row["value"]))
        except (KeyError, InvalidOperation, ValueError) as exc:
            raise ValueError(f"评分标签缺少数值：{sample}") from exc
        if not value.is_finite() or row.get("scale") not in (*tatqa.SCALES, "percent") or row.get("answer_type") not in tatqa.ANSWER_TYPES:
            raise ValueError(f"评分标签的数值、单位或题型无效：{sample}")
        labels = row.get("target_errors", [])
        if not isinstance(labels, list) or any(not isinstance(label, str) or not label.strip() for label in labels):
            raise ValueError(f"目标错误标签无效：{sample}")
        if len(set(labels)) != len(labels):
            raise ValueError(f"目标错误标签重复：{sample}")
        alternatives = row.get("year_alternatives", [])
        if not isinstance(alternatives, list) or ("year_column" in labels and not alternatives):
            raise ValueError(f"冻结的年份误选候选值缺失或无效：{sample}")
        for alternative in alternatives:
            try:
                if (not isinstance(alternative, dict) or not Decimal(str(alternative["value"])).is_finite()
                        or alternative.get("scale") not in (*tatqa.SCALES, "percent")):
                    raise ValueError
            except (KeyError, InvalidOperation, TypeError, ValueError) as exc:
                raise ValueError(f"冻结的年份误选候选值无效：{sample}") from exc
        if training and (not isinstance(row.get("evidence_ids", []), list)
                         or any(not isinstance(x, str) for x in row.get("evidence_ids", []))):
            raise ValueError(f"训练复核证据标识无效：{sample}")
        checked[sample] = {**row, "value": str(value)}
    if not training and checked.keys() != expected.keys():
        raise ValueError("评测输入的样本与私有标签必须逐一对应。")
    return [checked[sample] for sample in sorted(checked)]


def freeze_protocol(store, *, scenario, train_id, dev_id, test_id, dev_gold, test_gold, targets, generation,
                    judge=None, history=(), source=None, import_id=None, train_gold=None,
                    primary_target="unit_confusion", max_non_target_drop=0.05):
    """Freeze the scoring rules and disjoint input snapshots before training and diagnosis."""
    from thesis_system.engine.sft_compare import scoring_identity, validate_target_labels

    if not isinstance(scenario, str) or not scenario.strip():
        raise ValueError("场景必须为非空文本。")
    if (not isinstance(targets, dict) or not targets or
            any(not isinstance(key, str) or not key.strip() or not isinstance(value, str) or not value.strip()
                for key, value in targets.items()) or targets.keys() - TARGETS.keys()):
        raise ValueError("目标错误必须给出非空的类别及其判定和分母定义。")
    if primary_target not in targets or type(max_non_target_drop) not in {int, float} or (
        not math.isfinite(max_non_target_drop) or not 0 <= max_non_target_drop <= 1
    ):
        raise ValueError("主目标和非目标正确率最大降幅必须在协议允许范围内。")
    if source is not None and (not isinstance(source, dict) or not source):
        raise ValueError("数据来源须为非空 JSON 对象。")
    if not isinstance(generation, dict) or not generation:
        raise ValueError("必须冻结生成设置。")
    if judge is not None and not isinstance(judge, dict):
        raise ValueError("裁判配置须为 JSON 对象。")
    datasets = {split: store.get_dataset(dataset_id)
                for split, dataset_id in zip(_SPLITS, (train_id, dev_id, test_id), strict=True)}
    records = {}
    for split, dataset in datasets.items():
        if (dataset["role"] != ("sft_train" if split == "train" else "eval_input") or
                set(dataset["splits"]) != {_SPLITS[split]}):
            raise ValueError(f"{split} 快照角色或切分无效。")
        records[split] = store.read_records(dataset["dataset_id"])
    historical, exclusions = _read_history(history)
    check_split_isolation(records, history=historical)
    gold = {
        "dev": _oracle_rows(dev_gold, records["dev"]),
        "test": _oracle_rows(test_gold, records["test"]),
    }
    if import_id is not None:
        imported = _read_record(store, "imports", import_id, "sfti_")
        if any(datasets[split]["dataset_id"] != imported["datasets"][split]["dataset_id"] for split in _SPLITS):
            raise ValueError("冻结快照与公开源导入记录不一致。")
        train_gold = store.root / "sft" / "private_oracle" / import_id / "train.jsonl"
        for split, rows in gold.items():
            if digest(rows) != imported["oracle_sha256"][split]:
                raise ValueError(f"{split} 评测标签与公开源导入记录不一致。")
        exclusions = imported["excluded_history"]
    if train_gold is not None:
        gold["train"] = _oracle_rows(train_gold, records["train"], training=True)
        if import_id is not None and digest(gold["train"]) != imported["oracle_sha256"]["train"]:
            raise ValueError("训练样本的复核标签与公开源导入记录不一致。")
    for split in ("dev", "test"):
        rows = gold[split]
        validate_target_labels(records[split], rows)
        unknown = {label for row in rows for label in row.get("target_errors", [])} - TARGETS.keys()
        if unknown:
            raise ValueError(f"评测目标错误尚未在协议中定义：{', '.join(sorted(unknown))}")
    frozen_datasets = {
        split: {key: dataset[key] for key in ("dataset_id", "role", "snapshot_hash", "record_count", "splits")}
        for split, dataset in datasets.items()
    }
    body = {
        "schema_version": PROTOCOL_SCHEMA, "scenario": scenario.strip(), "datasets": frozen_datasets,
        "near_duplicate_check": NEAR_DUPLICATE_CHECK, "historical_exclusions": exclusions,
        "targets": targets, "target_errors": sorted(targets), "generation": generation,
        "source": source or {"kind": "upload"}, "import_id": import_id,
        "primary_target": primary_target, "max_non_target_drop": max_non_target_drop,
        "judge": judge if judge is not None else {"backend": "numeric_only"},
        "scoring": scoring_identity(), "scorer_version": tatqa.SCORER_VERSION,
        "prompt_version": training.SFT_PROMPT_VERSION,
        "scorer_sha256": sha256(Path(tatqa.__file__).read_bytes()).hexdigest(),
        "oracle_sha256": {split: digest(rows) for split, rows in gold.items()},
    }
    protocol_id = "sftp_" + digest(body)
    for split, rows in gold.items():
        path = store.root / "sft" / "private_oracle" / protocol_id / f"{split}.jsonl"
        _save_bytes(path, jsonl(rows))
    _save_record(store, "protocols", protocol_id, body)
    return {**body, "protocol_id": protocol_id}


def load_protocol(store, protocol_id):
    protocol = _read_record(store, "protocols", protocol_id, "sftp_")
    for dataset in protocol["datasets"].values():
        stored = store.get_dataset(dataset["dataset_id"])
        if any(stored[key] != value for key, value in dataset.items()):
            raise ValueError(f"冻结的快照信息已变化：{dataset['dataset_id']}")
        store.read_records(dataset["dataset_id"])
    return {**protocol, "protocol_id": protocol_id}


def read_protocol_gold(store, protocol_id, split):
    split = {"feedback": "dev", "model_test": "test"}.get(split, split)
    if split not in {"dev", "test"}:
        raise ValueError("评测标签只能读取开发集或最终测试集。")
    protocol = load_protocol(store, protocol_id)
    records = store.read_records(protocol["datasets"][split]["dataset_id"])
    path = store.root / "sft" / "private_oracle" / protocol_id / f"{split}.jsonl"
    rows = _oracle_rows(path, records)
    if protocol["oracle_sha256"][split] != digest(rows):
        raise ValueError(f"{split} 私有评分标签的指纹与冻结协议不一致。")
    return rows


def list_protocols(store):
    directory = store.root / "sft" / "protocols"
    return [load_protocol(store, path.stem) for path in sorted(directory.glob("sftp_*.json"))]


def read_training_gold(store, protocol_id):
    protocol = load_protocol(store, protocol_id)
    expected = protocol["oracle_sha256"].get("train")
    if expected is None:
        return []
    records = store.read_records(protocol["datasets"]["train"]["dataset_id"])
    path = store.root / "sft" / "private_oracle" / protocol_id / "train.jsonl"
    rows = _oracle_rows(path, records, training=True)
    if expected != digest(rows):
        raise ValueError("训练用复核标签的指纹与冻结协议不一致。")
    return rows
