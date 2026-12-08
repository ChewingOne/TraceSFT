"""Audit frozen answers against the published TAT-QA numbers and paragraph locations."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from thesis_system.contracts import digest, parse_dataset
from thesis_system.evaluation import CITATION
from thesis_system.tatqa import SCORER_VERSION, score_predictions


def checked_bytes(path, expected_hash):
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected_hash:
        raise ValueError(f"文件与冻结指纹不符：{path}")
    return content


def audit(evaluation, source):
    protocol = json.loads((evaluation / "protocol.json").read_bytes())
    if protocol["scorer_version"] != SCORER_VERSION:
        raise ValueError("当前数值评分器版本与冻结协议不符。")
    runtime = checked_bytes(evaluation / "runtime/eval.jsonl", protocol["runtime_file_sha256"])
    samples = {row["sample_id"]: row for row in parse_dataset(runtime, "eval_input")}
    gold = checked_bytes(evaluation / "private_oracle/numeric_gold.jsonl", protocol["gold_file_sha256"])
    rules = json.loads((evaluation / "rules-run.json").read_bytes())
    scored = score_predictions(rules, [json.loads(line) for line in gold.splitlines()])["items"]
    labels = {row["sample_id"]: row["status"] for row in scored}
    answers = {row["sample_id"]: row["result"]["response"] for row in rules["items"]}
    paired = json.loads((evaluation / "paired.json").read_bytes())["items"]
    if (len(paired) != len(samples) or {row["sample_id"] for row in paired} != samples.keys()
            or labels.keys() != samples.keys()):
        raise ValueError("归档回答、数值标签和配对报告的样本不一致。")

    documents = json.loads(checked_bytes(source, protocol["selection"]["source_sha256"]))
    questions = {f"tatqa-{q['uid']}": (doc["table"]["uid"], q)
                 for doc in documents for q in doc["questions"]}
    passed = Counter()
    paragraph_cases = hit_cases = matched_refs = cited_refs = gold_refs = 0
    for row in paired:
        sample_id = row["sample_id"]
        sample, answer = samples[sample_id], answers[sample_id]
        if (digest(sample) != row["input_hash"] or answer != row["response"]
                or sha256(answer.encode("utf-8")).hexdigest() != row["response_hash"]):
            raise ValueError(f"配对结果与归档输入或原回答不一致：{sample_id}")
        if row["candidate"]["state"] == "pass":
            passed[labels[sample_id]] += 1

        context_id, question = questions[sample_id]
        if sample["product_id"] != f"tatqa-{context_id}" or sample["question"] != question["question"]:
            raise ValueError(f"问题与公开源不一致：{sample_id}")
        if not question["rel_paragraphs"]:
            continue
        prefix = f"tatqa-{context_id[:12]}-p"
        expected = {f"{prefix}{order}" for order in question["rel_paragraphs"]}
        available = {part["evidence_id"] for part in sample["context"] if part["evidence_id"].startswith(prefix)}
        if not expected.issubset(available):
            raise ValueError(f"公开段落标签无法映射到本题资料：{sample_id}")
        cited = set(CITATION.findall(answer)) & available
        overlap = cited & expected
        paragraph_cases += 1
        hit_cases += bool(overlap)
        matched_refs += len(overlap)
        cited_refs += len(cited)
        gold_refs += len(expected)

    return {
        "answers": len(scored),
        "numeric_status": Counter(labels.values()),
        "unresolved_reasons": Counter(row["reason"] for row in scored if row["status"] == "unresolved"),
        "numeric_status_among_hybrid_passes": passed,
        "paragraph_locations": {
            "questions_labeled_by_source": paragraph_cases,
            "questions_with_any_hit": hit_cases,
            "matched_question_paragraph_pairs": matched_refs,
            "valid_cited_question_paragraph_pairs": cited_refs,
            "source_labeled_question_paragraph_pairs": gold_refs,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=Path(".thesis/formal/evaluation"))
    parser.add_argument("--source", type=Path, default=Path(".thesis/public/private_oracle/upstream.json"))
    args = parser.parse_args()
    print(json.dumps(audit(args.evaluation, args.source), ensure_ascii=False, indent=2))
