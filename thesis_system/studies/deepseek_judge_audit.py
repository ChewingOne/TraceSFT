"""Audit the two archived E7 cohorts offline and replay the frozen E6 verifier."""

import json
from collections import Counter
from hashlib import sha256
from math import comb
from pathlib import Path

from thesis_system import monetary_difference
from thesis_system.contracts import digest, parse_dataset, require_disjoint
from thesis_system.studies.deepseek_judge_study import file_hash, indexed, load_checkpoint, read_json


def audit_cohort(output, runtime):
    protocol = read_json(output / "protocol.json")
    summary = read_json(output / "summary.json")
    paired = indexed(read_json(output / "paired.json"))
    bindings = indexed(protocol["cases"])
    samples = parse_dataset(runtime.read_bytes(), "eval_input")
    if (file_hash(runtime) != protocol["source_hashes"]["eval.jsonl"]
            or indexed(samples).keys() != bindings.keys() or bindings.keys() != paired.keys()
            or summary["protocol_hash"] != digest(protocol)):
        raise ValueError("样本集合或归档指纹不符。")
    for sample in samples:
        key = sample["sample_id"]
        pair, binding = paired[key], bindings[key]
        observation = load_checkpoint(output, {"binding": binding}, summary["protocol_hash"])
        if (any(pair[field] != value for field, value in binding.items())
                or digest(sample) != binding["input_hash"]
                or sha256(pair["response"].encode()).hexdigest() != binding["response_hash"]
                or not observation or pair["remote_observation"] != observation
                or pair["deepseek"] != observation["state"]):
            raise ValueError(f"逐题记录与冻结输入或 API 检查点不一致：{key}")
    known_errors = [r for r in paired.values() if r["numeric_status"] == "fail"]
    stopped = sum(r["local"] == "pass" and r["deepseek"] != "pass" for r in known_errors)
    introduced = sum(r["local"] != "pass" and r["deepseek"] == "pass" for r in known_errors)
    discordant = stopped + introduced
    # Exact two-sided McNemar test, conditional on discordant pairs.
    tail = sum(comb(discordant, k) for k in range(min(stopped, introduced) + 1))
    stats = {
        "known_errors": len(known_errors), "removed_false_acceptances": stopped,
        "new_false_acceptances": introduced,
        "mcnemar_exact_two_sided_p": min(1.0, 2 * tail / 2**discordant) if discordant else 1.0,
    }
    return stats, samples, paired


def main():
    e1, samples1, _ = audit_cohort(Path(".thesis/deepseek-judge-e1"),
                                   Path(".thesis/formal/evaluation/runtime/eval.jsonl"))
    e6, samples6, paired = audit_cohort(Path(".thesis/deepseek-judge-e6"),
                                        Path(".thesis/holdout-40/runtime/eval.jsonl"))
    require_disjoint(samples1, samples6)
    original = read_json(Path(".thesis/holdout-40-run/protocol.json"))
    if file_hash(Path(monetary_difference.__file__)) != original["code_sha256"]["monetary_difference.py"]:
        raise ValueError("当前差额核验器与原 E6 冻结版本不同。")
    evidence = []
    for sample in samples6:
        row = paired[sample["sample_id"]]
        result = monetary_difference.overlay_difference(sample, row["response"], row["deepseek"])
        if result["question_matched"]:
            evidence.append({"sample_id": sample["sample_id"], "numeric_status": row["numeric_status"],
                             "deepseek": row["deepseek"], **result})
    report = {
        "comparison": "paired false acceptance among numerically incorrect answers, one context per item",
        "E1": e1, "E6": e6,
        "post_hoc_E6_verifier_replay": {
            "question_matches": len(evidence), "applicable": sum(x["applicable"] for x in evidence),
            "triggered": sum(x["triggered"] for x in evidence),
            "applicable_api_verdicts": dict(Counter(x["deepseek"] for x in evidence if x["applicable"])),
            "changed": sum(x["state"] != x["deepseek"] for x in evidence), "cases": evidence,
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
