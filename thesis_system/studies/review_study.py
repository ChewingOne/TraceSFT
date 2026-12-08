"""Prepare a blinded 20-case calibration packet and separate programmatic anchors."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from thesis_system.contracts import digest
from thesis_system.store import Store, atomic_write, jsonl
from thesis_system.tatqa import score_predictions


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _collect(store, report, truths, label_origin):
    questions = {row["sample_id"]: row for row in store.read_records(report["run"]["dataset_id"])}
    truth = {row["sample_id"]: row for row in truths}
    if truth.keys() != {row["sample_id"] for row in report["items"]}:
        raise ValueError("校准运行和参考标签的样本不一致。")
    for item in report["items"]:
        sample = questions[item["sample_id"]]
        if digest(sample) != item["input_hash"]:
            raise ValueError("校准样本输入指纹不一致。")
        answer = item["result"]["response"]
        packet = {
            "run_id": report["run"]["run_id"], "sample_id": item["sample_id"],
            "input_hash": item["input_hash"], "response_hash": sha256(answer.encode("utf-8")).hexdigest(),
            "question": sample["question"], "context": sample["context"], "answer_to_review": answer,
        }
        yield packet, {"sample_id": item["sample_id"], "label_origin": label_origin, **truth[item["sample_id"]]}


def build_calibration(workspace, output):
    workspace, output = Path(workspace), Path(output)
    store = Store(workspace / "state")
    reports = workspace / "system-validation"
    public = _read(reports / "public-rules.json")
    controlled = _read(reports / "controlled-run.json")
    if controlled["run"]["config"]["provider"] != "fixture-defect":
        raise ValueError("校准坏例需要确定的受控来源。")
    public_gold_path = workspace / "public" / "private_oracle" / "gold.jsonl"
    public_gold = [json.loads(line) for line in public_gold_path.read_text(encoding="utf-8").splitlines()]
    public_truth = score_predictions(public, public_gold)["items"]
    controlled_truth = [{
        "sample_id": item["sample_id"], "status": "fail", "reason": "预设替换使原回答违背该样本的可核验约束。",
    } for item in controlled["items"]]
    pairs = [
        *_collect(store, public, public_truth, "external_public_numeric_scoring"),
        *_collect(store, controlled, controlled_truth, "scripted_known_defect"),
    ]
    if len(pairs) != 20:
        raise ValueError("校准包应该恰含公开 10 条和受控 10 条。")
    pairs.sort(key=lambda pair: sha256(f"calibration/1/{pair[0]['sample_id']}".encode("utf-8")).digest())
    queue = jsonl([packet for packet, _ in pairs])
    anchors = jsonl([label for _, label in pairs])
    summary = {
        "trial_cases": len(pairs), "public_cases": len(public_truth), "controlled_cases": len(controlled_truth),
        "anchor_counts": dict(Counter(label["status"] for _, label in pairs)),
        "queue_sha256": sha256(queue).hexdigest(), "anchor_sha256": sha256(anchors).hexdigest(),
        "needs_review": [label["sample_id"] for _, label in pairs if label["status"] == "unresolved"],
        "label_scope": "programmatic calibration anchors only; no claim of human annotation",
    }
    atomic_write(output / "blind_review" / "calibration.jsonl", queue)
    atomic_write(output / "private_oracle" / "calibration_anchors.jsonl", anchors)
    atomic_write(output / "summary.json", (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(".thesis"))
    parser.add_argument("--out", type=Path, default=Path(".thesis/formal/review"))
    args = parser.parse_args()
    print(json.dumps(build_calibration(args.workspace, args.out), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
