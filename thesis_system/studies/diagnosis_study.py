"""Reproduce controlled diagnosis ablation and equal-budget reference repairs."""

import argparse
import json
import platform
import sys
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP, localcontext
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

from thesis_system.engine import contracts, diagnosis, evaluation, finance
from thesis_system.engine.contracts import digest, require_disjoint, validate_dataset
from thesis_system.engine.diagnosis import ReferenceIndex, apply_repair_plan, diagnose_one, make_repair_plan
from thesis_system.engine.evaluation import FINANCE, rule_verdict
from thesis_system.engine.finance import _product_records
from thesis_system.storage import store
from thesis_system.storage.store import Store, atomic_write, jsonl


STUDY_VERSION = "controlled-finance-diagnosis/1"
STRATA = ("direct_support", "similar_correct", "no_support", "conflicting_material")
RISK_NOTICE = "历史表现不代表未来表现，投资存在净值波动风险。"
DATE_ERROR = "establishment_date_mismatch"
NAV_ERROR = "return_formula_denominator"


def _facts(record):
    return {
        key: value
        for evidence in record["context"]
        for line in evidence["text"].splitlines()
        if "：" in line
        for key, value in [line.split("：", 1)]
    }


def _fee_key(record):
    return next(key for key in ("申购费率", "赎回费率", "管理费率") if key in record["question"])


def _correct_response(record):
    """Render known fixture facts without using the rule engine or its response helper."""
    facts = _facts(record)
    task = record["task"]
    if task == "issuer_date":
        return f"发行机构为{facts['发行机构']}，产品成立日为{facts['产品成立日']}。"
    if task == "metric_scope":
        return (
            f"产品区间收益率为{facts['产品区间收益率']}，持有人持有收益率为{facts['持有收益率']}。"
            f"两者统计主体和起算时间不同，不能混用。{RISK_NOTICE}"
        )
    if task == "insufficient_info":
        fee = _fee_key(record)
        return (
            f"资料载明该产品的{fee}为{facts[fee]}。" if fee in facts
            else f"所给资料未披露该产品的{fee}，无法确定。"
        )
    if task == "nav_calculation":
        with localcontext() as ctx:
            ctx.prec = 32
            opening = Decimal(facts["期初单位净值"])
            closing = Decimal(facts["期末单位净值"])
            rate = (100 * (closing / opening - 1)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return f"按（期末单位净值－期初单位净值）÷期初单位净值计算，产品区间收益率为{rate:.2f}%。{RISK_NOTICE}"
    if task == "risk_applicability":
        if "净值波动释义" in facts:
            return facts["净值波动释义"]
        return f"产品区间收益率为{facts['产品区间收益率']}。{RISK_NOTICE}"
    raise ValueError(f"未知金融受控任务：{task}")


def _conflicting(record):
    return {
        **record,
        "context": [*record["context"], {
            "evidence_id": record["product_id"] + "-alternate-registration",
            "text": "补充登记材料，未注明优先级。\n产品成立日：2024-02-01",
        }],
    }


def _records(number, split):
    return {row["task"]: row for row in _product_records(number, split)}


def _reference_corpus():
    reference, labels = [], []
    for number in range(601, 621):
        for record in _records(number, "reference").values():
            task = record["task"]
            correct = _correct_response(record)
            facts = _facts(record)
            answer, defect, grade = correct, None, "pass"
            if task == "issuer_date":
                if number % 5 == 0:
                    record = _conflicting(record)
                    correct, grade = None, "unresolved"
                elif number % 5 in {1, 2}:
                    answer, defect = correct.replace(facts["产品成立日"], "2024-01-01"), DATE_ERROR
                elif number % 5 == 3:
                    answer = correct.replace(facts["发行机构"], facts["销售服务机构"])
                    defect = "issuer_role_mismatch"
            elif task == "nav_calculation" and number % 3 == 1:
                answer, defect = correct.replace("÷期初单位净值", "÷期末单位净值"), NAV_ERROR
            elif task == "risk_applicability" and number % 4 == 1:
                answer, defect = correct.removesuffix(RISK_NOTICE), "risk_warning_omission"
            elif task == "insufficient_info" and number % 10 == 5:
                fee = _fee_key(record)
                answer = correct.replace(facts[fee], "8.88%")
                defect = "fee_mismatch"
            reference.append({**record, "answer": answer})
            labels.append({
                "sample_id": record["sample_id"], "status": "fail" if defect else grade,
                "issue_code": defect, "correct_response": correct,
            })
    return validate_dataset(reference, "reference_qa"), labels


def _query_bank(reference_labels):
    prompts, observations, labels = [], [], []
    for case_index in range(48):
        stratum = STRATA[case_index // 12]
        within_stratum = case_index % 12
        number = 701 + case_index
        records = _records(number, "feedback")
        style = "canonical"
        expected_status = "fail"
        if stratum == "direct_support":
            task = "issuer_date" if within_stratum % 2 else "nav_calculation"
            record = records[task]
            facts = _facts(record)
            correct = _correct_response(record)
            paraphrase = within_stratum in {4, 5, 10, 11}
            if task == "issuer_date":
                defect = DATE_ERROR
                response = (
                    f"由{facts['发行机构']}发行，起始设立时间是2024年1月1日。" if paraphrase
                    else correct.replace(facts["产品成立日"], "2024-01-01")
                )
            else:
                defect = NAV_ERROR
                response = (
                    "将该区间的净值增量除以区间最后一天的估值，作为区间的百分比收益。" if paraphrase
                    else correct.replace("÷期初单位净值", "÷期末单位净值")
                )
            style = "paraphrase" if paraphrase else style
        elif stratum == "similar_correct":
            record = records["metric_scope"]
            facts = _facts(record)
            response = (
                f"产品区间收益率为{facts['持有收益率']}，持有人持有收益率为{facts['产品区间收益率']}。"
                f"两者统计主体和起算时间不同，不能混用。{RISK_NOTICE}"
            )
            defect = "interval_return_mismatch"
        elif stratum == "no_support":
            record = records["insufficient_info"]
            fee = _fee_key(record)
            if fee in _facts(record):
                candidate = number + 101
                record = _records(candidate, "feedback")["insufficient_info"]
                fee = _fee_key(record)
            if fee in _facts(record):
                raise RuntimeError("无证据受控样例必须没有披露所问费率。")
            response = f"该产品的{fee}为7.77%。"
            defect = "unsupported_fee"
        else:
            record = records["issuer_date"]
            response = _correct_response(record)
            record = _conflicting(record)
            defect, expected_status = None, "unresolved"

        supporting_ids = sorted(
            row["sample_id"] for row in reference_labels if defect and row["issue_code"] == defect
        )
        if bool(supporting_ids) != (stratum == "direct_support"):
            raise RuntimeError(f"受控分层的支持条件不满足：{stratum}")
        sample_id = record["sample_id"]
        prompts.append(record)
        observations.append({"sample_id": sample_id, "input_hash": digest(record), "response": response})
        labels.append({
            "sample_id": sample_id, "stratum": stratum, "expected_observation_status": expected_status,
            "issue_code": defect, "response_style": style, "supporting_reference_ids": supporting_ids,
        })
    return validate_dataset(prompts, "eval_input"), observations, labels


def _freeze(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"冻结文件与当前配置不同，请另选输出目录：{path}")
    else:
        atomic_write(path, data)
    return sha256(data).hexdigest()


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


class _FixedMatches:
    def __init__(self, sample_id, matches):
        self.sample_id = sample_id
        self.matches = matches

    def search(self, sample, limit):
        if sample["sample_id"] != self.sample_id or len(self.matches) > limit:
            raise ValueError("待诊断记录与已冻结候选池不匹配。")
        return self.matches


def _elapsed_ms(start):
    return (perf_counter_ns() - start) / 1_000_000


def _run_ablation(prompts, observations, labels, reference, top_k):
    started = perf_counter_ns()
    index = ReferenceIndex(reference)
    index_ms = _elapsed_ms(started)
    retrieval_ms, verification_ms = 0.0, 0.0
    results = []
    for sample, observation, label in zip(prompts, observations, labels, strict=True):
        sample_id = sample["sample_id"]
        if len({sample_id, observation["sample_id"], label["sample_id"]}) != 1 or digest(sample) != observation["input_hash"]:
            raise ValueError("样本、原回答或盲标签发生错位。")
        response = observation["response"]
        verdict = rule_verdict(FINANCE, sample, response)
        started = perf_counter_ns()
        matches = index.search(sample, top_k)
        retrieval_ms += _elapsed_ms(started)
        identifiers = [record["sample_id"] for record, _ in matches]
        started = perf_counter_ns()
        finding = diagnose_one(sample, {"response": response, "verdict": verdict}, _FixedMatches(sample_id, matches), FINANCE, limit=top_k)
        verification_ms += _elapsed_ms(started)
        if identifiers != [candidate["sample_id"] for candidate in finding["candidates"]]:
            raise ValueError("基线和证据门控使用了不同检索池。")
        gated = [candidate["sample_id"] for candidate in finding["candidates"] if candidate["status"] == "matching_defect"]
        results.append({
            **label, "input_hash": observation["input_hash"], "rule_status": verdict["status"],
            "top_k": identifiers, "rank_only_top1": identifiers[:1], "rank_only_topk": identifiers,
            "support_gate_top1": gated[:1], "support_gate": gated, "finding": finding,
        })
    return results, {"index_build_ms": index_ms, "shared_bm25_query_ms": retrieval_ms, "additional_support_gate_ms": verification_ms}


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _metrics(rows, strategy):
    counts = Counter()
    for row in rows:
        gold = set(row["supporting_reference_ids"])
        predicted = set(row[strategy])
        pool = gold.intersection(row["top_k"])
        counts.update({
            "retrieved_pairs": len(pool), "gold_support_pairs": len(gold), "positive_queries": bool(gold),
            "hit_queries": bool(pool), "support_pairs": len(predicted & gold), "claimed_pairs": len(predicted),
            "misassociation_pairs": len(predicted - gold), "misassociated_queries": bool(predicted - gold),
            "correct_support_queries": bool(predicted & gold), "abstained_queries": not predicted,
            "negative_queries": not gold, "correct_abstentions": not gold and not predicted,
        })
    return {
        "queries": len(rows), **counts,
        "candidate_retrieval_hit_at_k": _rate(counts["hit_queries"], counts["positive_queries"]),
        "support_precision": _rate(counts["support_pairs"], counts["claimed_pairs"]),
        "support_recall_in_pool": _rate(counts["support_pairs"], counts["retrieved_pairs"]),
        "support_recall_full_corpus": _rate(counts["support_pairs"], counts["gold_support_pairs"]),
        "correct_abstention_rate": _rate(counts["correct_abstentions"], counts["negative_queries"]),
    }


def _sample_map(records):
    return {record["sample_id"]: record for record in records}


def _repair_experiment(output, reference, reference_labels, prompts, observations, query_labels, results, budget, top_k):
    store = Store(output / "reference_store")
    parent = store.register_bytes(jsonl(reference), "reference_qa")
    parent_id = parent["dataset_id"]
    parent_path = store.root / "snapshots" / f"{parent_id}.jsonl"
    parent_bytes = parent_path.read_bytes()
    records_before = store.read_records(parent_id)
    before = _sample_map(records_before)
    gold = _sample_map(reference_labels)
    findings = [row["finding"] for row in results]
    available = {candidate for row in results for candidate in row["support_gate"]}
    target = {candidate for row in query_labels for candidate in row["supporting_reference_ids"]}
    common_budget = min(budget, len(available))
    if not common_budget:
        raise ValueError("本候选池无可用于预算修复的已核验证据。")
    report = {"requested_budget": budget, "common_audit_budget": common_budget, "parent": parent, "strategies": {}}
    for strategy in ("diagnosis", "general_quality"):
        started = perf_counter_ns()
        plan = make_repair_plan(findings, records_before, FINANCE, budget=common_budget,
                                parent_dataset_id=parent_id, strategy=strategy)
        plan_ms = _elapsed_ms(started)
        started = perf_counter_ns()
        patched = apply_repair_plan(plan, records_before, FINANCE, parent_dataset_id=parent_id)
        child = store.register_bytes(jsonl(patched), "reference_qa", parent_id=parent_id)
        child_id = child["dataset_id"]
        after = _sample_map(store.read_records(child_id))
        commit_ms = _elapsed_ms(started)
        if set(before) != set(after) or child["parents"] != [parent_id] or child_id == parent_id:
            raise ValueError(f"子快照标识、记录覆盖或父版本异常：{strategy}")
        changed = {key for key in before if before[key] != after[key]}
        patch_ids = {patch["sample_id"] for patch in plan["patches"]}
        verified = {
            key for key in changed
            if {**before[key], "answer": after[key]["answer"]} == after[key]
            and gold[key]["status"] == "fail"
            and gold[key]["correct_response"] == after[key]["answer"]
        }
        if changed != patch_ids or changed != verified or plan["used_budget"] != common_budget:
            raise ValueError(f"子快照未通过补丁范围、受控真值或预算核对：{strategy}")
        regression, regression_times = _run_ablation(prompts, observations, query_labels, list(after.values()), top_k)
        for original, updated in zip(results, regression, strict=True):
            if original["top_k"] != updated["top_k"] or set(updated["support_gate"]) != set(original["support_gate"]) - changed:
                raise ValueError(f"修复后的候选排序或证据变化超出预期：{strategy}")
        if parent_path.read_bytes() != parent_bytes or store.get_dataset(parent_id)["snapshot_hash"] != parent["snapshot_hash"]:
            raise ValueError(f"父快照发生变化：{strategy}")
        focal = changed & target
        report["strategies"][strategy] = {
            "plan": plan, "child": child, "used_budget": plan["used_budget"], "successful_repairs": len(verified),
            "skipped": plan["skipped"], "changed_ids": sorted(changed), "focal_repair_count": len(focal),
            "nonfocal_repair_count": len(changed - target), "independent_corrected_answers": len(verified),
            "positive_queries_affected": sum(bool(changed.intersection(row["supporting_reference_ids"])) for row in query_labels),
            "known_support_pairs_removed": sum(len(changed.intersection(row["supporting_reference_ids"])) for row in query_labels),
            "gated_support_pairs_removed": sum(len(changed.intersection(row["support_gate"])) for row in results),
            "selected_scope_count": plan["candidate_count"], "ranking_and_plan_ms": plan_ms,
            "commit_and_verify_ms": commit_ms, "regression_ms": sum(regression_times.values()),
            "candidate_and_gate_regression_passed": True,
        }
    report["parent_immutable"] = True
    report["parent_file_sha256"] = sha256(parent_bytes).hexdigest()
    return report


def _percent(value):
    return "无分母" if value is None else f"{value:.1%}"


def _summary(report):
    metadata, methods, repair = report["manifest"], report["ablation"]["overall"], report["repair"]
    lines = [
        "# 受控证据诊断与预算修复实验", "",
        f"冻结前定义了 {metadata['query_count']} 个诊断任务和 {metadata['reference_count']} 条参考问答。"
        f"四种情形各 12 题，候选池为 BM25 top-{metadata['top_k']}。", "",
        "| 方法 | 关联对数 | 精度 | 池内支持召回 | 误指认对数 | 负例正确弃判 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    labels = {"rank_only_top1": "BM25 首条", "rank_only_topk": "BM25 候选池全选",
              "support_gate_top1": "核验后首条", "support_gate": "核验后全部证据"}
    for key, label in labels.items():
        row = methods[key]
        lines.append(f"| {label} | {row['claimed_pairs']} | {_percent(row['support_precision'])} | "
                     f"{_percent(row['support_recall_in_pool'])} | {row['misassociation_pairs']} | "
                     f"{row['correct_abstentions']}/{row['negative_queries']} |")
    lines.extend(["", f"两种修复排序各使用 {repair['common_audit_budget']} 条审核预算。", "",
                  "| 排序策略 | 核验通过修复 | 针对当前问题的修复 | 其他缺陷修复 |",
                  "|---|---:|---:|---:|"])
    for key, label in (("diagnosis", "诊断优先"), ("general_quality", "常规扫描")):
        row = repair["strategies"][key]
        lines.append(f"| {label} | {row['successful_repairs']} | {row['focal_repair_count']} | {row['nonfocal_repair_count']} |")
    lines.extend(["", "父快照字节和指纹均保持一致。子快照只修改补丁中的回答，改写结果与独立受控真值逐条一致。",
                  "", "实际候选、证据、子版本和计时见同目录 `report.json`。结果只适用于预设合成缺陷与当前规则。", ""])
    return "\n".join(lines).encode()


def execute(output, top_k, budget):
    reference, ref_labels = _reference_corpus()
    prompts, observations, labels = _query_bank(ref_labels)
    require_disjoint(prompts, reference)
    datasets = {
        "reference.jsonl": reference, "observations.jsonl": observations, "prompts.jsonl": prompts,
        "gold/reference_labels.jsonl": ref_labels, "gold/query_labels.jsonl": labels,
    }
    hashes = {name: _freeze(output / name, jsonl(records)) for name, records in datasets.items()}
    sources = [Path(__file__), *(Path(module.__file__) for module in (contracts, diagnosis, evaluation, finance, store))]
    implementation = {path.name: sha256(path.read_bytes()).hexdigest() for path in sources}
    manifest = {
        "study_version": STUDY_VERSION, "top_k": top_k, "budget": budget, "query_count": len(prompts),
        "reference_count": len(reference), "label_origin": "predeclared_synthetic_facts_and_corruption", "human_labels": 0,
        "strata": dict(Counter(row["stratum"] for row in labels)), "datasets_sha256": hashes,
        "implementation_sha256": implementation,
    }
    _freeze(output / "manifest.json", _json_bytes(manifest))
    results, timing = _run_ablation(prompts, observations, labels, reference, top_k)
    strategies = ("rank_only_top1", "rank_only_topk", "support_gate_top1", "support_gate")
    overall = {key: _metrics(results, key) for key in strategies}
    by_stratum = {
        stratum: {key: _metrics([row for row in results if row["stratum"] == stratum], key) for key in strategies}
        for stratum in STRATA
    }
    report = {
        "manifest": manifest, "environment": {"platform": platform.platform(), "python": sys.version.split()[0]},
        "ablation": {"overall": overall, "by_stratum": by_stratum, "timing_ms": timing, "cases": results},
        "repair": _repair_experiment(output, reference, ref_labels, prompts, observations, labels, results, budget, top_k),
        "interpretation": {
            "label_method": "冻结的资料字段和预设缺陷定义给出标签，判定与诊断代码从未参与标签生成。",
            "shared_fixture": "问题和资料复用了同一合成生成器，样式相近。完整参考库支持集合按同类预设缺陷定义。",
            "timing_scope": "同一进程内实际检索、支持核验、计划和发布耗时，未计人工审核与模型推理。",
            "ranking_scope": "常规扫描的缺陷集合可能更广。针对当前问题的修复与其他缺陷修复分别统计。",
            "generalization": "结果适用于本受控样例，外部资料需独立标注评估。",
        },
    }
    atomic_write(output / "report.json", _json_bytes(report))
    atomic_write(output / "summary.md", _summary(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(".thesis/formal/diagnosis"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--budget", type=int, default=12)
    args = parser.parse_args(argv)
    if not 1 <= args.top_k <= 100 or args.budget < 1:
        parser.error("--top-k 须为 1 至 100，--budget 须为正整数")
    report = execute(args.out, args.top_k, args.budget)
    print(f"{args.out / 'summary.md'} · {report['manifest']['query_count']} 个任务")


if __name__ == "__main__":
    main()
