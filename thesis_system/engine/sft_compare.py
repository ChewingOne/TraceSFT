"""Frozen numeric scoring and paired comparisons of independently generated replies."""

from __future__ import annotations

import fcntl
import json
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from hashlib import file_digest
from pathlib import Path

from thesis_system import deepseek_judge, evaluation, tatqa
from thesis_system.contracts import canonical_json, digest
from thesis_system.store import atomic_write


GROUPS = ("base", "original", "general_quality", "diagnosis")
TARGETS = ("unit_confusion", "year_column")
EVAL_SPLITS = ("feedback", "model_test")
SCORER_VERSION = "sft-tatqa-targets/1"


def scoring_identity():
    root = Path(__file__).parent
    sources = {}
    for name in ("sft_compare.py", "tatqa.py", "evaluation.py", "deepseek_judge.py"):
        with (root / name).open("rb") as stream:
            sources[name] = file_digest(stream, "sha256").hexdigest()
    return {
        "version": SCORER_VERSION, "numeric": tatqa.SCORER_VERSION,
        "judge_prompt": evaluation.JUDGE_PROMPT_VERSION,
        "deepseek_protocol": deepseek_judge.PROTOCOL_VERSION, "sources": sources,
    }


def _indexed(rows, label):
    result = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("sample_id"), str):
            raise ValueError(f"{label}需要有效的 sample_id。")
        if row["sample_id"] in result:
            raise ValueError(f"{label}含重复的题目 {row['sample_id']}。")
        result[row["sample_id"]] = row
    return result


def _numeric_value(value, scale):
    try:
        value = Decimal(value)
        if value.is_finite() and scale == "percent":
            return "percent", value
        if value.is_finite() and scale in tatqa.SCALES:
            return "quantity", value * tatqa.SCALES[scale]
    except (InvalidOperation, TypeError):
        pass
    raise ValueError("年份列对照值需要有限数值和可识别的单位。")


def validate_target_labels(rows, gold):
    samples = _indexed(rows, "冻结题集")
    labels = _indexed(gold, "私有金标")
    if not samples or samples.keys() != labels.keys():
        raise ValueError("冻结题集与私有金标需要覆盖相同题目。")
    for sample_id, label in labels.items():
        sample = samples[sample_id]
        if label.get("input_hash") != digest(sample):
            raise ValueError(f"金标输入指纹与题目不符：{sample_id}")
        if type(label.get("unit_confusion_applicable", True)) is not bool:
            raise ValueError(f"单位错误适用标记必须为布尔值：{sample_id}")
        alternatives = label.get("year_alternatives", [])
        if not isinstance(alternatives, list):
            raise ValueError(f"年份列对照必须是数组：{sample_id}")
        evidence = {row["evidence_id"] for row in sample["context"]}
        for alternative in alternatives:
            if (not isinstance(alternative, dict)
                    or alternative.get("evidence_id") not in evidence
                    or not isinstance(alternative.get("reason"), str) or not alternative["reason"].strip()):
                raise ValueError(f"年份列对照需要题内证据和核验说明：{sample_id}")
            expected = _numeric_value(label.get("value"), label.get("scale"))
            other = _numeric_value(alternative.get("value"), alternative.get("scale"))
            if other[0] != expected[0] or other[1] == expected[1]:
                raise ValueError(f"年份列对照值需要与金标同类且有可识别差异：{sample_id}")
    return labels


def _target_assessment(label, numeric, targets):
    actual = numeric.get("actual_scale")
    expected = label["scale"]
    states = {}
    if "unit_confusion" in targets:
        eligible = label.get("unit_confusion_applicable", expected in {"percent", "thousand", "million", "billion"})
        if not eligible:
            states["unit_confusion"] = "not_applicable"
        elif numeric["status"] == "unresolved":
            states["unit_confusion"] = "unresolved"
        elif (expected == "percent") != (actual == "percent"):
            states["unit_confusion"] = "error"
        else:
            states["unit_confusion"] = "clear"
    if "year_column" in targets:
        alternatives = label.get("year_alternatives", [])
        if not alternatives:
            states["year_column"] = "not_applicable"
        elif numeric["status"] == "unresolved":
            states["year_column"] = "unresolved"
        elif numeric["status"] == "pass":
            states["year_column"] = "clear"
        else:
            predicted = _numeric_value(numeric["actual"], actual)
            matches = any(predicted == _numeric_value(row["value"], row["scale"]) for row in alternatives)
            states["year_column"] = "error" if matches else "clear"
    return states


def _judge_answer(sample, row, judge, settings, engine, cache_dir, archive_id):
    messages = evaluation.judge_messages(sample, row["response"])
    identity = digest({"archive": archive_id, "messages": messages, "settings": settings, "engine": engine})
    path = cache_dir / (identity + ".json")
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Serialize local scoring processes so a resume does not pay twice for a saved reply.
    with (cache_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["identity"] != identity or saved["response_sha256"] != digest(saved["response"]):
                raise ValueError(f"裁判归档校验失败：{path}")
            reply = saved["response"]
        else:
            if judge is None:
                judge = deepseek_judge.DeepSeekJudge(settings["model"])
            reply = judge.generate_messages(messages, max_tokens=settings["max_tokens"])
            atomic_write(path, (canonical_json({
                "identity": identity, "response": reply, "response_sha256": digest(reply),
            }) + "\n").encode())
    result = {"raw": reply, "messages_sha256": digest(messages)}
    try:
        if reply["finish_reason"] != "stop":
            raise ValueError("裁判输出未正常结束。")
        dimensions = evaluation.parse_judge(sample, reply["response"])
        rule = evaluation.rule_verdict(evaluation.PUBLIC, sample, row["response"])
        result.update(evaluation.merge_judge(rule, dimensions))
    except ValueError as exc:
        result.update(status="technical_error", error=str(exc))
    return result


def score_archive(rows, oracle, predictions, *, archive, protocol, cache_dir=None, judge=None):
    """Use gold on the local scoring path only, with optional evidence judging of each reply."""
    inputs = _indexed(rows, "冻结题集")
    labels = validate_target_labels(rows, oracle)
    replies = _indexed(predictions, "推理归档")
    if inputs.keys() != replies.keys():
        raise ValueError("归档回答和冻结题集需要覆盖相同题目。")
    split = archive["split"]
    if split not in EVAL_SPLITS or any(sample["split"] != split for sample in rows):
        raise ValueError("推理归档与冻结题集的切分不一致。")
    targets = protocol["target_errors"]
    if not targets or len(set(targets)) != len(targets) or set(targets) - set(TARGETS):
        raise ValueError("冻结协议需指定有效且互异的目标错误。")
    judge_config = protocol["judge"]
    engine = scoring_identity()
    if protocol.get("scoring") != engine:
        raise ValueError("当前评分器或裁判代码与冻结协议的指纹不一致。")
    if judge_config["backend"] == "deepseek" and cache_dir is None:
        raise ValueError("DeepSeek 评分需指定归档目录。")
    if judge_config["backend"] not in {"numeric_only", "deepseek"}:
        raise ValueError("冻结协议中的裁判配置无效。")

    numeric_inputs = []
    for sample_id, sample in inputs.items():
        prediction = replies[sample_id]
        if prediction.get("input_sha256") != digest(sample):
            raise ValueError(f"归档回答的输入指纹不符：{sample_id}")
        response, error = prediction.get("response"), prediction.get("error")
        if not ((isinstance(response, str) and bool(response.strip()) and error is None)
                or (response is None and isinstance(error, str) and bool(error.strip()))):
            raise ValueError(f"推理归档需要逐题回答或技术失败信息：{sample_id}")
        numeric_inputs.append({
            "sample_id": sample_id, "input_hash": prediction["input_sha256"],
            "result": {"response": response, "provider_metrics": {"finish_reason": prediction.get("finish_reason")}},
        })
    numeric = tatqa.score_predictions({"items": numeric_inputs}, oracle)
    items = []
    for score in numeric["items"]:
        sample_id = score["sample_id"]
        reply = replies[sample_id]
        target_states = _target_assessment(labels[sample_id], score, targets)
        adjudication = {"status": "not_requested"}
        if judge_config["backend"] == "deepseek":
            if reply.get("error") or reply.get("finish_reason") == "length":
                adjudication = {"status": "not_attempted"}
            else:
                try:
                    adjudication = _judge_answer(inputs[sample_id], reply, judge, judge_config, engine,
                                                 Path(cache_dir), archive["archive_id"])
                except deepseek_judge.DeepSeekAPIError as exc:
                    adjudication = {"status": "technical_error", "error": str(exc)}
        items.append({
            "sample_id": sample_id, "input_sha256": reply["input_sha256"],
            "status": "failed" if reply.get("error") else "completed",
            "response": reply.get("response"), "error": reply.get("error"),
            "finish_reason": reply.get("finish_reason"), "numeric_status": score["status"], "numeric": score,
            "prompt_tokens_sha256": reply.get("prompt_tokens_sha256"),
            "target_assessment": target_states, "target_errors": [key for key in targets if target_states[key] == "error"],
            "judge": adjudication,
        })
    report = {
        "schema_version": 1, "protocol_id": protocol["protocol_id"], "split": split, "archive": archive,
        "scoring": engine, "judge_config": judge_config, "metrics": _metrics(items, targets), "items": items,
    }
    return {**report, "report_id": digest(report)}


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _metrics(items, targets):
    n = len(items)
    counts = Counter(row["numeric_status"] for row in items)
    assess = Counter(row["judge"]["status"] for row in items)
    targets_summary = {}
    for target in targets:
        states = Counter(row["target_assessment"][target] for row in items)
        applicable = n - states["not_applicable"]
        targets_summary[target] = {
            "errors": states["error"], "applicable": applicable, "unresolved": states["unresolved"],
            "rate": _rate(states["error"], applicable),
            "upper_bound": _rate(states["error"] + states["unresolved"], applicable),
        }
    other = [row for row in items if all(state == "not_applicable" for state in row["target_assessment"].values())]
    pass_other = sum(row["numeric_status"] == "pass" for row in other)
    pass_overall = counts["pass"]
    incorrect = counts["fail"]
    false_pass = sum(row["numeric_status"] == "fail" and row["judge"]["status"] == "pass" for row in items)
    false_fail = sum(row["numeric_status"] == "pass" and row["judge"]["status"] == "fail" for row in items)
    calls = [row["judge"]["raw"] for row in items if "raw" in row["judge"]]
    return {
        "target_errors": targets_summary,
        "numeric": {"total": n, "correct": pass_overall, "incorrect": incorrect, "unresolved": counts["unresolved"],
                    "correct_over_total": _rate(pass_overall, n)},
        "non_target_numeric": {"total": len(other), "correct": pass_other,
                               "correct_over_total": _rate(pass_other, len(other))},
        "generation_technical_failures": sum(row["status"] == "failed" for row in items),
        "judge": {
            "statuses": dict(assess), "false_pass": false_pass, "false_fail": false_fail,
            "numeric_incorrect": incorrect, "numeric_correct": pass_overall,
            "returned": len(calls), "prompt_tokens": sum(row["prompt_tokens"] for row in calls),
            "generation_tokens": sum(row["generation_tokens"] for row in calls),
        },
    }


def compare_reports(reports, *, activation=None):
    """Pair four model groups on frozen prompts and expose both gains and regressions."""
    if set(reports) != set(GROUPS):
        raise ValueError("模型对照需要基座、原始 SFT、常规修复和诊断优先四组报告。")
    baseline = reports["base"]
    test = baseline["split"] == "model_test"
    if test and (not activation or activation.get("protocol_id") != baseline["protocol_id"]
                 or activation.get("activation_id") != digest({
                     key: value for key, value in activation.items() if key != "activation_id"
                 })):
        raise ValueError("最终测试需提供开发集上保存的模型选择记录。")
    fields = ("protocol_id", "split", "scoring", "judge_config")
    shared_generation = baseline["archive"]["generation_identity"]
    if test and activation["generation_identity"] != {key: value for key, value in shared_generation.items() if key != "input"}:
        raise ValueError("最终测试的生成运行环境与开发集锁定记录不一致。")
    indices = {}
    for group in GROUPS:
        report = reports[group]
        if report.get("report_id") != digest({key: value for key, value in report.items() if key != "report_id"}):
            raise ValueError(f"评分报告内容指纹错误：{group}")
        if any(report[field] != baseline[field] for field in fields):
            raise ValueError(f"模型组的切分、评分器或裁判配置不匹配：{group}")
        archive = report["archive"]
        if archive["generation_identity"] != shared_generation:
            raise ValueError(f"模型组的基座 revision、输入或生成设置不匹配：{group}")
        prompts, base_prompts = archive.get("prompt_index_sha256"), baseline["archive"].get("prompt_index_sha256")
        if prompts != base_prompts and report["metrics"]["generation_technical_failures"] == baseline["metrics"]["generation_technical_failures"] == 0:
            raise ValueError(f"模型组的逐题提示 token 指纹不匹配：{group}")
        expected_adapter = archive.get("adapter_sha256")
        if (group == "base") != (expected_adapter is None):
            raise ValueError(f"基座／适配器身份与模型组不符：{group}")
        if test and activation["models"].get(group) != archive["model_identity"]:
            raise ValueError(f"最终测试中模型组身份与开发集锁定记录不符：{group}")
        indices[group] = _indexed(report["items"], group)
        base = indices["base"]
        if set(indices[group]) != set(base) or any(
            indices[group][sample_id]["input_sha256"] != item["input_sha256"] for sample_id, item in base.items()
        ):
            raise ValueError(f"模型组的逐题输入指纹不匹配：{group}")
        if any(item["prompt_tokens_sha256"] and indices[group][sample_id]["prompt_tokens_sha256"]
               and item["prompt_tokens_sha256"] != indices[group][sample_id]["prompt_tokens_sha256"]
               for sample_id, item in base.items()):
            raise ValueError(f"模型组的已生成提示 token 指纹不匹配：{group}")
    cases = []
    transitions = Counter()
    target_transitions = {target: Counter() for target in baseline["metrics"]["target_errors"]}
    for sample_id, item in indices["base"].items():
        answers = {group: indices[group][sample_id] for group in GROUPS}
        common = answers["general_quality"]
        candidate = answers["diagnosis"]
        transitions[f"{common['numeric_status']} -> {candidate['numeric_status']}"] += 1
        for target, counts in target_transitions.items():
            before = common["target_assessment"][target]
            after = candidate["target_assessment"][target]
            counts[f"{before} -> {after}"] += 1
        cases.append({"sample_id": sample_id, "input_sha256": item["input_sha256"], "groups": answers})
    common_metrics = reports["general_quality"]["metrics"]
    candidate_metrics = reports["diagnosis"]["metrics"]
    def difference(after, before):
        return None if after is None or before is None else after - before

    return {
        "protocol_id": baseline["protocol_id"], "split": baseline["split"],
        "pair_count": len(cases), "primary_pair": ["general_quality", "diagnosis"],
        "numeric_transitions": dict(transitions),
        "target_transitions": {target: dict(counts) for target, counts in target_transitions.items()},
        "diagnosis_minus_general_quality": {
            "target_error_rate": {target: difference(candidate_metrics["target_errors"][target]["rate"],
                                                      common_metrics["target_errors"][target]["rate"])
                                  for target in target_transitions},
            "numeric_correct_rate": difference(candidate_metrics["numeric"]["correct_over_total"],
                                                common_metrics["numeric"]["correct_over_total"]),
            "non_target_numeric_correct_rate": difference(candidate_metrics["non_target_numeric"]["correct_over_total"],
                                                           common_metrics["non_target_numeric"]["correct_over_total"]),
        },
        "group_metrics": {group: reports[group]["metrics"] for group in GROUPS},
        "archives": {group: reports[group]["archive"] for group in GROUPS},
        "report_ids": {group: reports[group]["report_id"] for group in GROUPS},
        "activation_id": activation.get("activation_id") if activation else None,
        "items": cases,
    }


def _non_target_rate(report):
    summary = report["metrics"]["non_target_numeric"]
    total = summary["total"]
    if not total:
        return None
    correct = summary.get("correct")
    if correct is None:
        correct = sum(
            row["numeric_status"] == "pass"
            for row in report["items"]
            if all(state == "not_applicable" for state in row["target_assessment"].values())
        )
    return Fraction(correct, total)


def select_models(reports, protocol, training_evidence):
    comparison = compare_reports(reports)
    if comparison["split"] != "feedback" or comparison["protocol_id"] != protocol["protocol_id"]:
        raise ValueError("请使用同一冻结协议的开发集报告选择模型。")
    outcomes = comparison["group_metrics"]
    primary = protocol["primary_target"]
    limit = protocol["max_non_target_drop"]
    exact_limit = Fraction(str(limit))
    baseline = _non_target_rate(reports["original"])
    ranking = []
    for group in ("original", "general_quality", "diagnosis"):
        target = outcomes[group]["target_errors"][primary]
        other = _non_target_rate(reports[group])
        numeric = outcomes[group]["numeric"]
        # Compare worst-case target rates with exact rationals to prevent binary float drift at thresholds.
        if target["applicable"] and baseline is not None and other is not None and numeric["total"]:
            if baseline - other <= exact_limit:
                ranking.append((
                    Fraction(target["errors"] + target["unresolved"], target["applicable"]),
                    -Fraction(numeric["correct"], numeric["total"]),
                    group,
                ))
    ranking.sort(key=lambda entry: (*entry[:2], GROUPS.index(entry[-1])))
    order = [entry[-1] for entry in ranking]
    tied = [entry[-1] for entry in ranking if entry[:2] == ranking[0][:2]] if ranking else []
    activation = {
        "protocol_id": comparison["protocol_id"], "source_split": "feedback",
        "report_ids": comparison["report_ids"], "primary_target": primary, "max_non_target_drop": limit,
        "selection_status": "insufficient_evidence" if not order else "tie" if len(tied) > 1 else "selected",
        "selected_group": order[0] if order else None, "eligible_order": order,
        "tied_groups": tied if len(tied) > 1 else [],
        "models": {group: reports[group]["archive"]["model_identity"] for group in GROUPS},
        "generation_identity": {key: value for key, value in reports["base"]["archive"]["generation_identity"].items()
                                if key != "input"},
        "training_evidence": training_evidence,
    }
    return {**activation, "activation_id": digest(activation)}
