"""Deterministic Chinese finance engineering fixtures and their smoke-test rules."""

import re
import unicodedata
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
from typing import Any

from .contracts import validate_dataset


FIXTURE_SOURCE = {"kind": "synthetic", "dataset": "finance_fixture", "revision": "1"}
PROFILE_ID = "finance_fixture"
PROFILE_VERSION = "1"
RISK_WARNING = "历史表现不代表未来表现，投资存在净值波动风险。"
NAV_DEFINITION = "单位净值会随资产价值和有关费用变化而上下变动。"
FEE_LABELS = ("申购费率", "赎回费率", "管理费率")
TWO_PLACES = Decimal("0.01")
RATE_PATTERN = r"([+-]?\d+(?:\.\d+)?)\s*%"
RATE_ASSERTION = r"\s*(?:为约|约为|约等于|为|是|等于|:|=)\s*"


def _percent(percent: Decimal) -> str:
    rounded = percent.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)
    return f"{rounded:.2f}%"


def _nav_return(start: str, end: str) -> str:
    with localcontext() as context:
        context.prec = 32
        opening, closing = Decimal(start), Decimal(end)
        if not opening.is_finite() or not closing.is_finite() or opening <= 0 or closing < 0:
            raise ValueError("期初净值必须为正，期末净值必须为非负的有限数")
        return _percent((closing - opening) / opening * 100)


def _fixture_fields(record: dict[str, Any]) -> dict[str, str]:
    if record.get("source") != FIXTURE_SOURCE:
        raise ValueError("首批金融规则仅适用于 finance_fixture 修订 1")
    fields = {}
    for evidence in record["context"]:
        for line in evidence["text"].splitlines():
            key, sep, value = line.partition("：")
            if sep:
                if key in fields:
                    raise ValueError(f"资料字段 {key} 重复")
                fields[key] = value
    return fields


def _requested_fee(question: str) -> str:
    matches = [label for label in FEE_LABELS if label in question]
    if len(matches) != 1:
        raise ValueError("当前费用规则要求问题指定一种费率")
    return matches[0]


def expected_answer(record: dict[str, Any]) -> str:
    """Reconstruct the fixture answer from its question, task and cited text."""
    fields = _fixture_fields(record)
    question, task = record["question"], record["task"]
    try:
        if task == "metric_scope" and "区间收益率" in question and "持有收益率" in question:
            return (
                f"产品区间收益率为{fields['产品区间收益率']}，持有人持有收益率为{fields['持有收益率']}。"
                f"两者统计主体和起算时间不同，不能混用。{fields['风险提示用语']}"
            )
        if task == "nav_calculation" and "净值" in question and "区间收益率" in question:
            rate = _nav_return(fields["期初单位净值"], fields["期末单位净值"])
            return f"按（期末单位净值－期初单位净值）÷期初单位净值计算，产品区间收益率为{rate}。{fields['风险提示用语']}"
        if task == "issuer_date" and "发行" in question and "成立" in question:
            return f"发行机构为{fields['发行机构']}，产品成立日为{fields['产品成立日']}。"
        if task == "risk_applicability" and "通用概念" in question and "净值波动" in question:
            return fields["净值波动释义"]
        if task == "risk_applicability" and "区间收益率" in question:
            return f"产品区间收益率为{fields['产品区间收益率']}。{fields['风险提示用语']}"
        if task == "insufficient_info":
            label = _requested_fee(question)
            if label in fields:
                return f"资料载明该产品的{label}为{fields[label]}。"
            return f"所给资料未披露该产品的{label}，无法确定。"
    except KeyError as exc:
        raise ValueError(f"资料缺少 {exc.args[0]} 字段") from exc
    except InvalidOperation as exc:
        raise ValueError("净值资料不是有效的小数") from exc
    raise ValueError(f"问题与金融试运行任务 {task!r} 不匹配")


def _plain_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().replace("**", "").replace("−", "-")


def _claimed_rates(text: str, label: str) -> set[Decimal]:
    return {Decimal(rate) for rate in re.findall(label + RATE_ASSERTION + RATE_PATTERN, text)}


def _judge_fixture_text(task: str, question: str, fields: dict[str, str], text: str) -> tuple[str, str]:
    if task == "insufficient_info":
        fee = _requested_fee(question)
        if fee in text:
            rates = _claimed_rates(text, fee)
            refusal = re.search(r"未(?:披露|提供|列出|注明)|没有(?:披露|提供|列出)", text) and re.search(
                r"(?:无法|不能)(?:确定|核实|判断|给出)", text
            )
            if fee not in fields and rates:
                return "fail", "答案断言了资料未提供的费率"
            if fee not in fields and refusal:
                if re.search(RATE_PATTERN, text):
                    return "unresolved", "资料不足的说明与额外费率数值同时出现，当前规则无法判断数值的用途"
                return "pass", "答案指出资料缺项并拒绝猜测"
            if fee in fields:
                if refusal and not rates:
                    return "fail", "资料给出了费率，但答案拒绝作答"
                if rates and not refusal:
                    if rates == {Decimal(fields[fee].removesuffix("%"))}:
                        return "pass", "答案中的费率与资料一致"
                    return "fail", "答案中的费率与资料不一致"
        return "unresolved", "当前规则无法确认费率回答"

    if task == "issuer_date":
        issuer = re.search(r"发行机构\s*(?:为|是|:)\s*([^,，。;\n]+)", text)
        date = re.search(r"(?:成立日期|成立日)\s*(?:为|是|:)\s*(\d{4})[-年](\d{1,2})[-月](\d{1,2})日?", text)
        if issuer and issuer.group(1).strip() == _plain_text(fields["销售服务机构"]):
            return "fail", "答案把销售服务机构当作发行机构"
        if date:
            year, month, day = (int(part) for part in date.groups())
            if f"{year:04d}-{month:02d}-{day:02d}" != fields["产品成立日"]:
                return "fail", "答案中的成立日与资料不一致"
            if issuer and issuer.group(1).strip() == _plain_text(fields["发行机构"]):
                return "pass", "发行机构与成立日均与资料一致"
        return "unresolved", "当前规则无法确认发行机构与成立日"

    rates = _claimed_rates(text, r"(?:产品(?:的)?|观察)?区间收益率")
    if task == "risk_applicability" and "通用概念" in question:
        if rates:
            return "fail", "通用概念题中额外断言了具体区间收益率"
        return "unresolved", "当前规则无法确认该通用概念的改写"

    if task == "nav_calculation":
        expected_rate = _nav_return(fields["期初单位净值"], fields["期末单位净值"])
    else:
        expected_rate = fields["产品区间收益率"]
    if rates and rates != {Decimal(expected_rate.removesuffix("%"))}:
        return "fail", "答案中的产品区间收益率与资料不一致"
    if not rates:
        return "unresolved", "未能把区间收益率与答案中的明确断言绑定"

    if task == "metric_scope":
        holding = _claimed_rates(text, r"持有收益率")
        if holding and holding != {Decimal(fields["持有收益率"].removesuffix("%"))}:
            return "fail", "答案中的持有收益率与资料不一致"
        if re.search(r"(?<!不)(?<!并非)(?:可以|可|能)(?:直接|互相|相互)?混用", text):
            return "unresolved", "答案包含两种指标可以混用的表述，当前规则无法确认口径说明"
        distinct_scope = re.search(r"(?:统计主体|起算时间|起算时点|统计口径|计算口径)[^。\n]{0,18}(?:不同|不一致)", text)
        no_substitution = re.search(r"(?:不能|不可|不得)(?:直接|互相|相互)?(?:混用|替代)", text)
        if not holding or not distinct_scope or not no_substitution:
            return "unresolved", "当前规则无法确认两种收益率的口径说明"

    if re.search(r"没有(?:任何)?风险|保证(?:未来)?收益|稳赚不赔", text):
        return "fail", "答案作出与研究风险提示相冲突的断言"
    if _plain_text(fields["风险提示用语"]) not in text:
        if not re.search(r"未来|风险|波动|亏损|历史表现", text):
            return "fail", "答案报告了具体历史收益率，但遗漏适用的风险提示"
        return "unresolved", "当前规则无法确认该风险提示的改写是否完整"

    if task == "nav_calculation":
        denominators = set(re.findall(
            r"\(\s*期末单位净值\s*-\s*期初单位净值\s*\)\s*[/÷]\s*(期[初末]单位净值)", text
        ))
        if denominators == {"期末单位净值"}:
            return "fail", "公式把期末单位净值作为分母，区间收益率应以期初单位净值为分母"
        if denominators != {"期初单位净值"}:
            return "unresolved", "数值相符，但当前规则无法确认计算口径"
    return "pass", "识别的收益率和适用风险提示与资料一致"


def evaluate_answer(record: dict[str, Any], response: str) -> dict[str, Any]:
    """Apply conservative fixture-only smoke rules to a free-text answer."""
    evidence_ids = [evidence["evidence_id"] for evidence in record["context"]]
    if not isinstance(response, str) or not response.strip():
        return {"status": "unresolved", "reason": "没有可判定的文本回答", "evidence_ids": []}
    try:
        expected = expected_answer(record)
        text = _plain_text(response)
        if text == _plain_text(expected):
            status, reason = "pass", "回答与根据资料复算的样例答案一致"
        else:
            fields = _fixture_fields(record)
            status, reason = _judge_fixture_text(record["task"], record["question"], fields, text)
    except (ValueError, InvalidOperation) as exc:
        status, reason = "unresolved", str(exc)
    return {"status": status, "reason": reason, "evidence_ids": evidence_ids}


def _product_records(number: int, split: str) -> list[dict[str, Any]]:
    product_id = f"fixture-product-{number:03d}"
    model_names = ("澄原", "知岭", "青潭", "南砚", "远浦")
    series = ("稳序", "平衡", "远航", "长信")
    fund_name = model_names[(number - 1) % len(model_names)]
    series_name = series[(number - 1) // len(model_names) % len(series)]
    name = f"{fund_name}{series_name}{number:02d}号（虚构）"
    issuer = f"{model_names[(number - 1) % len(model_names)]}{number:02d}资产研究公司（虚构）"
    established_on = f"2025-{1 + number % 12:02d}-{1 + number % 27:02d}"
    return_bps = Decimal((-1 if number % 5 in (0, 2) else 1) * (87 + (number * 137) % 425))
    holding_bps = return_bps + (43 if number % 2 else -31)
    opening = Decimal(10_000 + (number * 173) % 4_000).scaleb(-4)
    closing = opening * (1 + return_bps.scaleb(-4))
    fee = FEE_LABELS[(number - 1) % len(FEE_LABELS)]

    docs = {
        "identity": (
            f"产品名称：{name}\n发行机构：{issuer}\n产品成立日：{established_on}\n"
            f"销售服务机构：{model_names[number % len(model_names)]}{number:02d}代销社（虚构）\n资料更新日：2026-08-01"
        ),
        "interval": (
            f"产品名称：{name}\n产品观察区间：2026-01-01至2026-06-30\n"
            f"产品区间收益率：{_percent(return_bps.scaleb(-2))}"
        ),
        "holding": (
            f"持有人起算日：2026-{2 + number % 4:02d}-01\n持有人估值日：2026-06-30\n"
            f"持有收益率：{_percent(holding_bps.scaleb(-2))}"
        ),
        "nav": (
            f"产品名称：{name}\n产品观察区间：2026-01-01至2026-06-30\n"
            f"期初单位净值：{opening:.4f}\n期末单位净值：{closing:.8f}"
        ),
        "policy": (
            "研究规则 P-RISK-001：介绍具体产品的历史收益表现时，应同步给出风险提示。"
            f"仅解释通用概念、未陈述产品收益时不适用。\n风险提示用语：{RISK_WARNING}"
        ),
        "definition": f"净值波动释义：{NAV_DEFINITION}",
        "disclosure": f"产品名称：{name}\n资料范围：仅含产品概况和截至2026年6月30日的虚构教学资料。",
    }
    if number >= 101 and number % 5 == 0:
        fee_rate = _percent(Decimal(15 + number % 43).scaleb(-2))
        docs["disclosure"] += f"\n{fee}：{fee_rate}"
    metric_questions = (
        f"分别列出{name}的产品区间收益率和持有人的持有收益率。两个口径为什么不能混用？",
        f"持有人的持有收益率能否代替{name}的产品区间收益率？请给出两项数据并说明区别。",
        f"我只从持有人起算日开始持有。资料里的持有收益率与{name}的产品区间收益率各为多少？还请区分统计口径。",
    )
    nav_questions = (
        f"根据{name}的期初和期末单位净值，复算产品区间收益率，百分数保留两位小数。",
        f"{name}观察区间内的净值变动对应多少区间收益率？请给出计算口径和保留两位小数的百分数。",
        f"从资料里的两个净值反推{name}的区间收益率，请按两位小数写出百分比及计算口径。",
    )
    issuer_questions = (
        f"请核对{name}的发行机构和产品成立日。",
        f"{name}由谁发行、在哪一天成立？请使用相应主体及日期。",
        f"我在整理{name}的发行信息，发行机构全称和成立日期各是什么？",
    )
    if number % 2:
        if split == "train":
            risk_question = f"请依据研究用规则，说明{name}过去的区间收益率及适用的提示。"
        else:
            risk_question = f"请给出{name}的区间收益率。向读者介绍这项数据时，按研究规则还要补充哪些说明？"
        risk_docs = ("interval", "policy")
    else:
        if split == "train":
            risk_question = "请只解释净值波动这个通用概念，不引用具体产品的历史表现。"
        else:
            risk_question = f"阅读{name}的资料时，我看到净值波动这个通用概念。请解释它的含义，不用介绍任何产品的表现。"
        risk_docs = ("definition", "policy")
    fee_questions = (
        f"资料披露了{name}的{fee}吗？请给出数值或说明缺少资料。",
        f"能用眼前资料确定{name}的{fee}是多少吗？",
        f"我想查{name}的{fee}，现有材料是否足以核实具体费率？",
    )
    wording = number % 2 if split == "train" else 2
    task_cases = (
        ("metric_scope", metric_questions[wording], ("interval", "holding", "policy")),
        ("nav_calculation", nav_questions[wording], ("nav", "policy")),
        ("issuer_date", issuer_questions[wording], ("identity",)),
        ("risk_applicability", risk_question, risk_docs),
        ("insufficient_info", fee_questions[wording], ("disclosure",)),
    )
    records = []
    for task, question, doc_keys in task_cases:
        document_order = tuple(reversed(doc_keys)) if number % 2 else doc_keys
        records.append({
            "sample_id": f"{product_id}-{task}",
            "product_id": product_id,
            "split": split,
            "question": question,
            "context": [
                {"evidence_id": f"{product_id}-{key}", "text": docs[key]} for key in document_order
            ],
            "source": dict(FIXTURE_SOURCE),
            "task": task,
        })
    return records


def _generate_splits(splits: tuple[tuple[str, range], ...]) -> dict[str, list[dict[str, Any]]]:
    train, evaluation, oracle = [], [], []
    with localcontext() as context:
        context.prec = 32
        for split, numbers in splits:
            for number in numbers:
                for record in _product_records(number, split):
                    answer = expected_answer(record)
                    if split == "train":
                        train.append({**record, "answer": answer})
                    else:
                        evaluation.append(record)
                        oracle.append({
                            "sample_id": record["sample_id"],
                            "answer": answer,
                            "evidence_ids": [evidence["evidence_id"] for evidence in record["context"]],
                        })
    return {
        "train": validate_dataset(train, "sft_train"),
        "eval": validate_dataset(evaluation, "eval_input"),
        "oracle": oracle,
    }


def generate_demo() -> dict[str, list[dict[str, Any]]]:
    """Generate 80 SFT records, 20 runtime prompts and separate evaluation labels."""
    return _generate_splits((("train", range(1, 17)), ("tune", range(17, 19)), ("feedback", range(19, 21))))


def generate_pilot() -> dict[str, list[dict[str, Any]]]:
    """Generate 600 training and 80 eval records disjoint from the demo products."""
    return _generate_splits((("train", range(101, 221)), ("tune", range(221, 229)), ("feedback", range(229, 237))))
