"""Recompute a narrow two-year monetary difference from a reply's cited table."""

import csv
import io
import re
from dataclasses import dataclass
from decimal import Decimal

from thesis_system.evaluation import CITATION
from thesis_system.tatqa import SCALES, parse_numeric_response


VERIFIER_VERSION = "monetary-difference/1"
TOLERANCE = Decimal("0.01")
_YEAR = r"(?:19|20)\d{2}"
_PERIODS = (
    (re.compile(rf"\s+from (?:the period )?(?:december 31, )?({_YEAR}) to ({_YEAR})$", re.I), "from_to"),
    (re.compile(rf"\s+in ({_YEAR}) from ({_YEAR})$", re.I), "in_from"),
    (re.compile(rf"\s+between ({_YEAR}) and ({_YEAR})$", re.I), "between"),
)
_CHANGE = r"increase\s*/\s*\(decrease\)|increase|decrease|change|difference"
_QUESTION = re.compile(rf"(?:what (?:is|was)|how much (?:is|was)) the (?P<change>{_CHANGE}) in (?P<metric>.+)", re.I)
_NOT_AN_AMOUNT = re.compile(
    r"[%]|\b(?:percent(?:age|ages|s)?|ratio|growth|margin|rate|shares|employees|headcount|ownership|average|combined)\b",
    re.I,
)
_MONEY_METRIC = re.compile(
    r"\b(?:amounts?|amortization|assets?|allowance|balances?|capital|cash|costs?|debt|depreciation|earnings|expenses?|"
    r"equipment|income|investments?|liabilities|loss(?:es)?|profits?|receivables?|revenues?|sales|tax(?:es)?|values?)\b",
    re.I,
)
_HEADER = re.compile(
    rf"(?:fiscal(?: year)?\s+|fy\s+|(?:december|march|june|september)\s+\d{{1,2}},?\s+)?"
    rf"({_YEAR})(?:\s*\(\d+\)|\s+\d+)?",
    re.I,
)
_SCALE = re.compile(r"\b(?:in |dollars in |euros in )(thousands?|millions?|billions?)\b", re.I)
_CURRENCY = re.compile(r"[$€£]|\b(?:usd|cad|eur|gbp|dollars?|euros?|pounds?)\b", re.I)
_TABLE_INTRO = re.compile(
    r"\b(?:following table|the table below|table (?:presents|shows|summarizes)|as follows|consists of the following|"
    r"notes to (?:the )?consolidated financial statements)\b", re.I,
)


@dataclass(frozen=True)
class Target:
    metric: str
    first: str
    second: str
    operation: str


def _question_target(question):
    question = " ".join(question.strip().rstrip("?").lower().split())
    for pattern, form in _PERIODS:
        periods = pattern.search(question)
        if periods:
            break
    else:
        return None
    values = periods.groups()
    wording = _QUESTION.fullmatch(question[:periods.start()])
    if not wording or values[0] == values[1] or _NOT_AN_AMOUNT.search(wording["metric"]):
        return None
    first, second = values
    if form == "in_from":
        first, second = second, first
    if form == "between":
        first, second = sorted(values)
    change = wording["change"]
    operation = change if change in {"increase", "decrease", "difference"} else "change"
    metric = re.sub(r"^(?:the )?(?:amount of )?(?:the )?", "", wording["metric"])
    return Target(metric, first, second, operation)


def _label(text):
    text = re.sub(r"^(?:less|add)\s*:\s*", "", text, flags=re.I)
    text = re.sub(r"\s*(?:\(\d+\)|\[\d+\]|\s\d+)$", "", text)
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _year_columns(row, target):
    title = row[0].strip()
    if title and not (_SCALE.search(title) or re.fullmatch(r"(?:fiscal )?years?|periods?", title, re.I)):
        return None
    years = [(index, match[1]) for index, cell in enumerate(row[1:], 1)
             if (match := _HEADER.fullmatch(cell.strip()))]
    if {target.first, target.second} <= {year for _, year in years}:
        return years
    return None


def _table_candidates(rows, target):
    names = _label(target.metric)
    group = ""
    columns = []
    header_index = 0
    for index, row in enumerate(rows):
        if not row:
            continue
        if (header := _year_columns(row, target)) is not None:
            columns, group, header_index = header, "", index
            continue
        if not columns:
            continue
        label = _label(row[0])
        if label and not any(cell.strip() for cell in row[1:]):
            group = label
            continue
        names_for_row = {label, f"{group} {label}", f"{label} {group}"}
        if label and names in names_for_row:
            yield index, row, header_index, columns, group


def _scale(texts):
    return {match[1].lower().removesuffix("s") for text in texts for match in _SCALE.finditer(text)}


def _parse_cell(text):
    cell = re.sub(r"^([$€£])\s*\(", r"(\1", text.strip()).replace("€", "$").replace("£", "$")
    return parse_numeric_response(cell)


def _find_operands(table, cited, target):
    try:
        rows = list(csv.reader(io.StringIO(table["text"].split("\n", 1)[1]), delimiter="\t", strict=True))
    except csv.Error:
        return False, "malformed_cited_table", {}

    candidates = list(_table_candidates(rows, target))
    if len(candidates) != 1:
        return False, "ambiguous_metric_row" if candidates else "metric_row_not_found", {}
    index, row, header_index, years, group = candidates[0]
    first, second = ([column for column, year in years if year == value] for value in (target.first, target.second))
    if len(first) != 1 or len(second) != 1 or max(first + second) >= len(row):
        return False, "ambiguous_year_columns", {}
    before_raw, after_raw = row[first[0]], row[second[0]]
    trace = {
        "evidence_id": table["evidence_id"], "tsv_row": index + 1, "row_label": row[0], "group": group,
        "before": {"year": target.first, "column": first[0] + 1, "cell": before_raw},
        "after": {"year": target.second, "column": second[0] + 1, "cell": after_raw},
    }
    near_header = [" ".join(value) for value in rows[:header_index + 1]]
    nearby_units = [" ".join(value) for value in rows[header_index + 1:index]
                    if value and not any(_parse_cell(cell) for cell in value[1:])]
    table_paragraphs = [part for part in cited if part is not table and _TABLE_INTRO.search(part["text"])]
    row_scale = _scale([row[0]])
    header_scale = _scale(near_header + nearby_units)
    source_scale = _scale([part["text"] for part in table_paragraphs]) if not header_scale else set()
    scale_options = row_scale | header_scale | source_scale
    before, after = _parse_cell(before_raw), _parse_cell(after_raw)
    if _NOT_AN_AMOUNT.search(row[0]) or any(value and value[1] == "percent" for value in (before, after)):
        return False, "non_monetary_row", trace
    cell_currency = {symbol for value in (before_raw, after_raw) for symbol in re.findall(r"[$€£]", value)}
    currency_in_header = any(_CURRENCY.search(text) for text in near_header + nearby_units)
    if not (cell_currency or currency_in_header or (_MONEY_METRIC.search(target.metric) and scale_options)):
        return False, "monetary_unit_unconfirmed", trace
    if len(cell_currency) > 1 or len(scale_options) > 1:
        return True, "conflicting_monetary_units", trace
    if before is None or after is None or before[1] or after[1]:
        return True, "operand_not_a_plain_number", trace
    scale = next(iter(scale_options), "")
    if not scale and (not all(_CURRENCY.search(value) for value in (before_raw, after_raw)) or currency_in_header):
        return True, "amount_scale_unconfirmed", trace
    delta = after[0] - before[0]
    if target.operation == "difference":
        delta = abs(delta)
    elif target.operation == "decrease":
        delta = -delta
    if target.operation in {"increase", "decrease"} and delta < 0:
        return True, "direction_disagrees_with_question", trace
    trace["before"]["number"] = str(before[0])
    trace["after"]["number"] = str(after[0])
    trace.update(operation=target.operation, scale=scale, difference=str(delta), tolerance=str(TOLERANCE),
                 currency_symbol=next(iter(cell_currency), None),
                 scale_sources=[part["evidence_id"] for part in table_paragraphs if source_scale and _scale([part["text"]])])
    return True, "recomputed", trace


def overlay_difference(sample, response, hybrid_state):
    """Attach an audit, and alter a hybrid pass only for an eligible difference."""
    if sample["source"]["dataset"] != "TAT-QA" or (target := _question_target(sample["question"])) is None:
        return {"state": hybrid_state, "question_matched": False, "applicable": False, "triggered": False,
                "reason": "question_out_of_scope"}
    cited_ids = set(CITATION.findall(response))
    cited = [part for part in sample["context"] if part["evidence_id"] in cited_ids]
    tables = [part for part in cited if part["text"].startswith("Table (TSV)\n")]
    if len(tables) == 1:
        known_money, reason, trace = _find_operands(tables[0], cited, target)
    else:
        known_money, reason, trace = False, "missing_or_multiple_cited_tables", {}
    out_of_scope = reason == "non_monetary_row"
    applicable = known_money or (bool(_MONEY_METRIC.search(target.metric)) and not out_of_scope)
    result = {
        "state": hybrid_state, "question_matched": True, "target": target.metric,
        "applicable": applicable, "triggered": applicable and hybrid_state == "pass", "reason": reason, "trace": trace,
    }
    if not result["triggered"]:
        return result
    if reason != "recomputed":
        return {**result, "state": "unresolved"}
    parsed = parse_numeric_response(response)
    if parsed is None:
        return {**result, "state": "unresolved", "reason": "final_amount_not_unique"}
    if "$" in response and trace["currency_symbol"] in {"€", "£"}:
        return {**result, "state": "unresolved", "reason": "answer_currency_ambiguous"}
    value, answer_scale = parsed
    trace.update(answer_value=str(value), answer_scale=answer_scale)
    if answer_scale == "percent":
        return {**result, "state": "fail", "reason": "percentage_instead_of_amount"}
    delta = Decimal(trace["difference"])
    scale = trace["scale"]
    normalized_difference = delta * SCALES[scale]
    distance = abs(value * SCALES[answer_scale] - normalized_difference)
    if scale and not answer_scale and (abs(value - delta) <= TOLERANCE or distance <= TOLERANCE * SCALES[scale]):
        return {**result, "state": "unresolved", "reason": "answer_scale_ambiguous"}
    correct = distance <= TOLERANCE * SCALES[scale]
    return {**result, "state": "pass" if correct else "fail", "reason": "amount_matches" if correct else "amount_mismatch"}
