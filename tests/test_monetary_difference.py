import unittest

from thesis_system.monetary_difference import overlay_difference


WIRELESS = (
    "Table (TSV)\n(In millions of dollars)\t2018 1\t2017(1)\t%Chg\n"
    "Revenue\t\t\t\nWireless\t9,200\t8,569\t7\n"
    "Adjusted EBITDA 3\t\t\t\nWireless\t4,090\t3,726\t10\n"
)
WIRELESS_QUESTION = "What is the increase/ (decrease) in wireless revenue from 2017 to 2018?"


def _verify(question, table, answer, *, state="pass", cite=True, other=()):
    sample = {
        "question": question, "source": {"dataset": "TAT-QA"},
        "context": [{"evidence_id": "table", "text": table}, *other],
    }
    return overlay_difference(sample, answer + ("\nEvidence: [table]" if cite else ""), state)


class MonetaryDifferenceTests(unittest.TestCase):
    def test_wireless_uses_named_group_and_years(self):
        for answer, state in (
            ("631 million", "pass"), ("0.631 billion", "pass"), ("7", "fail"), ("7%", "fail"),
            ("-631 million", "fail"), ("364 million", "fail"), ("631", "unresolved"),
        ):
            with self.subTest(answer=answer):
                result = _verify(WIRELESS_QUESTION, WIRELESS, f"Final answer: {answer}")
                self.assertEqual(result["state"], state)
                self.assertTrue(result["triggered"])
                self.assertEqual(result["trace"]["before"]["number"], "8569")
                self.assertEqual(result["trace"]["after"]["number"], "9200")
                self.assertEqual(result["trace"]["group"], "revenue")

    def test_property_values_and_accounting_negative_cell(self):
        table = (
            "Table (TSV)\nDecember 31,\t\t\n(In millions)\t2019\t2018(1)\n"
            "Land and improvements\t$ 50.7\t$ 41.2\nPenalty expense\t$(12.3)\t$ 2.7\n"
        )
        question = "What is the change in Land and improvements from 2018 to 2019?"
        for value, state in [("9.5 million", "pass"), ("91.7", "fail"), ("9.5", "unresolved")]:
            self.assertEqual(_verify(question, table, f"Final answer: {value}")["state"], state)
        self.assertEqual(_verify("What was the change in penalty expense in 2019 from 2018?", table,
                                 "Final answer: -15 million")["state"], "pass")
        self.assertEqual(_verify("What was the decrease in penalty expense between 2018 and 2019?", table,
                                 "Final answer: 15 million")["state"], "pass")

    def test_ambiguity_in_citations_columns_amount_and_scale(self):
        question = "What was the change in wireless revenue from 2017 to 2018?"
        cases = (
            (WIRELESS, "Final answer: 631 million", False, "missing_or_multiple_cited_tables"),
            (WIRELESS.replace("2018 1\t2017(1)\t%Chg", "2018 1\t2017(1)\t2018"),
             "Final answer: 631 million", True, "ambiguous_year_columns"),
            (WIRELESS + "Revenue\t\t\t\nWireless\t9,300\t8,569\t9\n",
             "Final answer: 631 million", True, "ambiguous_metric_row"),
            (WIRELESS.replace("Revenue\t\t\t", "Revenue (in thousands)\t\t\t"),
             "Final answer: 631 million", True, "metric_row_not_found"),
            (WIRELESS.replace("9,200", "—"), "Final answer: 631 million", True, "operand_not_a_plain_number"),
            (WIRELESS.replace("2018 1\t2017(1)\t%Chg", "2018 1\t2017(1)\t%Chg\n(In thousands)\t\t\t"),
             "Final answer: 631 million", True, "conflicting_monetary_units"),
            (WIRELESS, "Final answer: 631 million\nFinal answer: 7", True, "final_amount_not_unique"),
        )
        for table, reply, cite, reason in cases:
            with self.subTest(reason=reason):
                result = _verify(question, table, reply, cite=cite)
                self.assertEqual((result["state"], result["reason"]), ("unresolved", reason))

    def test_never_reverses_non_pass_and_skips_out_of_scope_questions(self):
        for state in ("fail", "unresolved", "technical_error", "incomplete"):
            result = _verify(WIRELESS_QUESTION, WIRELESS, "Final answer: 7", state=state)
            self.assertEqual(result["state"], state)
            self.assertFalse(result["triggered"])
        for question in (
            "What was the percentage change in wireless revenue from 2017 to 2018?",
            "What was the change in effective tax rate from 2017 to 2018?",
            "What was the change in total shares from 2017 to 2018?",
            "How many changes were in wireless revenue from 2017 to 2018?",
            "What was the change in wireless revenue between 2017-2018 and 2018-2019?",
        ):
            result = _verify(question, WIRELESS, "Final answer: 7")
            self.assertEqual(result["state"], "pass")
            self.assertFalse(result["applicable"])

    def test_cited_table_introduction_supplies_scale(self):
        table = "Table (TSV)\n\t2018\t2019\nDepreciation and amortization\t12,000\t12,250\n"
        question = "What was the change in depreciation and amortization between 2018 and 2019?"
        paragraph = {"evidence_id": "p", "text": "Expense amounts are as follows (in thousands)."}
        result = _verify(question, table, "Final answer: 250 thousand\nEvidence: [p]", other=(paragraph,))
        self.assertEqual(result["state"], "pass")
        self.assertEqual(result["trace"]["scale_sources"], ["p"])
        missing_scale = _verify(question, table, "Final answer: 250 thousand", other=(paragraph,))
        self.assertEqual((missing_scale["state"], missing_scale["reason"]), ("unresolved", "monetary_unit_unconfirmed"))
