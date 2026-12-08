import io
import json
import os
import unittest
from unittest.mock import patch

from thesis_system import deepseek_judge, sft_assistant, training


class AssistantFixture:
    def __init__(self, result, finish_reason="stop"):
        self.result = result
        self.finish_reason = finish_reason
        self.calls = []

    def generate_messages(self, messages, *, max_tokens):
        self.calls.append((messages, max_tokens))
        return {
            "response": json.dumps(self.result, ensure_ascii=False), "finish_reason": self.finish_reason,
            "reported_model": "deepseek-fixture", "request_id": "r1", "response_id": "completion-1",
            "prompt_tokens": 30, "generation_tokens": 12,
        }


def answer(*, findings=None, suggestions=None, plan=None):
    return {"summary": "有一项待核对。", "findings": findings or [], "suggestions": suggestions or [],
            "open_questions": [], "plan": plan}


def fact(evidence_id):
    return {"text": "根据记录解释实验进度。", "evidence_ids": [evidence_id]}


class SFTAssistantTests(unittest.TestCase):
    def test_result_sends_aggregate_only_and_binds_returned_evidence(self):
        archive = {"id": "score:42", "kind": "score", "data": {
            "split": "model_test", "group": "original", "metrics": {
                "numeric": {"total": 4, "correct": 2, "expected": "private-expected-answer"},
                "target_errors": {"unit_confusion": {"rate": 0.25}},
            },
            "items": [{"response": "raw-final-answer"}], "gold": ["private-gold"],
            "config": {"AUTODL_TOKEN": "unrelated-account-secret"},
        }}
        fixture = AssistantFixture(answer(findings=[fact("score:42")]))
        reply = sft_assistant.ask_assistant("这组表现怎么样？", mode="results", evidence=[archive],
                                           model="deepseek-fixture", provider=fixture)
        messages, max_tokens = fixture.calls[0]
        payload = json.loads(messages[1]["content"])
        self.assertEqual(payload["evidence"][0]["data"]["metrics"]["numeric"], {"total": 4, "correct": 2})
        serialized = messages[1]["content"]
        for blocked in ("private-expected-answer", "raw-final-answer", "private-gold", "unrelated-account-secret"):
            self.assertNotIn(blocked, serialized)
        self.assertGreater(max_tokens, 0)
        self.assertEqual(reply["provenance"]["evidence_ids"], ["score:42"])
        self.assertEqual(reply["provenance"]["request_id"], "r1")
        self.assertEqual(reply["findings"][0]["evidence_ids"], ["score:42"])
        self.assertIsNone(reply["plan"])

    def test_repair_request_contains_only_development_evidence_and_no_embedded_credentials(self):
        evidence = [
            {"id": "score-final", "kind": "score", "data": {
                "split": "model_test", "metrics": {"numeric": {"total": 2}},
            }},
            {"id": "diagnosis", "kind": "diagnosis", "data": {
                "findings": [{"sample_id": "dev-1", "response": "undisclosed-text",
                              "candidates": [{"sample_id": "train-1"}]}],
            }},
            {"id": "task:1", "kind": "job", "data": {
                "error": "Authorization: Bearer fixture-token123",
                "raw_error": "unrequested-log",
            }},
            {"id": "repair:1", "kind": "repair", "data": {"budget": 12}},
        ]
        fixture = AssistantFixture(answer(findings=[fact("diagnosis")]))
        with patch.dict(os.environ, AUTODL_TOKEN="fixture-token123"):
            result = sft_assistant.ask_assistant("分析修复。SFT_ASSISTANT_API_KEY=demo-only-credential", mode="repair",
                                                 evidence=evidence, model="deepseek-fixture", provider=fixture)
        content = fixture.calls[0][0][1]["content"]
        self.assertIn("train-1", content)
        self.assertEqual(json.loads(content)["evidence"][-1]["data"], {"budget": 12})
        for blocked in ("score-final", "fixture-token123", "demo-only-credential", "undisclosed-text", "unrequested-log"):
            self.assertNotIn(blocked, content)
        self.assertEqual(result["provenance"]["evidence_ids"], ["diagnosis", "task:1", "repair:1"])
        self.assertNotIn("demo-only-credential", result["question"])

    def test_plan_uses_typed_values_and_preserves_proposal_boundary(self):
        plan = {"scope": "first_step", "base_model": training.PILOT_MODEL_ID, "max_total_cny": 3,
                "max_steps": 1, "review_budget": None}
        fixture = AssistantFixture(answer(plan=plan))
        result = sft_assistant.ask_assistant("预算 3 元，跑 4B 首步。", mode="plan",
                                             model="deepseek-fixture", provider=fixture)
        self.assertEqual(result["plan"], {
            **plan, "base_model_revision": training.PILOT_MODEL_REVISION, "status": "proposal",
        })
        for invalid in ({"max_steps": True}, {"max_total_cny": -2}, {"needs_payment": True}, {"scope": "execute"}):
            with self.subTest(invalid=invalid), self.assertRaises(sft_assistant.AssistantOutputError):
                fixture = AssistantFixture(answer(plan=invalid))
                sft_assistant.ask_assistant("试运行", mode="plan", model="deepseek-fixture", provider=fixture)

    def test_invalid_evidence_or_incomplete_generation_cannot_succeed(self):
        for fixture in (
            AssistantFixture(answer(findings=[fact("unknown")])),
            AssistantFixture({**answer(), "start_training": True}),
            AssistantFixture(answer(), finish_reason="length"),
        ):
            with self.subTest(fixture=fixture), self.assertRaises(sft_assistant.AssistantOutputError):
                sft_assistant.ask_assistant("进度？", mode="status", model="deepseek-fixture", provider=fixture)

    def test_runtime_uses_dedicated_model_and_key_with_existing_transport(self):
        payload = {
            "model": "deepseek-assist-app", "id": "completion-1",
            "choices": [{"message": {"content": json.dumps(answer())}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 19, "completion_tokens": 5},
        }
        response = io.BytesIO(json.dumps(payload).encode())
        response.headers = {"x-request-id": "request-1"}
        variables = {
            "SFT_ASSISTANT_API_KEY": "assistant-fixture-key", "DEEPSEEK_API_KEY": "judge-fixture-key",
            "SFT_ASSISTANT_MODEL": "deepseek-assist-app",
        }
        with patch.dict(os.environ, variables, clear=True), patch.object(deepseek_judge, "build_opener") as opener:
            opener.return_value.open.return_value = response
            result = sft_assistant.ask_assistant("现在怎么样？")
            request = opener.return_value.open.call_args.args[0]
        self.assertEqual(request.full_url, deepseek_judge.ENDPOINT)
        self.assertEqual(request.get_header("Authorization"), "Bearer assistant-fixture-key")
        self.assertEqual(json.loads(request.data.decode("utf-8"))["thinking"], {"type": "disabled"})
        self.assertEqual(result["provenance"]["protocol"], deepseek_judge.PROTOCOL_VERSION)
        self.assertEqual(result["provenance"]["requested_model"], "deepseek-assist-app")
        self.assertEqual(result["provenance"]["prompt_tokens"], 19)
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "unused-judge-fixture"}, clear=True):
            with self.assertRaisesRegex(deepseek_judge.DeepSeekAPIError, "SFT_ASSISTANT_API_KEY"):
                sft_assistant.DeepSeekAssistant()

    def test_configured_endpoint_normalizes_and_validates_openai_compatible_urls(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(sft_assistant.configured_endpoint(), deepseek_judge.ENDPOINT)
        self.assertEqual(
            sft_assistant.configured_endpoint("https://api.example.com"),
            "https://api.example.com/v1/chat/completions",
        )
        self.assertEqual(
            sft_assistant.configured_endpoint("https://api.example.com/v1/"),
            "https://api.example.com/v1/chat/completions",
        )
        self.assertEqual(
            sft_assistant.configured_endpoint("https://api.example.com/v1/chat/completions"),
            "https://api.example.com/v1/chat/completions",
        )
        self.assertEqual(
            sft_assistant.configured_endpoint("http://127.0.0.1:8000/v1"),
            "http://127.0.0.1:8000/v1/chat/completions",
        )
        for bad in (
            "http://api.example.com",
            "https://user:pass@api.example.com",
            "https://api.example.com/v1?key=123",
            "https://api.example.com/v1\nX-Injected: 1",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                sft_assistant.configured_endpoint(bad)

    def test_runtime_supports_custom_openai_compatible_endpoint_and_non_deepseek_model(self):
        payload = {
            "model": "gpt-4o-mini",
            "id": "resp-custom-1",
            "choices": [{"message": {"content": json.dumps(answer())}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 42, "completion_tokens": 11},
        }
        response = io.BytesIO(json.dumps(payload).encode())
        response.headers = {"X-Request-Id": "req-custom-1"}
        variables = {
            "SFT_ASSISTANT_BASE_URL": "https://api.example.com",
            "SFT_ASSISTANT_API_KEY": "custom-fixture-key",
            "SFT_ASSISTANT_MODEL": "gpt-4o-mini",
        }
        with patch.dict(os.environ, variables, clear=True), patch.object(deepseek_judge, "build_opener") as opener:
            opener.return_value.open.return_value = response
            result = sft_assistant.ask_assistant("请汇总实验状态。")
            request = opener.return_value.open.call_args.args[0]
        sent = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request.full_url, "https://api.example.com/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer custom-fixture-key")
        self.assertEqual(sent["model"], "gpt-4o-mini")
        self.assertNotIn("thinking", sent)
        self.assertEqual(result["provenance"]["protocol"], sft_assistant.OPENAI_PROTOCOL_VERSION)
        self.assertEqual(result["provenance"]["endpoint_host"], "api.example.com")
        self.assertEqual(result["provenance"]["requested_model"], "gpt-4o-mini")
        self.assertEqual(result["provenance"]["reported_model"], "gpt-4o-mini")
        self.assertEqual(result["provenance"]["request_id"], "req-custom-1")
        self.assertEqual(result["provenance"]["prompt_tokens"], 42)
        self.assertEqual(result["provenance"]["generation_tokens"], 11)


if __name__ == "__main__":
    unittest.main()
