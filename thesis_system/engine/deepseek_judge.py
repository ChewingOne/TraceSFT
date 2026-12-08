"""DeepSeek chat completions for the evidence-constrained judge."""

import json
import os
import re
from datetime import datetime, timezone
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


ENDPOINT = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-v4-pro"
PROTOCOL_VERSION = "deepseek-chat-nonthinking/1"
MODELS = ("deepseek-v4-pro", "deepseek-flash")


class DeepSeekAPIError(RuntimeError):
    def __init__(self, message, *, status_code=None):
        super().__init__(message)
        self.status_code = status_code


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def validate_model(model):
    if not isinstance(model, str) or not re.fullmatch(r"deepseek-[a-z0-9.-]{1,64}", model):
        raise ValueError("请指定有效的 DeepSeek 模型标识。")
    return model


class DeepSeekJudge:
    def __init__(self, model=DEFAULT_MODEL, *, timeout=90):
        self.model = validate_model(model)
        self.timeout = timeout
        self._key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not self._key:
            raise DeepSeekAPIError("运行环境缺少 DEEPSEEK_API_KEY。")
        self._opener = build_opener(_NoRedirect())

    def generate_messages(self, messages, *, max_tokens):
        body = {
            "model": self.model, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0, "thinking": {"type": "disabled"}, "stream": False,
        }
        req = Request(
            ENDPOINT, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self._key},
            method="POST",
        )
        started = perf_counter()
        requested_at = datetime.now(timezone.utc).isoformat()
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                data = json.load(resp)
                request_id = resp.headers.get("x-request-id") or resp.headers.get("x-ds-trace-id")
        except HTTPError as exc:
            exc.close()
            raise DeepSeekAPIError(f"DeepSeek 服务返回 HTTP {exc.code}。", status_code=exc.code) from None
        except (URLError, OSError) as exc:
            raise DeepSeekAPIError(f"DeepSeek 网络请求未完成（{type(exc).__name__}）。") from None
        except (ValueError, UnicodeError):
            raise DeepSeekAPIError("DeepSeek 服务返回的 HTTP 正文无法解析。") from None
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"]
            usage = data["usage"]
            response_id, reported_model = data["id"], data["model"]
            counts = (usage["prompt_tokens"], usage["completion_tokens"])
            if not all(isinstance(x, str) and x for x in (response_id, reported_model, choice["finish_reason"])):
                raise ValueError
            if not isinstance(text, str) or not all(type(x) is int and x >= 0 for x in counts):
                raise ValueError
        except (KeyError, IndexError, TypeError, ValueError):
            raise DeepSeekAPIError("DeepSeek 响应缺少完整的裁判内容、模型标识或用量。") from None
        return {
            "response": text, "finish_reason": choice["finish_reason"],
            "prompt_tokens": counts[0], "generation_tokens": counts[1], "usage": usage,
            "requested_model": self.model, "reported_model": reported_model,
            "response_id": response_id, "request_id": request_id, "requested_at_utc": requested_at,
            "latency_ms": round((perf_counter() - started) * 1000, 2),
        }
