"""Loopback-only OpenAI-compatible Qwen adapter for the existing V4 teacher policy.

Inference runs in a separate ROCm process, so the Minecraft API runner can
keep using its existing lightweight Python environment.
"""
from __future__ import annotations

import json
import os
from urllib.parse import urlparse

import requests

try:
    from shared.core import ServiceError
except ImportError:
    from harness.shared.core import ServiceError


MODEL_ID = "qwen3.5-9b"
DEFAULT_URL = "http://127.0.0.1:18791/v1/chat/completions"
MODEL_27B_ID = "qwen3.8-27b-q8_0"
DEFAULT_27B_URL = "http://127.0.0.1:18792/v1/chat/completions"
QWEN27_FORMAT_HINT = "\n【本地27B输出效率】严格输出上述 JSON；thought 简短，plan 保留当前目标与下一步，memory 保留必要事实，禁止输出解释或 Markdown。"
QWEN_FORMAT_HINT = (
    "\n【本地Qwen 256-token专用输出格式，优先于前文冗长JSON示例】"
    '仅输出{"reason":"简短真实理由","skill":"技能名","args":{...}}；'
    "不输出thought、plan、memory，它们由Harness保留上次状态。"
    "无代码块、解释或多余字段；reason≤45字，优先保证合法skill与参数。"
    "真实危险优先处理，技能的物理安全检查仍由Harness执行。"
    "explore_move需direction或x/z；gather_block需block_types/count；"
    "craft_chain需item；mine_down需target_y；interact_world需action；"
    "scan_surroundings需block_types；smelt_item需input_item；"
    "combat_engage可用mode=flee或attack。"
)


def local_endpoint() -> str:
    url = os.environ.get("MC_LOCAL_QWEN_URL", DEFAULT_URL)
    parsed = urlparse(url)
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "::1")
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path != "/v1/chat/completions"):
        raise ValueError("local Qwen URL must be an exact loopback chat/completions URL")
    return url


class LocalQwenTeacher:
    """Provide the same ask/close contract as shared.core.DeepSeek."""

    model_id = MODEL_ID
    format_hint = QWEN_FORMAT_HINT

    def __init__(self, url: str | None = None, *, timeout: int = 90):
        self.url = url or local_endpoint()
        parsed = urlparse(self.url)
        if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "::1")
                or parsed.path != "/v1/chat/completions" or parsed.query or parsed.fragment):
            raise ValueError("Local Qwen model must be hosted on loopback")
        self.timeout = timeout
        self.session = requests.Session()

    def check_ready(self):
        """Fail before live actions if the intended local model is unavailable."""
        url = self.url.rsplit("/v1/chat/completions", 1)[0] + "/health"
        try:
            response = self.session.get(url, timeout=(2, 4))
            response.raise_for_status()
            state = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise ServiceError("local_qwen_not_ready") from exc
        if not isinstance(state, dict) or state.get("ready") is not True or state.get("model") != MODEL_ID:
            raise ServiceError("local_qwen_wrong_model")

    supports_temperature = True

    def ask(self, model: str, system: str, observation: dict, *,
            max_tokens: int = 256, thinking: bool = False,
            messages: list[dict] | None = None,
            temperature: float | None = None,
            top_p: float | None = None) -> tuple[dict, dict]:
        if model != self.model_id:
            raise ValueError("unexpected local model ID")
        if thinking:
            raise ValueError("local Qwen thinking mode is not enabled")
        if messages is None:
            messages = [
                {"role": "system", "content": system + self.format_hint},
                {"role": "user", "content": json.dumps(
                    {k: v for k, v in observation.items() if not k.startswith("_")},
                    ensure_ascii=False, separators=(",", ":"))},
            ]
        else:
            messages = [dict(message) for message in messages]
            if messages and messages[0].get("role") == "system":
                messages[0]["content"] += self.format_hint
        temp = 0 if temperature is None else float(temperature)
        payload = {"model": self.model_id, "messages": messages, "max_tokens": max_tokens,
                   "temperature": temp, "stream": False,
                   "response_format": {"type": "json_object"}}
        if temp > 0:
            payload["top_p"] = 0.9 if top_p is None else float(top_p)
        self._prepare_payload(payload)
        try:
            response = self._post(payload)
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ServiceError("teacher_output_truncated")
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ServiceError("teacher_empty_response")
            try:
                parsed = json.loads(content)
            except ValueError as exc:
                err = ServiceError("teacher_invalid_json")
                err.raw_model_output = content[:4000]
                raise err from exc
            if not isinstance(parsed, dict):
                raise ServiceError("teacher_not_object")
            return parsed, dict(data.get("usage") or {})
        except requests.RequestException as exc:
            raise ServiceError("local_qwen_unreachable", type(exc).__name__) from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ServiceError("teacher_invalid_json") from exc

    def _prepare_payload(self, payload):
        pass

    def _post(self, payload):
        return self.session.post(self.url, json=payload, timeout=(3, self.timeout))

    def close(self):
        self.session.close()


class LocalQwen27BTeacher(LocalQwenTeacher):
    """Explicit Q8_0 llama.cpp provider; preserves the V6 plan/memory contract."""

    model_id = MODEL_27B_ID
    format_hint = QWEN27_FORMAT_HINT

    def __init__(self, url=None, *, timeout=90):
        super().__init__(url or DEFAULT_27B_URL, timeout=timeout)

    def check_ready(self):
        base = self.url.rsplit("/v1/chat/completions", 1)[0]
        try:
            response = self.session.get(base + "/health", timeout=(2, 4))
            response.raise_for_status()
            state = response.json()
            response = self.session.get(base + "/v1/models", timeout=(2, 4))
            response.raise_for_status()
            models = response.json()["data"]
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            raise ServiceError("local_qwen_not_ready") from exc
        if not isinstance(state, dict) or state.get("status") != "ok":
            raise ServiceError("local_qwen_not_ready")
        if not any(m.get("id") == self.model_id and
                   m.get("meta", {}).get("ftype") == "Q8_0" and
                   26_000_000_000 <= m.get("meta", {}).get("n_params", 0) < 29_000_000_000
                   for m in models):
            raise ServiceError("local_qwen_wrong_model")

    def _prepare_payload(self, payload):
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["cache_prompt"] = True

    def _post(self, payload):
        try:
            from shared.experiment_support import model_request, model_response, model_error
        except ImportError:
            from harness.shared.experiment_support import model_request, model_response, model_error
        call_id = model_request(payload, self.url, self.timeout)
        try:
            response = super()._post(payload)
            model_response(call_id, response)
            return response
        except requests.RequestException as exc:
            model_error(call_id, type(exc).__name__)
            raise
