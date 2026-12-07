"""Private single-GPU Qwen3.5-9B inference server for Agent V4.

Start with the model environment's Python. No Minecraft APIs or credentials are
used by this process; only the bounded OpenAI-compatible chat endpoint exists.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import time
import uuid
from pathlib import Path

MODEL_ID = "qwen3.5-9b"
DEFAULT_MODEL_PATH = Path("/root/lsm-workspace/minecraft-model/models/Qwen3.5-9B")


def validate_request(payload: dict, *, max_new_tokens: int) -> tuple[list[dict], int]:
    if not isinstance(payload, dict) or payload.get("model") != MODEL_ID:
        raise ValueError("unknown model")
    messages = payload.get("messages")
    if (not isinstance(messages, list) or not 1 <= len(messages) <= 12
            or not all(isinstance(m, dict) and m.get("role") in
                       ("system", "user", "assistant") and
                       isinstance(m.get("content"), str) for m in messages)):
        raise ValueError("invalid messages")
    requested = payload.get("max_tokens", 256)
    if type(requested) is not int or not 1 <= requested <= max_new_tokens:
        raise ValueError("max_tokens out of range")
    if payload.get("stream", False) is not False:
        raise ValueError("streaming is not supported")
    return messages, requested


class Inference:
    def __init__(self, model_path: Path, max_input_tokens: int):
        import torch
        from transformers import AutoTokenizer
        from model_bench.model_loader import load_model

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Qwen server requires exactly one visible ROCm/CUDA GPU")
        if not model_path.is_dir():
            raise FileNotFoundError(model_path)
        self.torch = torch
        self.max_input_tokens = max_input_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), local_files_only=True, trust_remote_code=False)
        self.model = load_model(str(model_path), "sdpa").to("cuda").eval()
        torch.cuda.synchronize()

    def generate(self, messages: list[dict], max_tokens: int) -> tuple[str, int, int, float, str]:
        try:
            encoded = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_tensors="pt", enable_thinking=False)
        except TypeError:
            encoded = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_tensors="pt")
        if isinstance(encoded, Mapping):
            tokens = encoded["input_ids"].to("cuda")
            mask = encoded.get("attention_mask")
            mask = mask.to("cuda") if mask is not None else self.torch.ones_like(tokens)
        else:
            tokens = encoded.to("cuda")
            mask = self.torch.ones_like(tokens)
        input_count = tokens.shape[-1]
        if input_count > self.max_input_tokens:
            raise ValueError(f"input_too_long:{input_count}")
        start = time.monotonic()
        with self.torch.inference_mode():
            output = self.model.generate(
                tokens, attention_mask=mask, do_sample=False,
                max_new_tokens=max_tokens,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        self.torch.cuda.synchronize()
        generated = output[0, input_count:]
        result = self.tokenizer.decode(generated, skip_special_tokens=True)
        output_count = len(generated)
        finish_reason = "length" if output_count >= max_tokens else "stop"
        return result, input_count, output_count, time.monotonic() - start, finish_reason


class Handler(BaseHTTPRequestHandler):
    inference: Inference
    max_new_tokens: int

    def send_json(self, status: int, data: dict):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"ok": True, "model": MODEL_ID, "ready": True})
        elif self.path == "/v1/models":
            self.send_json(200, {"object": "list", "data": [
                {"id": MODEL_ID, "object": "model"}]})
        else:
            self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
            if not 0 < length <= 1_000_000:
                raise ValueError("request size out of range")
            payload = json.loads(self.rfile.read(length))
            messages, limit = validate_request(payload, max_new_tokens=self.max_new_tokens)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.send_json(400, {"error": {"type": "bad_request", "message": str(exc)[:100]}})
            return
        try:
            content, prompt_tokens, completion_tokens, elapsed, finish_reason = (
                self.inference.generate(messages, limit))
        except ValueError as exc:
            self.send_json(422, {"error": {"type": "bad_input", "message": str(exc)[:100]}})
            return
        except Exception as exc:
            print(f"inference_failed type={type(exc).__name__}", flush=True)
            self.send_json(503, {"error": {"type": "inference_failed"}})
            return
        print(f"inference latency_s={elapsed:.2f} prompt_tokens={prompt_tokens} "
              f"output_tokens={completion_tokens} finish={finish_reason}", flush=True)
        self.send_json(200, {
            "id": "chatcmpl-" + uuid.uuid4().hex[:12], "object": "chat.completion",
            "created": int(time.time()), "model": MODEL_ID,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
        })

    def log_message(self, fmt, *args):
        # Deliberately avoid dumping prompts or responses to stdout.
        pass


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--port", type=int, default=18791)
    parser.add_argument("--max-input-tokens", type=int, default=16384)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        parser.error("port out of range")
    if not 512 <= args.max_input_tokens <= 32768:
        parser.error("max-input-tokens out of range")
    if not 1 <= args.max_new_tokens <= 1024:
        parser.error("max-new-tokens out of range")
    started = time.monotonic()
    inference = Inference(args.model_path, args.max_input_tokens)
    Handler.inference = inference
    Handler.max_new_tokens = args.max_new_tokens
    print(f"model_ready model={MODEL_ID} load_s={time.monotonic()-started:.2f} "
          f"address=127.0.0.1:{args.port}", flush=True)
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
