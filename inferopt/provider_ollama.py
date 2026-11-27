"""Optional inference on local Ollama weights, bounded by host memory headroom."""

import asyncio
import json
import re
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import httpx

from .provider_common import (
    ProviderError,
    check_parameters,
    check_status,
    discovery,
    model_tier,
    nonnegative_int,
    object_from_line,
    protocol_error,
    transport_error,
)
from .provider_openrouter import chat_payload


def available_memory_bytes() -> int:
    """Estimate memory available for a new runner. An unavailable estimate disables loading."""
    try:
        if sys.platform == "darwin":
            result = subprocess.run(
                ["/usr/bin/vm_stat"], capture_output=True, text=True, timeout=2, check=True
            )
            page = re.search(r"page size of (\d+) bytes", result.stdout)
            counts = re.findall(
                r"^Pages (?:free|inactive|speculative):\s+(\d+)\.", result.stdout, re.MULTILINE
            )
            return int(page[1]) * sum(map(int, counts)) if page else 0
        info = Path("/proc/meminfo").read_text()
        available = re.search(r"^MemAvailable:\s+(\d+) kB", info, re.MULTILINE)
        return int(available[1]) * 1024 if available else 0
    except (OSError, subprocess.SubprocessError):
        return 0


def is_local(model: dict) -> bool:
    return not (
        model.get("remote_model")
        or model.get("remote_host")
        or "cloud" in str(model.get("model", "")).lower()
    )


class Ollama:
    def __init__(self, client: httpx.AsyncClient, origin: str, memory_bytes: int | None, tiers: dict):
        self.client = client
        self.origin = origin.rstrip("/")
        self.memory_bytes = memory_bytes
        self.tiers = tiers

    async def models(self) -> list[dict]:
        budget = self.memory_bytes
        if budget is None:
            budget = await asyncio.to_thread(available_memory_bytes)
        data = await discovery(self.client, "GET", self.origin + "/api/tags")
        tags = data.get("models")
        if not isinstance(tags, list):
            raise protocol_error(False)
        resident = await discovery(self.client, "GET", self.origin + "/api/ps")
        running = {
            m["digest"]: m
            for m in resident.get("models", [])
            if isinstance(m, dict) and isinstance(m.get("digest"), str)
        }
        result = []
        for tag in tags:
            if not isinstance(tag, dict) or not is_local(tag):
                continue
            name = tag.get("model") or tag.get("name")
            size = tag.get("size")
            loaded = running.get(tag.get("digest"), {})
            resident_bytes = loaded.get("size", 0)
            headroom = budget + (resident_bytes if nonnegative_int(resident_bytes) else 0)
            if (
                not isinstance(name, str)
                or not nonnegative_int(size)
                or size <= 0
                or size + 384 * 2**20 > headroom
            ):
                continue
            if "cloud" in name.lower():
                continue
            try:
                detail = await discovery(
                    self.client, "POST", self.origin + "/api/show", json={"model": name}
                )
            except ProviderError as exc:
                if exc.status == 404:  # Removed between list and show.
                    continue
                raise
            caps = detail.get("capabilities", [])
            info = detail.get("model_info") or {}
            if not is_local(detail) or "completion" not in caps or not isinstance(info, dict):
                continue
            ctx = info.get(f"{info.get('general.architecture', '')}.context_length")
            if not nonnegative_int(ctx) or ctx < 1:
                continue
            # Leave room for the KV cache and runtime. Limit the actual daemon context
            # to the same window exposed to the router. This is a sizing heuristic.
            ctx = min(
                ctx,
                8192
                if headroom >= 16 * 2**30
                else 4096
                if headroom >= 8 * 2**30
                else 2048
                if headroom >= 4 * 2**30
                else 1024,
            )
            if (
                loaded
                and nonnegative_int(loaded.get("context_length"))
                and loaded["context_length"] > 0
            ):
                ctx = min(ctx, loaded["context_length"])
            arch = info.get("general.architecture", "")
            layers = info.get(f"{arch}.block_count")
            heads = info.get(f"{arch}.attention.head_count")
            kv_heads = info.get(f"{arch}.attention.head_count_kv", heads)
            hidden = info.get(f"{arch}.embedding_length")
            if all(nonnegative_int(n) and n > 0 for n in (layers, heads, kv_heads, hidden)):
                key_dim = info.get(f"{arch}.attention.key_length") or hidden // heads
                value_dim = info.get(f"{arch}.attention.value_length") or hidden // heads
                # Two bytes per cached scalar at default F16. Preserve headroom for
                # compute buffers and the rest of the system. This is an admission estimate.
                kv_bytes = 2 * layers * kv_heads * (key_dim + value_dim) * ctx
                estimated_bytes = size + kv_bytes + max(384 * 2**20, int(size * 0.15)) + 128 * 2**20
            else:
                estimated_bytes = int(size / 0.70)
            if not loaded and estimated_bytes > headroom:
                continue
            params = [
                "max_tokens",
                "response_format",
                "structured_outputs",
                "temperature",
                "top_p",
                "seed",
                "stop",
                "frequency_penalty",
                "presence_penalty",
            ]
            if "tools" in caps:
                params.append("tools")
            think = (detail.get("thinking") or {}).get("values", [])
            efforts = [level for level in ("low", "medium", "high") if level in think]
            if "thinking" in caps and efforts:
                params.append("reasoning")
            mid = "ollama/" + name
            dims = (detail.get("details") or {}).get("parameter_size", "")
            result.append(
                {
                    "id": mid,
                    "provider": "ollama",
                    "tier": self.tiers.get(mid, model_tier(dims or name)),
                    "context_length": ctx,
                    "supported_parameters": params,
                    "thinking_values": think,
                    "reasoning_efforts": efforts,
                    "input_price": 0.0,
                    "output_price": 0.0,
                    "available": True,
                    "paid": False,
                    "quantization": (tag.get("details") or {}).get("quantization_level"),
                    "size_bytes": size,
                    "estimated_runner_and_headroom_bytes": estimated_bytes,
                    "version": tag.get("digest"),
                    "runtime_context": ctx,
                }
            )
        return sorted(result, key=lambda m: m["id"])

    async def generate(self, selected, request, max_tokens, reasoning, _reserved_usd):
        model = next((m for m in await self.models() if m["id"] == selected.get("id")), None)
        if not model or model["version"] != selected.get("version"):
            raise ProviderError(503, "local_model_changed_or_unavailable", retryable=True)
        model["context_length"] = min(model["context_length"], selected["context_length"])
        check_parameters(model, request, max_tokens, reasoning)
        safe = chat_payload(request)
        messages = []
        call_names = {}
        for row in safe["messages"]:
            msg = {k: v for k, v in row.items() if k in {"role", "content"}}
            msg["content"] = msg.get("content") or ""
            if row.get("tool_calls"):
                calls = []
                for call in row["tool_calls"]:
                    fn = call["function"]
                    try:
                        args = json.loads(fn["arguments"])
                    except (TypeError, ValueError, KeyError) as exc:
                        raise ProviderError(400, "invalid_tool_arguments") from exc
                    calls.append({"function": {"name": fn["name"], "arguments": args}})
                    call_names[call["id"]] = fn["name"]
                msg["tool_calls"] = calls
            if row.get("role") == "tool":
                tool_name = call_names.get(row.get("tool_call_id")) or row.get("name")
                if tool_name:
                    msg["tool_name"] = tool_name
            messages.append(msg)
        options = {
            k: safe[k]
            for k in ("temperature", "top_p", "seed", "stop", "frequency_penalty", "presence_penalty")
            if k in safe
        }
        if isinstance(options.get("stop"), str):
            options["stop"] = [options["stop"]]
        options.update(num_predict=max_tokens, num_ctx=model["context_length"])
        body = {
            "model": model["id"].removeprefix("ollama/"),
            "messages": messages,
            "stream": True,
            "options": options,
        }
        if "tools" in safe:
            body["tools"] = safe["tools"]
        fmt = safe.get("response_format", {})
        if fmt.get("type") == "json_object":
            body["format"] = "json"
        if fmt.get("type") == "json_schema":
            body["format"] = fmt["json_schema"]["schema"]
        if not reasoning and False in model["thinking_values"]:
            body["think"] = False
        if reasoning:
            effort = reasoning.get("effort")
            vals = model["thinking_values"]
            if "max_tokens" in reasoning:
                raise ProviderError(400, "unsupported_reasoning_budget")
            if effort in vals:
                body["think"] = effort
            elif effort == "none" and False in vals:
                body["think"] = False
            else:
                raise ProviderError(400, "unsupported_reasoning_effort")

        try:
            async with self.client.stream("POST", self.origin + "/api/chat", json=body) as resp:
                check_status(resp, inference=True)
                call_index = 0
                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    item = object_from_line(line)
                    if item.get("error"):
                        raise ProviderError(
                            502, "provider_stream_error", dispatched=True, retryable=True
                        )
                    message = item.get("message", {})
                    if not isinstance(message, dict):
                        raise protocol_error()
                    if message.get("content"):
                        yield {"content": message["content"]}
                    for call in message.get("tool_calls") or []:
                        fn = call.get("function", {})
                        if not isinstance(fn.get("name"), str) or not isinstance(
                            fn.get("arguments"), dict
                        ):
                            raise protocol_error()
                        yield {
                            "tool_calls": [
                                {
                                    "index": call_index,
                                    "id": "call_" + uuid4().hex,
                                    "type": "function",
                                    "function": {
                                        "name": fn["name"],
                                        "arguments": json.dumps(fn["arguments"], separators=(",", ":")),
                                    },
                                }
                            ]
                        }
                        call_index += 1
                    if item.get("done") is True:
                        reason = item.get("done_reason") or "stop"
                        yield {
                            "finish_reason": "tool_calls" if call_index and reason == "stop" else reason
                        }
                        if nonnegative_int(item.get("prompt_eval_count")) and nonnegative_int(
                            item.get("eval_count")
                        ):
                            yield {
                                "usage": {
                                    "prompt_tokens": item["prompt_eval_count"],
                                    "completion_tokens": item["eval_count"],
                                    "cost": 0.0,
                                }
                            }
                        return
                raise protocol_error()
        except httpx.RequestError as exc:
            raise transport_error(exc, inference=True) from exc
