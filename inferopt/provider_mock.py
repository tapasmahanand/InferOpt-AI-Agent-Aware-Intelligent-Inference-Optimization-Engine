"""Deterministic development adapter with its own observable byte-based meter."""

import asyncio
import hashlib
import json
import operator
import re
from collections import deque

from . import mock_tasks
from .provider_common import ProviderError, check_parameters


def compact(value) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, sort_keys=True)


def token_count(text: str) -> int:
    return (len(text.encode("utf-8")) + 3) // 4


def mock_prompt_tokens(request: dict) -> int:
    fields = ("messages", "tools", "response_format", "tool_choice")
    return token_count(compact({k: request[k] for k in fields if k in request}))


def field_value(schema, prompt, name=""):
    # Fixture values for interactive schema/tool examples; tests still validate the result.
    if "const" in schema:
        return schema["const"]
    if schema.get("enum"):
        return schema["enum"][0]
    kind = schema.get("type", "object")
    if kind == "object":
        return {k: field_value(v, prompt, k) for k, v in schema.get("properties", {}).items()}
    if kind == "array":
        return []
    if kind == "boolean":
        return True
    if kind == "null":
        return None
    match = (
        re.search(rf"\b{re.escape(name)}\b[\s\"':=]+([\w.+-]+)", prompt, re.IGNORECASE)
        if name
        else None
    )
    if kind in {"integer", "number"}:
        num = re.search(r"-?\d+", match[1] if match else prompt)
        return int(num[0]) if num else 0
    return match[1] if match else prompt[:96]


def generic_reply(prompt: str) -> str:
    arithmetic = re.search(r"(-?\d{1,10})\s*([+*×-])\s*(-?\d{1,10})\b", prompt)
    if arithmetic:
        op = {"+": operator.add, "-": operator.sub, "*": operator.mul, "×": operator.mul}[arithmetic[2]]
        return str(op(int(arithmetic[1]), int(arithmetic[3])))
    if re.search("summari[sz]e|summary", prompt, re.IGNORECASE):
        passage = re.split(r":|\n", prompt, maxsplit=1)[-1].strip()
        return re.split(r"(?<=[.!?])\s+", passage, maxsplit=1)[0]
    if re.search(r"\b(cache|caching)\b", prompt, re.IGNORECASE):
        return "A cache stores a previous result. Reusing it can save a model call when the input and permissions match."
    if re.search(r"\b(ttft|first token)\b", prompt, re.IGNORECASE):
        return "Time to first token measures the interval between request submission and the first generated output."
    return "Offline mock received “" + prompt[:180].strip() + "”."


class Mock:
    def __init__(self, faults):
        self.faults = deque(faults)
        known = {
            "ok",
            "rate_limit",
            "unavailable",
            "timeout",
            "partial",
            "missing_usage",
            "invalid_output",
        }
        if any(f not in known for f in self.faults):
            raise ValueError("Unknown mock fault")

    async def models(self):
        common = [
            "max_tokens",
            "temperature",
            "top_p",
            "stop",
            "seed",
            "frequency_penalty",
            "presence_penalty",
            "response_format",
            "structured_outputs",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
        ]
        return [
            {
                "id": f"mock/{t}",
                "provider": "mock",
                "tier": t,
                "supported_parameters": [*common, *(["reasoning"] if t != "small" else [])],
                "context_length": size,
                "input_price": 0.0,
                "output_price": 0.0,
                "available": True,
                "paid": False,
                "version": "mock-v1",
            }
            for t, size in (("small", 16384), ("medium", 32768), ("large", 65536))
        ]

    async def generate(self, selected, request, max_tokens, reasoning, _reserved_usd):
        model = next((m for m in await self.models() if m["id"] == selected.get("id")), None)
        if not model:
            raise ProviderError(404, "model_unavailable")
        check_parameters(model, request, max_tokens, reasoning)
        fault = self.faults.popleft() if self.faults else "ok"
        if fault == "rate_limit":
            raise ProviderError(429, "provider_http_429", retryable=True, retry_after=0.005)
        if fault == "unavailable":
            raise ProviderError(503, "provider_unreachable", retryable=True)
        if fault == "timeout":
            raise ProviderError(504, "provider_timeout", retryable=True, dispatched=True)
        if fault == "partial":
            yield {"content": "Interrupted"}
            raise ProviderError(502, "provider_stream_error", retryable=True, dispatched=True)

        prompt = next(
            (m.get("content") or "" for m in reversed(request["messages"]) if m["role"] == "user"), ""
        )
        tools = request.get("tools") or []
        choice = request.get("tool_choice")
        forced_name = choice.get("function", {}).get("name") if isinstance(choice, dict) else None
        tool = next(
            (t["function"] for t in tools if not forced_name or t["function"]["name"] == forced_name),
            None,
        )
        result = mock_tasks.respond(request, model["tier"])
        reason = "stop"
        if (
            tool
            and choice != "none"
            and request["messages"][-1]["role"] != "tool"
            and fault != "invalid_output"
        ):
            args = compact(field_value(tool.get("parameters", {}), prompt))
            fn = {"name": tool["name"], "arguments": args}
            completion = compact(fn)
            if token_count(completion) <= max_tokens:
                call_id = (
                    "call_"
                    + hashlib.sha256((compact(request["messages"]) + completion).encode()).hexdigest()[
                        :16
                    ]
                )
                yield {"tool_calls": [{"index": 0, "id": call_id, "type": "function", "function": fn}]}
                reason = "tool_calls"
            else:
                completion = ""
                reason = "length"
        else:
            fmt = request.get("response_format") or {}
            if fault == "invalid_output":
                completion = "\x01"
            elif result is not None:
                completion = result
            elif fmt.get("type") == "json_schema":
                completion = compact(field_value(fmt["json_schema"]["schema"], prompt))
            elif fmt.get("type") == "json_object":
                completion = compact({"result": generic_reply(prompt)})
            else:
                completion = generic_reply(prompt)
            stops = request.get("stop") or []
            for stop in [stops] if isinstance(stops, str) else stops:
                if stop:
                    completion = completion.split(stop, 1)[0]
            if token_count(completion) > max_tokens:
                completion = completion.encode()[: max_tokens * 4].decode(errors="ignore")
                reason = "length"
            for start in range(0, len(completion), 24):
                yield {"content": completion[start : start + 24]}
                await asyncio.sleep(0)
        yield {"finish_reason": reason}
        if fault != "missing_usage":
            yield {
                "usage": {
                    "prompt_tokens": mock_prompt_tokens(request),
                    "completion_tokens": token_count(completion),
                    "cost": 0.0,
                }
            }
