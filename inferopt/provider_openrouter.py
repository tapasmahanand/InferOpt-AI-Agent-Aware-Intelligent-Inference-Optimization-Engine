"""Catalog discovery, dispatch-time pricing guards, and OpenRouter SSE decoding."""

import math
import re
from decimal import Decimal, InvalidOperation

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

API = "https://openrouter.ai/api/v1"
PREFERRED = ("google/gemma-4-26b-a4b-it:free", "nvidia/nemotron-3-ultra-550b-a55b:free")
MODEL_ID = re.compile(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_][a-zA-Z0-9._-]*(?::free)?\Z")
CHAT_FIELDS = {
    "messages",
    "tools",
    "tool_choice",
    "temperature",
    "top_p",
    "seed",
    "stop",
    "frequency_penalty",
    "presence_penalty",
    "parallel_tool_calls",
    "response_format",
}


def decimal_price(value) -> Decimal | None:
    try:
        price = Decimal(str(value))
        if price.is_finite() and price >= 0 and math.isfinite(float(price)):
            return price
    except (InvalidOperation, ValueError, OverflowError):
        pass
    return None


def rates(pricing) -> dict | None:
    if not isinstance(pricing, dict) or not {"prompt", "completion"}.issubset(pricing):
        return None
    amounts = {key: decimal_price(value) for key, value in pricing.items()}
    if any(value is None for value in amounts.values()):
        return None
    # A charged request, tiered prices, cache writes, or additional billing dimensions
    # would invalidate a prompt + completion reservation. A cache-read discount fits it.
    for key, amount in amounts.items():
        if key in {"prompt", "completion"}:
            continue
        if key == "input_cache_read" and amount <= amounts["prompt"]:
            continue
        if amount != 0:
            return None
    return amounts


def chat_payload(request: dict) -> dict:
    payload = {k: v for k, v in request.items() if k in CHAT_FIELDS and v is not None}
    # Pass only ordinary text messages and client-defined functions across the billing
    # boundary. In particular, cache directives, file inputs and server tools cost extra.
    messages = []
    for message in payload.get("messages", []):
        if not isinstance(message, dict):
            raise ProviderError(400, "invalid_message")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise ProviderError(400, "unsupported_message_content")
        fields = {"role", "content", "name", "tool_calls", "tool_call_id"}
        messages.append({k: v for k, v in message.items() if k in fields})
    if not messages:
        raise ProviderError(400, "messages_required")
    payload["messages"] = messages
    if any(not isinstance(t, dict) or t.get("type") != "function" for t in payload.get("tools", [])):
        raise ProviderError(400, "unsupported_tool")
    return payload


class OpenRouter:
    def __init__(
        self,
        client: httpx.AsyncClient,
        key: str,
        paid_models: set[str],
        paid_max_usd: Decimal,
        tiers: dict[str, str],
    ):
        self.client = client
        self.key = key
        self.paid_models = paid_models
        self.paid_max_usd = paid_max_usd
        self.tiers = tiers

    @property
    def headers(self) -> dict:
        return {"Authorization": "Bearer " + self.key} if self.key else {}

    def normalize(self, raw) -> dict | None:
        if not isinstance(raw, dict):
            return None
        mid = raw.get("id", "")
        if not isinstance(mid, str) or not MODEL_ID.fullmatch(mid):
            return None
        pricing = rates(raw.get("pricing"))
        if not pricing:
            return None
        free = mid.endswith(":free")
        if free and any(pricing.values()):
            return None
        if not free and (
            mid not in self.paid_models or not self.paid_max_usd or mid.startswith("openrouter/")
        ):
            return None
        if not free and not (pricing["prompt"] or pricing["completion"]):
            return None
        architecture = raw.get("architecture") or {}
        if not isinstance(architecture, dict):
            return None
        if "text" not in (architecture.get("output_modalities") or []) or "text" not in (
            architecture.get("input_modalities") or []
        ):
            return None
        if "endpoints" in raw and "/api/v1/chat/completions" not in (raw["endpoints"] or []):
            return None
        ctx = raw.get("context_length")
        params = raw.get("supported_parameters")
        if not nonnegative_int(ctx) or not ctx or not isinstance(params, list):
            return None
        supported = sorted(p for p in params if isinstance(p, str))
        if not {"max_tokens", "max_completion_tokens"}.intersection(supported):
            return None
        top = raw.get("top_provider") or {}
        max_output = top.get("max_completion_tokens") if isinstance(top, dict) else None
        reasoning_info = raw.get("reasoning")
        declared = reasoning_info.get("supported_efforts") if isinstance(reasoning_info, dict) else None
        efforts = (
            [e for e in ("low", "medium", "high") if e in declared]
            if isinstance(declared, list)
            else None
        )
        if efforts == [] and "reasoning" in supported:
            supported.remove("reasoning")
        return {
            "id": mid,
            "provider": "openrouter",
            "tier": self.tiers.get(mid, model_tier(mid)),
            "context_length": ctx,
            "supported_parameters": supported,
            "max_completion_tokens": max_output if nonnegative_int(max_output) and max_output else None,
            "reasoning_efforts": efforts,
            "version": raw.get("canonical_slug") or mid,
            "input_price": float(pricing["prompt"]),
            "output_price": float(pricing["completion"]),
            "available": True,
            "paid": not free,
        }

    async def models(self) -> list[dict]:
        data = await discovery(self.client, "GET", API + "/models", headers=self.headers)
        if not isinstance(data.get("data"), list):
            raise protocol_error(False)
        models = [m for row in data["data"] if (m := self.normalize(row))]
        return sorted(models, key=lambda m: (m["id"] not in PREFERRED, m["id"]))

    async def paid_endpoint(self, model: dict, pricing: dict, max_tokens: int) -> str:
        mid = model["id"]
        info = await discovery(
            self.client, "GET", f"{API}/models/{mid}/endpoints", headers=self.headers
        )
        details = info.get("data")
        if (
            not isinstance(details, dict)
            or details.get("id") != mid
            or not isinstance(details.get("endpoints"), list)
        ):
            raise protocol_error(False)
        endpoints = details["endpoints"]

        def eligible(e):
            p = rates(e.get("pricing"))
            ctx = e.get("context_length")
            return (
                e.get("model_id") == mid
                and p
                and p["prompt"] <= pricing["prompt"]
                and p["completion"] <= pricing["completion"]
                and nonnegative_int(ctx)
                and max_tokens <= ctx <= model["context_length"]
                and e.get("status") == 0
                and e.get("service_tier") is None
            )

        # A base slug may match several sub-endpoints. Check every match before pinning.
        for tag in sorted(
            {e["tag"] for e in endpoints if isinstance(e, dict) and isinstance(e.get("tag"), str)}
        ):
            if not re.fullmatch(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*", tag):
                continue
            matches = [
                e
                for e in endpoints
                if isinstance(e, dict)
                and (e.get("tag") == tag or str(e.get("tag", "")).startswith(tag + "/"))
            ]
            if all(eligible(e) for e in matches):
                return tag
        raise ProviderError(403, "unbounded_endpoint_pricing")

    async def generate(self, selected, request, max_tokens, reasoning, reserved_usd):
        if not self.key:
            raise ProviderError(
                503, "openrouter_key_missing", "Set OPENROUTER_API_KEY for hosted inference"
            )
        mid = selected.get("id", "")
        if not isinstance(mid, str) or not MODEL_ID.fullmatch(mid):
            raise ProviderError(400, "invalid_model_id")
        raw = (await discovery(self.client, "GET", f"{API}/model/{mid}", headers=self.headers)).get(
            "data"
        )
        model = self.normalize(raw)
        if not model or model["id"] != mid:
            raise ProviderError(503, "model_no_longer_eligible", retryable=True)
        # A larger fresh window exceeds the prompt-token liability the engine reserved.
        if model["context_length"] > selected.get("context_length", 0):
            raise ProviderError(503, "model_context_changed", retryable=True)
        check_parameters(model, request, max_tokens, reasoning)
        payload = chat_payload(request)
        pricing = rates(raw["pricing"])
        prefs = {
            "require_parameters": True,
            "max_price": {
                "prompt": float(pricing["prompt"] * 1_000_000),
                "completion": float(pricing["completion"] * 1_000_000),
                "request": 0,
                "image": 0,
            },
        }
        if model["paid"]:
            bound = pricing["prompt"] * model["context_length"] + pricing["completion"] * max_tokens
            reserved = decimal_price(reserved_usd)
            if (
                request.get("model") != mid
                or reserved is None
                or bound > min(reserved, self.paid_max_usd)
            ):
                raise ProviderError(403, "paid_dispatch_requires_reservation")
            prefs.update(
                only=[await self.paid_endpoint(model, pricing, max_tokens)], allow_fallbacks=False
            )
        limit_key = (
            "max_tokens" if "max_tokens" in model["supported_parameters"] else "max_completion_tokens"
        )
        payload.update(
            model=mid,
            stream=True,
            stream_options={"include_usage": True},
            provider=prefs,
            plugins=[],
            **{limit_key: max_tokens},
        )
        if reasoning:
            payload["reasoning"] = reasoning
        try:
            async with self.client.stream(
                "POST", API + "/chat/completions", headers=self.headers, json=payload
            ) as resp:
                check_status(resp, inference=True)
                async for event in stream_events(resp):
                    yield event
        except httpx.RequestError as exc:
            raise transport_error(exc, inference=True) from exc


async def sse_frames(response):
    # Newlines in an SSE event are legal. HTTPX buffers fragmented UTF-8/network frames.
    lines = []
    async for line in response.aiter_lines():
        if not line:
            if lines:
                yield "\n".join(lines)
                lines = []
        elif line.startswith("data:"):
            lines.append(line[5:].removeprefix(" "))
    if lines:
        yield "\n".join(lines)


async def stream_events(response):
    finished = False
    async for data in sse_frames(response):
        if data == "[DONE]":
            if not finished:
                raise protocol_error()
            return
        chunk = object_from_line(data)
        if chunk.get("error"):
            err = chunk["error"]
            status = err.get("code") if isinstance(err, dict) else None
            status = status if type(status) is int and 400 <= status <= 599 else 502
            raise ProviderError(
                status,
                "provider_stream_error",
                retryable=status == 429 or status >= 500,
                dispatched=True,
            )
        choices = chunk.get("choices", [])
        if not isinstance(choices, list):
            raise protocol_error()
        for choice in choices:
            if not isinstance(choice, dict):
                raise protocol_error()
            delta = choice.get("delta", {})
            if not isinstance(delta, dict):
                raise protocol_error()
            if isinstance(delta.get("content"), str) and delta["content"]:
                yield {"content": delta["content"]}
            if isinstance(delta.get("tool_calls"), list) and delta["tool_calls"]:
                yield {"tool_calls": delta["tool_calls"]}
            reason = choice.get("finish_reason")
            if reason == "error":
                raise ProviderError(502, "provider_stream_error", retryable=True, dispatched=True)
            if isinstance(reason, str) and reason:
                finished = True
                yield {"finish_reason": reason}
        usage = chunk.get("usage")
        if isinstance(usage, dict) and all(
            nonnegative_int(usage.get(k)) for k in ("prompt_tokens", "completion_tokens")
        ):
            # A missing bill is unknown even when the catalog price was zero.
            cost = decimal_price(usage.get("cost"))
            yield {
                "usage": {
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "cost": float(cost) if cost is not None else None,
                }
            }
    raise protocol_error()
