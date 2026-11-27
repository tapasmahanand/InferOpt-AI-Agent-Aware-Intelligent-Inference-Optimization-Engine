"""Shared transport boundary for the hosted and local chat adapters."""

import json
import math
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx


class ProviderError(Exception):
    """A safe public failure. Dispatched means inference may have consumed budget."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str | None = None,
        *,
        retryable: bool = False,
        dispatched: bool = False,
        retry_after: float | None = None,
    ):
        super().__init__(message or code.replace("_", " "))
        self.status = status
        self.code = code
        self.retryable = retryable
        self.dispatched = dispatched
        self.retry_after = retry_after


def retry_delay(value: str | None) -> float | None:
    if not value:
        return None
    try:
        delay = float(value)
    except ValueError:
        try:
            delay = (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0.0, delay) if math.isfinite(delay) else None


def check_status(response: httpx.Response, inference: bool = False) -> None:
    status = response.status_code
    if 200 <= status < 300:
        return
    retryable = status in {408, 425, 429} or status >= 500
    # A timeout or upstream 5xx might follow a partially executed generation.
    ambiguous = status == 408 or status >= 500
    raise ProviderError(
        status if 400 <= status <= 599 else 502,
        f"provider_http_{status}",
        retryable=retryable,
        dispatched=inference and ambiguous,
        retry_after=retry_delay(response.headers.get("Retry-After")),
    )


def transport_error(exc: httpx.RequestError, inference: bool = False) -> ProviderError:
    no_connection = isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))
    timeout = isinstance(exc, httpx.TimeoutException)
    return ProviderError(
        504 if timeout else 503,
        "provider_timeout" if timeout else "provider_unreachable",
        retryable=True,
        dispatched=inference and not no_connection,
    )


def protocol_error(dispatched: bool = True) -> ProviderError:
    return ProviderError(502, "invalid_provider_response", retryable=True, dispatched=dispatched)


async def discovery(client: httpx.AsyncClient, method: str, url: str, **kwargs) -> dict:
    try:
        response = await client.request(method, url, **kwargs)
    except httpx.RequestError as exc:
        raise transport_error(exc) from exc
    check_status(response)
    try:
        data = response.json()
    except ValueError as exc:
        raise protocol_error(False) from exc
    if not isinstance(data, dict):
        raise protocol_error(False)
    return data


def object_from_line(data: str) -> dict:
    try:
        obj = json.loads(data)
    except ValueError as exc:
        raise protocol_error() from exc
    if not isinstance(obj, dict):
        raise protocol_error()
    return obj


def nonnegative_int(value) -> bool:
    return type(value) is int and value >= 0


def model_tier(name: str) -> str:
    # Initial routing prior from published model names; MoE active size is preferred.
    active = re.search(r"(?:^|[-_ ])a(\d+(?:\.\d+)?)b\b", name, re.IGNORECASE)
    total = re.search(r"(?:^|[-_ :])(\d+(?:\.\d+)?)b\b", name, re.IGNORECASE)
    size = active or total
    if not size:
        return "medium"
    billions = float(size.group(1))
    return "small" if billions <= 9 else "medium" if billions <= 35 else "large"


def check_parameters(model: dict, request: dict, max_tokens: int, reasoning: dict | None) -> None:
    if type(max_tokens) is not int or max_tokens < 1 or max_tokens > model["context_length"]:
        raise ProviderError(400, "invalid_generation_limit")
    if max_tokens > (model.get("max_completion_tokens") or max_tokens):
        raise ProviderError(400, "model_output_limit")
    supported = model["supported_parameters"]
    required = [
        k
        for k in (
            "tools",
            "tool_choice",
            "temperature",
            "top_p",
            "seed",
            "stop",
            "frequency_penalty",
            "presence_penalty",
            "parallel_tool_calls",
        )
        if request.get(k) is not None
    ]
    response_format = request.get("response_format")
    if response_format and response_format.get("type") != "text":
        required.append(
            "structured_outputs" if response_format.get("type") == "json_schema" else "response_format"
        )
    if reasoning:
        required.append("reasoning")
        efforts = model.get("reasoning_efforts")
        if reasoning.get("effort") and efforts and reasoning["effort"] not in efforts:
            raise ProviderError(400, "unsupported_reasoning_effort")
        if "max_tokens" in reasoning and reasoning["max_tokens"] > max_tokens:
            raise ProviderError(400, "reasoning_exceeds_generation_limit")
    if any(param not in supported for param in required):
        raise ProviderError(400, "unsupported_model_parameter")
