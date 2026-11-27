"""Exercise the billing boundary and both wire protocols without outbound inference."""

import asyncio
import json
from contextlib import aclosing
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest

from inferopt.provider_common import retry_delay
from inferopt.providers import ProviderError, Providers, mock_prompt_tokens

pytestmark = pytest.mark.anyio
FREE = "example/moe-26b-a4b:free"
PAID = "example/dense-70b"
CHAT = {"messages": [{"role": "user", "content": "What is 12 + 30?"}]}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def row(mid=FREE, **changes):
    return dict(
        {
            "id": mid,
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "pricing": {"prompt": "0", "completion": "0"},
            "context_length": 2048,
            "supported_parameters": [
                "max_tokens",
                "reasoning",
                "tools",
                "temperature",
                "response_format",
            ],
        },
        **changes,
    )


def paid_row():
    return row(PAID, pricing={"prompt": "0.000001", "completion": "0.000002"})


def sse(*chunks, done=True):
    parts = [": keepalive\n\n", *["data: " + json.dumps(c) + "\n\n" for c in chunks]]
    if done:
        parts.append("data: [DONE]\n\n")
    return httpx.Response(200, content="".join(parts), headers={"Content-Type": "text/event-stream"})


def finish(reason="stop"):
    return {"choices": [{"delta": {}, "finish_reason": reason}]}


def content(s):
    return {"choices": [{"delta": {"content": s}, "finish_reason": None}]}


class Wire:
    def __init__(self, catalog=None, stream=None, detail=None):
        self.catalog = [row()] if catalog is None else catalog
        self.detail = detail or {m["id"]: m for m in self.catalog}
        self.stream = stream if stream is not None else sse(content("42"), finish())
        self.calls = []
        self.endpoints = []
        self.lookups = []

    def __call__(self, req):
        path = req.url.path
        self.lookups.append(path)
        if path.endswith("/chat/completions"):
            self.calls.append(json.loads(req.content))
            if isinstance(self.stream, Exception):
                raise self.stream
            return self.stream
        if path.endswith("/endpoints"):
            return httpx.Response(200, json={"data": {"id": PAID, "endpoints": self.endpoints}})
        if "/model/" in path:
            item = self.detail.get(path.split("/model/")[1])
            return httpx.Response(200, json={"data": item}) if item else httpx.Response(404)
        assert path.endswith("/models")
        return httpx.Response(200, json={"data": self.catalog})


def hosted(wire, **kwargs):
    return Providers(
        "openrouter",
        api_key="fixture-key",
        transport=httpx.MockTransport(wire),
        **{"allow_paid": False, **kwargs},
    )


async def run(provider, model, request=CHAT, max_tokens=64, reasoning=None, **kwargs):
    async with aclosing(provider.generate(model, request, max_tokens, reasoning, **kwargs)) as events:
        return [event async for event in events]


async def test_discovery_filters_all_tariffs_capabilities_and_clones_cache():
    invalid = [
        row("example/paid:free", pricing={"prompt": "0", "completion": "0", "request": ".01"}),
        row("example/missing:free", pricing={"completion": 0}),
        row("example/nan:free", pricing={"prompt": "NaN", "completion": 0}),
        row("example/neg:free", pricing={"prompt": "0", "completion": -1}),
        row("example/unknown:free", pricing={"prompt": 0, "completion": 0, "new_fee": {}}),
        row(
            "example/embed:free",
            architecture={"input_modalities": ["text"], "output_modalities": ["embeddings"]},
        ),
        row("example/unsafe:free", supported_parameters=["tools"]),
        row("openrouter/auto"),
        paid_row(),
    ]
    wire = Wire([row(), *invalid])
    p = hosted(wire)
    one, two = await asyncio.gather(p.models(), p.models())
    one[0]["supported_parameters"].clear()
    assert len(two) == 1 and two[0]["id"] == FREE and two[0]["tier"] == "small"
    assert "tools" in two[0]["supported_parameters"] and two[0]["input_price"] == 0
    assert len(wire.lookups) == 1
    await p.close()


async def test_sse_receipt_and_field_allowlist():
    tool = {"index": 0, "id": "c1", "function": {"name": "lookup", "arguments": "{}"}}
    wire = Wire(
        stream=sse(
            {"choices": [{"delta": {"reasoning": "private"}, "finish_reason": None}]},
            {"choices": [{"delta": {"tool_calls": [tool]}, "finish_reason": None}]},
            finish("tool_calls"),
            {"choices": [], "usage": {"prompt_tokens": 17, "completion_tokens": 8, "cost": 0}},
        )
    )
    p = hosted(wire)
    request = {
        **CHAT,
        "model": "openrouter/auto",
        "provider": {"max_price": {"request": 200}},
        "models": [PAID],
        "plugins": [{"id": "web"}],
        "paid": True,
        "metadata": {"workflow_id": "private"},
    }
    events = await run(p, (await p.models())[0], request, reasoning={"effort": "low"})
    assert events == [
        {"tool_calls": [tool]},
        {"finish_reason": "tool_calls"},
        {"usage": {"prompt_tokens": 17, "completion_tokens": 8, "cost": 0.0}},
    ]
    body = wire.calls[0]
    assert body["model"] == FREE and body["plugins"] == [] and body["max_tokens"] == 64
    assert all(float(n) == 0 for n in body["provider"]["max_price"].values())
    assert body["provider"]["require_parameters"] and body["reasoning"] == {"effort": "low"}
    assert set(body).isdisjoint({"models", "metadata", "paid"})
    await p.close()


@pytest.mark.parametrize(
    "detail", [row(pricing={"prompt": "0.1", "completion": "0"}), row("example/lookalike:free"), None]
)
async def test_price_change_unavailability_and_alias_refused_before_post(detail):
    wire = Wire(detail={FREE: detail})
    p = hosted(wire)
    with pytest.raises(ProviderError) as caught:
        await run(p, (await p.models())[0])
    assert not caught.value.dispatched and not wire.calls
    await p.close()


@pytest.mark.parametrize(
    "sample_request",
    [
        {**CHAT, "seed": 0},
        {**CHAT, "response_format": {"type": "json_schema"}},
        {**CHAT, "tools": [{"type": "web_search"}]},
    ],
)
async def test_unsupported_features_blocked(sample_request):
    wire = Wire()
    p = hosted(wire)
    with pytest.raises(ProviderError) as caught:
        await run(p, (await p.models())[0], sample_request)
    assert caught.value.status == 400 and not caught.value.dispatched and not wire.calls
    await p.close()


@pytest.mark.parametrize(
    "response,status,dispatched",
    [
        (httpx.Response(429, headers={"Retry-After": "2.5"}), 429, False),
        (httpx.Response(503), 503, True),
        (httpx.ConnectError("failed"), 503, False),
        (httpx.ReadTimeout("failed"), 504, True),
        (sse(content("part"), done=False), 502, True),
        (sse(finish(), done=False), 502, True),
        (sse({"error": {"code": 429, "message": "private account detail"}}), 429, True),
        (httpx.Response(200, content="data: bad\n\n"), 502, True),
    ],
)
async def test_rejections_and_ambiguous_dispatch(response, status, dispatched):
    wire = Wire(stream=response)
    p = hosted(wire)
    with pytest.raises(ProviderError) as caught:
        await run(p, (await p.models())[0])
    assert (caught.value.status, caught.value.dispatched, caught.value.retryable) == (
        status,
        dispatched,
        True,
    )
    assert "private" not in str(caught.value)
    if isinstance(response, httpx.Response) and response.status_code == 429:
        assert caught.value.retry_after == 2.5
    await p.close()


async def test_unknown_usage_and_missing_cost_stay_unknown():
    for raw, expected in (
        (None, None),
        ({"prompt_tokens": 10}, None),
        ({"prompt_tokens": 10, "completion_tokens": 2}, None),
    ):
        wire = Wire(stream=sse(content("42"), finish(), {"choices": [], "usage": raw}))
        p = hosted(wire)
        events = await run(p, (await p.models())[0])
        receipt = next((e["usage"] for e in events if "usage" in e), None)
        if raw and "completion_tokens" in raw:
            assert receipt == {**raw, "cost": None}
        else:
            assert receipt is expected
        await p.close()


async def test_paid_opt_in_ceiling_pinning_and_non_token_tariff():
    item = paid_row()
    wire = Wire([item])
    for options in (
        {"allow_paid": False, "paid_models": [PAID], "paid_max_usd": 1},
        {"allow_paid": True, "paid_models": [], "paid_max_usd": 1},
        {"allow_paid": True, "paid_models": [PAID], "paid_max_usd": 0},
    ):
        p = hosted(wire, **options)
        assert await p.models() == []
        await p.close()
    p = hosted(wire, allow_paid=True, paid_models=[PAID], paid_max_usd=".003")
    model = (await p.models())[0]
    # 2,048 input tokens at $1/M + 64 output tokens at $2/M = $.002176.
    for request, reservation in (
        (CHAT, 1),
        ({**CHAT, "model": PAID, "reserved_usd": 1}, None),
        ({**CHAT, "model": PAID}, 0.0021),
    ):
        with pytest.raises(ProviderError, match="reservation"):
            await run(p, model, request, reserved_usd=reservation)
    endpoint = {
        "model_id": PAID,
        "tag": "sample",
        "status": 0,
        "context_length": 2048,
        "pricing": item["pricing"],
    }
    wire.endpoints = [
        endpoint,
        {**endpoint, "tag": "sample/extra", "pricing": {**item["pricing"], "request": "0.01"}},
    ]
    with pytest.raises(ProviderError, match="pricing"):
        await run(p, model, {**CHAT, "model": PAID}, reserved_usd=0.002176)
    assert not wire.calls
    wire.endpoints = [endpoint]
    await run(p, model, {**CHAT, "model": PAID}, reserved_usd=0.002176)
    prefs = wire.calls[0]["provider"]
    assert prefs["only"] == ["sample"] and prefs["allow_fallbacks"] is False
    assert float(prefs["max_price"]["prompt"]) == 1 and float(prefs["max_price"]["completion"]) == 2
    await p.close()


async def test_mock_meter_faults_limits_tools_and_missing_receipts():
    p = Providers("mock", faults=["rate_limit", "ok", "missing_usage", "partial"])
    m = (await p.models())[0]
    with pytest.raises(ProviderError) as caught:
        await run(p, m)
    assert caught.value.status == 429 and not caught.value.dispatched
    result = await run(p, m)
    assert result == [
        {"content": "42"},
        {"finish_reason": "stop"},
        {"usage": {"prompt_tokens": mock_prompt_tokens(CHAT), "completion_tokens": 1, "cost": 0}},
    ]
    assert await run(p, m) == result[:-1]
    with pytest.raises(ProviderError) as partial:
        await run(p, m)
    assert partial.value.dispatched
    output = await run(p, m, {"messages": [{"role": "user", "content": "Why cache?"}]}, 1)
    assert output[0] == {"content": "A ca"} and output[1] == {"finish_reason": "length"}
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object", "properties": {"id": {"type": "integer"}}},
            },
        }
    ]
    tool_events = await run(p, m, {**CHAT, "tools": tools, "tool_choice": "required"})
    call = tool_events[0]["tool_calls"][0]
    assert call["function"]["name"] == "lookup" and json.loads(call["function"]["arguments"]) == {
        "id": 12
    }
    await p.close()


async def test_stream_consumer_close_releases_http_response():
    class Partial(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            await asyncio.Event().wait()

        async def aclose(self):
            self.closed = True

    stream = Partial()
    wire = Wire(stream=httpx.Response(200, stream=stream))
    p = hosted(wire)
    model = (await p.models())[0]
    async with aclosing(p.generate(model, CHAT, 10)) as events:
        assert await anext(events) == {"content": "hello"}
    assert stream.closed
    await p.close()


def test_retry_after_parsing():
    assert retry_delay("NaN") is None and retry_delay("yesterday") is None and retry_delay("-1") == 0
    when = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    assert 28 <= retry_delay(when) <= 31
