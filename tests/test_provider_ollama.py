import json

import httpx
import pytest

from inferopt.providers import ProviderError, Providers

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


class Daemon:
    def __init__(self):
        self.chat = []
        self.ps = []
        self.digest = "weights-v1"
        self.items = [
            {"message": {"content": "42"}, "done": False},
            {"done": True, "done_reason": "stop", "prompt_eval_count": 17, "eval_count": 3},
        ]

    def __call__(self, req):
        path = req.url.path
        if path == "/api/ps":
            return httpx.Response(200, json={"models": self.ps})
        if path == "/api/tags":
            basic = {
                "model": "tiny:3b",
                "size": 2 * 2**30,
                "digest": self.digest,
                "details": {"quantization_level": "Q4_K_M"},
            }
            return httpx.Response(
                200,
                json={
                    "models": [
                        basic,
                        {**basic, "model": "huge", "size": 200 * 2**30},
                        {**basic, "model": "remote:cloud"},
                        {**basic, "model": "renamed-remote"},
                        {**basic, "model": "encoder-only"},
                    ]
                },
            )
        data = json.loads(req.content)
        if path == "/api/show":
            name = data["model"]
            assert name in {"tiny:3b", "encoder-only", "renamed-remote"}
            return httpx.Response(
                200,
                json={
                    "capabilities": ["embedding"]
                    if name == "encoder-only"
                    else ["completion", "tools", "thinking"],
                    "remote_model": "hosted" if name == "renamed-remote" else "",
                    "details": {"parameter_size": "3.2B"},
                    "thinking": {"values": ["low", "high"]},
                    "model_info": {"general.architecture": "gguf", "gguf.context_length": 65536},
                },
            )
        assert path == "/api/chat"
        self.chat.append(data)
        return httpx.Response(
            200,
            content="\n".join(json.dumps(x) for x in self.items),
            headers={"Content-Type": "application/x-ndjson"},
        )


async def gather(p, m, request, reasoning=None):
    return [e async for e in p.generate(m, request, 100, reasoning)]


async def test_memory_sizing_streaming_and_installed_weights_only():
    wire = Daemon()
    p = Providers("ollama", transport=httpx.MockTransport(wire), memory_bytes=10 * 2**30)
    models = await p.models()
    assert len(models) == 1
    m = models[0]
    assert (m["id"], m["quantization"], m["context_length"]) == ("ollama/tiny:3b", "Q4_K_M", 4096)
    data = {
        "messages": [{"role": "user", "content": "What is 2 + 40?"}],
        "temperature": 0,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": {"type": "integer"}},
        },
    }
    events = await gather(p, m, data, {"effort": "low"})
    assert events == [
        {"content": "42"},
        {"finish_reason": "stop"},
        {"usage": {"prompt_tokens": 17, "completion_tokens": 3, "cost": 0}},
    ]
    post = wire.chat[0]
    assert post["format"] == {"type": "integer"} and post["options"] == {
        "num_ctx": 4096,
        "num_predict": 100,
        "temperature": 0,
    }
    assert post["think"] == "low"
    with pytest.raises(ProviderError):
        await gather(p, m, data, {"max_tokens": 15})
    wire.digest = "replaced"
    with pytest.raises(ProviderError, match="changed"):
        await gather(p, m, data)
    assert len(wire.chat) == 1
    await p.close()


async def test_resident_model_retains_eligibility_when_available_memory_drops():
    wire = Daemon()
    # Only the intended tag shares the resident digest in real tag metadata.
    wire.ps = [{"digest": "weights-v1", "size": 3 * 2**30, "context_length": 1024}]
    p = Providers("ollama", transport=httpx.MockTransport(wire), memory_bytes=32 * 2**20)
    m = (await p.models())[0]
    assert m["context_length"] == 1024
    await p.close()


async def test_tool_call_conversion_both_directions_and_absent_meter():
    wire = Daemon()
    wire.items = [
        {"message": {"tool_calls": [{"function": {"name": "lookup", "arguments": {"key": 4}}}]}},
        {"done": True, "done_reason": "stop"},
    ]
    p = Providers("ollama", transport=httpx.MockTransport(wire), memory_bytes=10 * 2**30)
    m = (await p.models())[0]
    req = {
        "messages": [
            {"role": "user", "content": "get row"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"key":2}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c", "content": "value"},
        ],
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
    }
    events = await gather(p, m, req)
    assert events[-1] == {"finish_reason": "tool_calls"} and len(events) == 2
    call = events[0]["tool_calls"][0]
    assert call["index"] == 0 and call["id"] and json.loads(call["function"]["arguments"]) == {"key": 4}
    messages = wire.chat[0]["messages"]
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == {"key": 2}
    assert messages[2]["tool_name"] == "lookup"
    await p.close()
