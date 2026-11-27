import asyncio
import json

import pytest
from fastapi.testclient import TestClient as FastAPITestClient

from inferopt.app import create_app
from inferopt.engine import Engine, GatewayError
from inferopt.providers import Providers
from inferopt.workflow import DEFAULT_QUERY


def client_at_loopback(app):
    return FastAPITestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 1234))


def request(text="What is 12 + 8?", **options):
    return {"messages": [{"role": "user", "content": text}], "temperature": 0, **options}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("INFEROPT_API_KEY", raising=False)
    monkeypatch.delenv("INFEROPT_CLIENT_KEYS", raising=False)
    with client_at_loopback(create_app(Engine(db_path=tmp_path / "test.db", redis_url=""))) as c:
        yield c


def test_openai_completion_and_usage_stream(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/ready").status_code == 200
    assert len(client.get("/v1/models").json()["data"]) == 3
    result = client.post("/v1/chat/completions", json=request()).json()
    assert result["choices"][0]["message"]["content"] == "20"
    assert result["usage"]["total_tokens"] == result["x_inferopt"]["tokens"]
    res = client.post(
        "/v1/chat/completions", json=request(stream=True, stream_options={"include_usage": True})
    )
    assert res.headers["content-type"].startswith("text/event-stream")
    chunks = [
        line.removeprefix("data: ") for line in res.text.splitlines() if line.startswith("data: ")
    ]
    assert chunks.pop() == "[DONE]"
    data = [json.loads(s) for s in chunks]
    assert data[-1]["usage"]["completion_tokens"] == 1
    assert (
        "".join(choice["delta"].get("content", "") for chunk in data for choice in chunk["choices"])
        == "20"
    )


def test_single_tool_and_schema_completions(client):
    tool = {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "integer", "const": 42}},
                "required": ["code"],
            },
        },
    }
    res = client.post(
        "/v1/chat/completions", json=request("Look up code 42", tools=[tool], tool_choice="required")
    ).json()
    msg = res["choices"][0]
    assert msg["finish_reason"] == "tool_calls"
    assert json.loads(msg["message"]["tool_calls"][0]["function"]["arguments"]) == {"code": 42}
    fmt = {
        "type": "json_schema",
        "json_schema": {"name": "item", "schema": tool["function"]["parameters"]},
    }
    res = client.post("/v1/chat/completions", json=request("code 42", response_format=fmt)).json()
    assert json.loads(res["choices"][0]["message"]["content"]) == {"code": 42}


def test_validation_errors_redacted(client):
    secret = "PRIVATE_TEST_STRING"
    for data in (
        request(metadata={"tenant": secret}),
        request(
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "outside", "schema": {"$ref": "https://example.com/ref"}},
            }
        ),
    ):
        res = client.post("/v1/chat/completions", json=data)
        assert res.status_code == 422 and secret not in res.text
    assert (
        client.post("/v1/chat/completions", json=request(metadata={"min_quality": 1})).status_code
        == 422
    )
    assert client.post("/v1/chat/completions", content=b"a" * 530000).status_code == 413


def test_auth_cache_scoping_and_version(tmp_path, monkeypatch):
    monkeypatch.setenv("INFEROPT_CLIENT_KEYS", json.dumps({"alpha": "a.read", "beta": "b.read"}))
    with client_at_loopback(create_app(Engine(db_path=tmp_path / "auth.db", redis_url=""))) as c:
        req = request(metadata={"cache_safe": True})
        url = "/v1/chat/completions"
        a, b = ({"Authorization": "Bearer " + k} for k in ("alpha", "beta"))
        assert c.post(url, json=req).status_code == 401
        assert c.post(url, headers=a, json=req).json()["x_inferopt"]["cache"] == "miss"
        assert c.post(url, headers=a, json=req).json()["x_inferopt"]["cache"] == "exact"
        assert c.post(url, headers=b, json=req).json()["x_inferopt"]["cache"] == "miss"
        assert len(c.get("/api/overview", headers=b).json()["traces"]) == 1
        assert c.delete("/api/cache", headers=a).status_code == 200
        assert c.post(url, headers=a, json=req).json()["x_inferopt"]["cache"] == "miss"
        assert c.post(url, headers=b, json=req).json()["x_inferopt"]["cache"] == "exact"
        assert c.get("/metrics", headers=b).status_code == 401
        assert c.get("/api/overview", headers=a).json()["traces"][0]["model"]
        assert req["messages"][0]["content"] not in c.get("/api/overview", headers=a).text


def test_loopback_and_origin(client):
    assert client.get("/api/overview", headers={"host": "remote.test"}).status_code == 401
    assert (
        client.post(
            "/v1/chat/completions", json=request(), headers={"origin": "https://remote.test"}
        ).status_code
        == 401
    )


def test_semantic_proof_and_stampede(tmp_path):
    async def run():
        engine = Engine(db_path=tmp_path / "cache.db", redis_url="")
        try:
            meta = {"cache_safe": True}
            many = await asyncio.gather(
                *(engine.complete(request("Calculate 12 + 8", metadata=meta)) for _ in range(6))
            )
            assert sum(len(r["x_inferopt"]["attempts"]) for r in many) == 1
            res = await engine.complete(request("Please Calculate 12 + 8", metadata=meta))
            assert res["x_inferopt"]["cache"] == "semantic"
            assert res["usage"]["total_tokens"] == 0
            for text in ("Calculate 12 + 9", "Calculate 8 + 12", "Do not Calculate 12 + 8"):
                assert (await engine.complete(request(text, metadata=meta)))["x_inferopt"][
                    "cache"
                ] == "miss"
            for text in ("What is my balance?", "Send the report today"):
                assert (await engine.complete(request(text, metadata=meta)))["x_inferopt"][
                    "cache"
                ] == "bypass"
        finally:
            await engine.close()

    asyncio.run(run())


def test_retry_refund_and_unmetered_charge(tmp_path):
    async def run():
        p = Providers("mock", faults=["rate_limit", "missing_usage"])
        e = Engine(db_path=tmp_path / "ledger.db", providers=p, redis_url="")
        try:
            r = await e.complete(request(metadata={"workflow_id": "w"}))
            trace = r["x_inferopt"]
            a, b = trace["attempts"]
            assert a["charge_basis"] == "undispatched_refund" and not any(a["charged"].values())
            assert not trace["usage_complete"] and b["charge_basis"] == "reserved_unknown"
            assert r["usage"] is None
            assert e.ledger.workflows("local")[0]["used"] == b["reserved"]
        finally:
            await e.close()

    asyncio.run(run())


def test_output_validation_escalation(tmp_path):
    async def run():
        p = Providers("mock", faults=["invalid_output"])
        e = Engine(db_path=tmp_path / "validate.db", providers=p, redis_url="")
        try:
            r = await e.complete(request(response_format={"type": "json_object"}))
            attempts = r["x_inferopt"]["attempts"]
            assert [a["status"] for a in attempts] == ["validation_failed", "ok"]
            assert attempts[0]["charged"]["input_tokens"] > 0
            assert attempts[0]["model"] != attempts[1]["model"]
        finally:
            await e.close()

    asyncio.run(run())


def test_partial_stream_never_replayed(tmp_path):
    async def run():
        e = Engine(
            db_path=tmp_path / "partial.db",
            providers=Providers("mock", faults=["partial"]),
            redis_url="",
        )
        seen = []

        async def delta(data, *_):
            seen.append(data)

        try:
            with pytest.raises(GatewayError):
                await e.complete(request(), on_delta=delta)
            assert seen and len(e.ledger.history("local")[0]["attempts"]) == 1
        finally:
            await e.close()

    asyncio.run(run())


def test_workflow_and_metrics(client):
    result = client.post("/api/workflows/run", json={"query": DEFAULT_QUERY, "policy": "pareto"}).json()
    assert result["success"], result.get("failure")
    assert len(result["stages"]) == 6
    assert client.get("/metrics").text.find("inferopt_request_duration_seconds") != -1


def test_gateway_rate_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("INFEROPT_RPM", "1")
    with client_at_loopback(create_app(Engine(db_path=tmp_path / "rate.db"))) as c:
        assert c.post("/v1/chat/completions", json=request()).status_code == 200
        assert c.post("/v1/chat/completions", json=request()).status_code == 429


def test_automatic_routing_survives_two_rate_limited_models(tmp_path):
    async def run():
        e = Engine(
            db_path=tmp_path / "cooldown.db",
            providers=Providers("mock", faults=["rate_limit", "rate_limit", "ok"]),
            redis_url="",
        )
        try:
            result = await e.complete(request())
            attempts = result["x_inferopt"]["attempts"]
            assert [a["status"] for a in attempts] == ["provider_http_429", "provider_http_429", "ok"]
            assert len({a["model"] for a in attempts}) == 3
            assert all(not any(a["charged"].values()) for a in attempts[:2])
        finally:
            await e.close()

    asyncio.run(run())
