"""OpenAI-compatible HTTP surface and same-origin observability console."""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import os
import time
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from opentelemetry import propagate
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import Field

from . import telemetry
from .engine import Engine, GatewayError
from .provider_common import ProviderError
from .schema import Completion, Metadata, Strict
from .workflow import DEFAULT_QUERY, run_workflow


def error(status, code, message, headers=None):
    return JSONResponse(
        {"error": {"message": message, "type": "inferopt_error", "param": None, "code": code}},
        status_code=status,
        headers=headers,
    )


def local_host(name):
    if name in {"localhost"}:
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


class BodyLimit:
    def __init__(self, app, max_bytes=512 * 1024):
        self.app = app
        self.limit = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        parts = bytearray()
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return
            parts.extend(msg.get("body", b""))
            if len(parts) > self.limit:
                return await error(413, "body_too_large", "Request exceeds 512 KiB")(
                    scope, receive, send
                )
            if not msg.get("more_body"):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(parts), "more_body": False}

        return await self.app(scope, replay, send)


@dataclass
class Credentials:
    keys: dict[str, str]
    operator: str
    metrics_key: str


def credentials():
    values = json.loads(os.getenv("INFEROPT_CLIENT_KEYS", "{}"))
    if not isinstance(values, dict) or any(
        not k or not isinstance(v, str) or not v for k, v in values.items()
    ):
        raise ValueError("INFEROPT_CLIENT_KEYS must map nonempty keys to permission namespaces")
    operator = os.getenv("INFEROPT_API_KEY", "")
    if operator:
        values[operator] = "local"
    key_path = Path(os.getenv("INFEROPT_METRICS_KEY_FILE", ".data/monitor/metrics-key"))
    try:
        metrics_key = key_path.read_text().strip()
    except FileNotFoundError:
        metrics_key = ""
    return Credentials(values, operator, metrics_key)


def principal(request: Request):
    cfg = request.app.state.auth
    header = request.headers.get("authorization", "")
    provided = header[7:] if header.startswith("Bearer ") else ""
    if provided:
        for key, namespace in cfg.keys.items():
            if hmac.compare_digest(provided.encode(), key.encode()):
                return namespace
    local = request.client and local_host(request.client.host) and local_host(request.url.hostname)
    origin = request.headers.get("origin")
    same_origin = not origin or urlsplit(origin).netloc == request.headers.get("host")
    if not cfg.keys and local and same_origin:
        return "local"
    raise GatewayError(401, "invalid_api_key", "A valid gateway bearer key is required")


class WorkflowInput(Strict):
    query: str = Field(default=DEFAULT_QUERY, min_length=1, max_length=12000)
    policy: str = "pareto"
    metadata: Metadata | None = None


def create_app(engine: Engine | None = None):
    @asynccontextmanager
    async def lifespan(app):
        load_dotenv(override=False)
        mode = os.getenv("INFEROPT_PROVIDER") or (
            "openrouter" if os.getenv("OPENROUTER_API_KEY") else "mock"
        )
        app.state.engine = engine or Engine(mode, os.getenv("INFEROPT_DB", ".data/inferopt.db"))
        app.state.auth = credentials()
        app.state.buckets = {}
        app.state.rpm = max(1, int(os.getenv("INFEROPT_RPM", "120")))
        tracing = telemetry.setup_tracing()
        try:
            yield
        finally:
            await app.state.engine.close()
            if tracing:
                tracing.shutdown()

    app = FastAPI(
        title="InferOpt AI",
        version="0.1.0",
        lifespan=lifespan,
        description="Workflow-aware model selection, budget enforcement, and observable inference.",
    )
    app.add_middleware(BodyLimit)

    @app.exception_handler(GatewayError)
    async def gateway_error(_, exc):
        return error(exc.status, exc.code, str(exc))

    @app.exception_handler(ProviderError)
    async def provider_error(_, exc):
        return error(exc.status, exc.code, str(exc))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_, exc):
        # Do not echo the input, which may include credentials or private prompts.
        paths = [".".join(str(k) for k in e["loc"][:6]) for e in exc.errors()[:3]]
        return error(422, "invalid_request", "Invalid request field " + ", ".join(paths))

    async def admitted(request: Request, tenant=Depends(principal)):
        now = time.monotonic()
        rpm = request.app.state.rpm
        bucket = request.app.state.buckets
        count, last = bucket.get(tenant, (rpm, now))
        available = min(rpm, count + (now - last) * rpm / 60)
        if available < 1:
            raise GatewayError(429, "rate_limit_exceeded", "Gateway request rate exceeded")
        bucket[tenant] = (available - 1, now)
        return tenant

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(request: Request):
        service = request.app.state.engine
        try:
            ok = bool(await service.models()) and not service.scheduler.closing
            if service.mode == "openrouter" and not os.getenv("OPENROUTER_API_KEY"):
                ok = False
        except ProviderError:
            ok = False
        return JSONResponse(
            {"status": "ready" if ok else "unavailable", "mode": service.mode},
            status_code=200 if ok else 503,
        )

    @app.get("/metrics", include_in_schema=False)
    async def metrics(request: Request):
        cfg = request.app.state.auth
        metrics_header = request.headers.get("authorization", "")
        if cfg.metrics_key and hmac.compare_digest(
            metrics_header.encode(), f"Bearer {cfg.metrics_key}".encode()
        ):
            return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})
        if cfg.keys:
            supplied = request.headers.get("authorization", "")
            if not cfg.operator or not hmac.compare_digest(
                supplied.encode(), f"Bearer {cfg.operator}".encode()
            ):
                raise GatewayError(401, "invalid_api_key", "Operator authentication required")
        else:
            principal(request)
        return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.get("/v1/models")
    async def models(request: Request, tenant=Depends(principal)):
        found = await request.app.state.engine.models()
        return {
            "object": "list",
            "data": [
                {"id": m["id"], "object": "model", "created": 0, "owned_by": m["provider"], **m}
                for m in found
            ],
        }

    @app.get("/api/overview")
    async def overview(request: Request, tenant=Depends(principal)):
        return await request.app.state.engine.overview(tenant)

    @app.delete("/api/cache")
    async def clear_cache(request: Request, tenant=Depends(admitted)):
        return {"epoch": request.app.state.engine.ledger.epoch(tenant, True)}

    @app.post("/api/workflows/run")
    async def workflow(body: WorkflowInput, request: Request, tenant=Depends(admitted)):
        engine = request.app.state.engine
        if body.policy not in {"pareto", "weighted", "strongest", "cheapest", "static"}:
            raise GatewayError(422, "invalid_policy", "Unknown routing policy")
        opts = body.metadata.model_dump(exclude_none=True) if body.metadata else {}
        opts.pop("policy", None)
        return await run_workflow(
            lambda req: engine.complete(req, tenant), body.query, body.policy, **opts
        )

    @app.post("/v1/chat/completions")
    async def chat(body: Completion, request: Request, tenant=Depends(admitted)):
        engine = request.app.state.engine
        req = body.model_dump(exclude_none=True)
        parent = propagate.extract(dict(request.headers))
        if not body.stream:
            with telemetry.tracer.start_as_current_span(
                "gateway.chat", context=parent, record_exception=False, set_status_on_exception=False
            ):
                task = asyncio.create_task(engine.complete(req, tenant))
                try:
                    while not task.done():
                        await asyncio.wait({task}, timeout=0.2)
                        if not task.done() and await request.is_disconnected():
                            raise GatewayError(499, "cancelled", "Client disconnected")
                    return await task
                finally:
                    if not task.done():
                        task.cancel()
                        with suppress(asyncio.CancelledError):
                            await task
        queue = asyncio.Queue(8)

        async def delta(data, model, rid):
            await queue.put(("delta", (data, model, rid)))

        async def produce():
            try:
                with telemetry.tracer.start_as_current_span(
                    "gateway.stream",
                    context=parent,
                    record_exception=False,
                    set_status_on_exception=False,
                ):
                    result = await engine.complete(req, tenant, delta)
                await queue.put(("done", result))
            except Exception as exc:  # noqa: BLE001 - wake the stream consumer on every producer failure
                await queue.put(("error", exc))

        producer = asyncio.create_task(produce())
        try:
            while queue.empty():
                await asyncio.wait({producer}, timeout=0.1)
                if queue.empty() and await request.is_disconnected():
                    raise GatewayError(499, "cancelled", "Client disconnected")
            first = await queue.get()
            if first[0] == "error":
                raise first[1]
        except BaseException:
            producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)
            raise

        async def stream():
            def encode(value):
                return "data: " + json.dumps(value, separators=(",", ":")) + "\n\n"

            event = first
            sent = False
            try:
                while True:
                    kind, payload = event
                    if kind == "error":
                        yield encode(
                            {
                                "error": {
                                    "code": getattr(payload, "code", "stream_error"),
                                    "message": "Generation interrupted",
                                }
                            }
                        )
                        break
                    if kind == "done":
                        base = {k: payload[k] for k in ("id", "model", "created")}
                        base["object"] = "chat.completion.chunk"
                        yield encode(
                            {
                                **base,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {},
                                        "finish_reason": payload["choices"][0]["finish_reason"],
                                    }
                                ],
                            }
                        )
                        if (body.stream_options or {}).get("include_usage"):
                            yield encode({**base, "choices": [], "usage": payload["usage"]})
                        break
                    data, model, rid = payload
                    base = {
                        "id": "chatcmpl-" + rid,
                        "model": model,
                        "created": int(time.time()),
                        "object": "chat.completion.chunk",
                    }
                    if not sent:
                        data = {"role": "assistant", **data}
                        sent = True
                    if "tool_calls" in data:
                        data = {
                            **data,
                            "tool_calls": [
                                {**call, "index": i} for i, call in enumerate(data["tool_calls"])
                            ],
                        }
                    yield encode(
                        {**base, "choices": [{"index": 0, "delta": data, "finish_reason": None}]}
                    )
                    event = await queue.get()
                yield "data: [DONE]\n\n"
            finally:
                producer.cancel()
                await asyncio.gather(producer, return_exceptions=True)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    dist = Path(__file__).resolve().parent.parent / "dashboard/dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="dashboard")
    else:

        @app.get("/", include_in_schema=False)
        async def home():
            return PlainTextResponse(
                "InferOpt gateway is running. Open /docs for the API or run make dashboard-build."
            )

    return app


app = create_app()
