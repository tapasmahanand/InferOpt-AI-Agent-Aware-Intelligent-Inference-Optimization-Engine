"""Online request lifecycle. Every dispatched attempt owns one ledger reservation."""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from contextlib import aclosing
from datetime import datetime, UTC
from pathlib import Path
from uuid import uuid4

from . import telemetry
from .cache import Cache
from .ledger import BudgetError, Ledger
from .optimization import choose, estimate_input
from .provider_common import ProviderError
from .providers import Providers
from .scheduler import Busy, Scheduler
from .schema import Completion, InvalidOutput, valid_text, validate_output

TIERS = {"small": 0, "medium": 1, "large": 2}


class GatewayError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code = status, code


def completion(model, text, calls, finish, usage, rid):
    message = {"role": "assistant", "content": text or None}
    if calls:
        message["tool_calls"] = calls
    normal = (
        None
        if usage is None
        else {
            "prompt_tokens": usage["prompt_tokens"],
            "completion_tokens": usage["completion_tokens"],
            "total_tokens": usage["prompt_tokens"] + usage["completion_tokens"],
        }
    )
    return {
        "id": "chatcmpl-" + rid,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": normal,
    }


def merge_tool_deltas(calls, deltas):
    for delta in deltas:
        index = delta.get("index", 0)
        if index != 0:
            raise InvalidOutput("One tool call is supported per inference step")
        current = calls.setdefault(
            index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
        )
        if delta.get("id"):
            current["id"] = delta["id"]
        for field in ("name", "arguments"):
            current["function"][field] += (delta.get("function") or {}).get(field) or ""


class Engine:
    def __init__(
        self,
        mode: str = "mock",
        db_path: str | Path = ".data/inferopt.db",
        providers=None,
        redis_url: str | None = None,
    ):
        self.mode = mode
        self.providers = providers if providers is not None else Providers(mode)
        self.ledger = Ledger(str(db_path))
        self.cache = Cache(
            os.getenv("REDIS_URL", "") if redis_url is None else redis_url,
            os.getenv("INFEROPT_BGE_PATH", ""),
            os.getenv("INFEROPT_CACHE_VERSION", "1"),
        )
        self.scheduler = Scheduler(
            int(os.getenv("INFEROPT_CONCURRENCY", "8")),
            int(os.getenv("INFEROPT_QUEUE", "32")),
            int(os.getenv("INFEROPT_TENANT_CONCURRENCY", "4")),
        )
        self.circuits: dict[str, tuple[int, float]] = {}
        self.catalog: list[dict] = []
        self.health = "unknown"
        self.jobs = set()

    async def models(self):
        try:
            self.catalog = await self.providers.models()
            self.health = "healthy" if self.catalog else "unavailable"
            return self.catalog
        except ProviderError:
            self.health = "unavailable"
            raise

    def _fail(self, model_id, exc):
        count, _ = self.circuits.get(model_id, (0, 0))
        delay = (
            exc.retry_after
            if exc.retry_after is not None
            else (15 if exc.status == 429 or count >= 2 else 0)
        )
        self.circuits[model_id] = count + 1, time.monotonic() + max(0, delay)
        self.health = "degraded"

    async def _attempt(self, req, model, decision, trace, tenant, agent, callback):
        mid = model["id"]
        rid = uuid4().hex
        cap = decision["max_tokens"]
        inputs = (
            req.get("_input_tokens", estimate_input(req))
            if model["provider"] == "mock"
            else model["context_length"]
        )
        reserve = {
            "input_tokens": inputs,
            "output_tokens": cap,
            "usd": inputs * model["input_price"] + cap * model["output_price"],
            "tool_calls": int(bool(req.get("tools"))),
        }
        self.ledger.reserve(rid, tenant, trace["workflow_id"], agent, reserve)
        attempt = {
            "model": mid,
            "status": "started",
            "max_tokens": cap,
            "reasoning": decision["reasoning"],
            "reserved": reserve,
        }
        trace["attempts"].append(attempt)
        usage = None
        actual = None
        started = time.perf_counter()
        first = last = None
        parts, calls = [], {}
        finish = None
        length = 0
        guarded = req.get("tools") or req.get("response_format", {}).get("type", "text") != "text"
        try:
            kwargs = {"reserved_usd": reserve["usd"]} if reserve["usd"] > 0 else {}
            events = self.providers.generate(model, req, cap, decision["reasoning"], **kwargs)
            with telemetry.tracer.start_as_current_span(
                "provider.generate", record_exception=False, set_status_on_exception=False
            ) as span:
                span.set_attribute("gen_ai.request.model", mid)
                async with aclosing(events):
                    async for event in events:
                        if "usage" in event:
                            usage = event["usage"]
                        if "finish_reason" in event:
                            finish = event["finish_reason"]
                        if event.get("content") or event.get("tool_calls"):
                            now = time.perf_counter()
                            if first is None:
                                first = now
                            last = now
                        if event.get("tool_calls"):
                            merge_tool_deltas(calls, event["tool_calls"])
                        piece = event.get("content", "")
                        if not valid_text(piece):
                            raise InvalidOutput("Disallowed control character in output")
                        if piece:
                            parts.append(piece)
                        length += len(piece) + (
                            len(json.dumps(event["tool_calls"])) if event.get("tool_calls") else 0
                        )
                        if length > 2_000_000:
                            raise InvalidOutput("Provider output exceeds gateway limit")
                        if piece and callback and not guarded:
                            trace["_emitted"] = True
                            await callback({"content": piece}, mid, trace["id"])
            text, proposed = "".join(parts), list(calls.values())
            validate_output(req, text, proposed, finish)
            attempt["status"] = "ok"
            self.circuits.pop(mid, None)
            self.health = "healthy"
            return completion(mid, text, proposed, finish, usage, trace["id"])
        except ProviderError as exc:
            attempt["status"] = exc.code
            if not exc.dispatched:
                actual = {}
            if exc.retryable:
                self._fail(mid, exc)
            telemetry.provider_errors.labels(self.mode).inc()
            raise
        except InvalidOutput:
            attempt["status"] = "validation_failed"
            raise
        finally:
            attempt["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
            if first is not None:
                trace["ttft_ms"] = round((first - started) * 1000, 3)
            if usage is not None:
                actual = {
                    "input_tokens": usage["prompt_tokens"],
                    "output_tokens": usage["completion_tokens"],
                    "usd": usage["cost"] if usage.get("cost") is not None else reserve["usd"],
                    "tool_calls": int(bool(calls) and attempt["status"] == "ok"),
                }
                trace["input_tokens"] += actual["input_tokens"]
                trace["output_tokens"] += actual["output_tokens"]
                if usage.get("cost") is None:
                    trace["cost_usd"] = None
                elif trace["cost_usd"] is not None:
                    trace["cost_usd"] += usage.get("cost") or 0
                trace["tpot_ms"] = (
                    round((last - first) * 1000 / (actual["output_tokens"] - 1), 3)
                    if first is not None and last > first and actual["output_tokens"] > 1
                    else None
                )
            elif actual is None:
                trace["usage_complete"] = False
                if self.mode == "openrouter" or reserve["usd"] > 0:
                    trace["cost_usd"] = None
            attempt["charge_basis"] = (
                "receipt"
                if usage is not None
                else "reserved_unknown"
                if actual is None
                else "undispatched_refund"
            )
            attempt["charged"] = self.ledger.settle(rid, actual)
            attempt["budget_overrun"] = any(attempt["charged"][k] > reserve[k] + 1e-9 for k in reserve)
            if attempt["status"] == "started":
                attempt["status"] = "interrupted"

    async def _execute(self, req, trace, tenant, callback, expiry, agent):
        meta = req["metadata"]
        workflow = trace["workflow_id"]
        model_scope = self.mode + "|" + os.getenv("INFEROPT_PREDICTOR_PATH", "")
        key = self.cache.key(tenant, self.ledger.epoch(tenant), model_scope, req)
        async with self.cache.coalesce(key):
            if key:
                trace["cache"], answer = await self.cache.find(key)
                if answer:
                    trace.update(
                        model=answer["model"],
                        cache_hit=True,
                        decision={"reason": f"Validated {trace['cache']} cache hit", "candidates": []},
                    )
                    return {
                        **answer,
                        "id": "chatcmpl-" + trace["id"],
                        "created": int(time.time()),
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    }
            async with self.scheduler.slot(tenant, meta.get("priority", 5)):
                models = await self.models()
                if not models:
                    raise GatewayError(503, "no_models", "No eligible provider models are available")
                if self.mode == "mock":
                    from .providers import mock_prompt_tokens

                    req["_input_tokens"] = mock_prompt_tokens(req)
                text = next(
                    (m.get("content") or "" for m in reversed(req["messages"]) if m["role"] == "user"),
                    "",
                )
                req["_embedding"] = await self.cache.embeddings.get(
                    text, key.partition if key else tenant
                )
                req["_embedding_name"] = self.cache.embeddings.name
                history = [h for h in self.ledger.history(tenant) if h["mode"] == self.mode]
                tried, failed_tier = set(), -1
                for index in range(meta["max_retries"] + 1):
                    remaining, workflow_deadline = self.ledger.accounts(tenant, workflow, agent)
                    now = time.monotonic()
                    healthy = [m for m in models if self.circuits.get(m["id"], (0, 0))[1] <= now]
                    matching = [
                        m
                        for m in healthy
                        if req["model"] in ("auto", "inferopt/auto", "inferopt-auto", m["id"])
                    ]
                    if not matching and len(healthy) < len(models):
                        raise GatewayError(503, "circuit_open", "No eligible healthy model is ready")
                    candidates = [
                        m for m in matching if m["id"] not in tried and TIERS[m["tier"]] >= failed_tier
                    ]
                    if not candidates and failed_tier < 0:
                        candidates = matching
                    if not candidates and index:
                        raise GatewayError(
                            502, "escalation_exhausted", "No eligible fallback after failed validation"
                        )
                    meta["deadline_ms"] = max(
                        0.001, (expiry - asyncio.get_running_loop().time()) * 1000
                    )
                    if workflow_deadline:
                        meta["workflow_remaining_ms"] = max(
                            0.001, (workflow_deadline - time.time()) * 1000
                        )
                    start = time.perf_counter()
                    try:
                        with telemetry.tracer.start_as_current_span(
                            "router.choose", record_exception=False, set_status_on_exception=False
                        ):
                            decision = choose(candidates, req, remaining, history)
                    except ValueError as exc:
                        raise GatewayError(422, "no_feasible_configuration", str(exc)) from exc
                    trace["routing_ms"] += (time.perf_counter() - start) * 1000
                    mid = decision["model"]
                    trace.update(decision=decision, model=mid, predicted_ms=decision["predicted_ms"])
                    model = next(m for m in candidates if m["id"] == mid)
                    try:
                        answer = await self._attempt(
                            req, model, decision, trace, tenant, agent, callback
                        )
                    except ProviderError as exc:
                        if trace["_emitted"] or not exc.retryable or index == meta["max_retries"]:
                            raise
                        delay = (
                            exc.retry_after
                            if exc.retry_after is not None
                            else random.uniform(0.025, 0.075) * 2**index
                        )
                        # A rate limit on one model need not delay a different route.
                        alternate = any(m["id"] not in tried | {mid} for m in matching)
                        if not alternate:
                            if delay >= expiry - asyncio.get_running_loop().time():
                                raise
                            await asyncio.sleep(delay)
                    except InvalidOutput as exc:
                        if trace["_emitted"] or index == meta["max_retries"]:
                            raise GatewayError(502, "validation_failed", str(exc)) from exc
                        failed_tier = TIERS[model["tier"]]
                    else:
                        if key:
                            await self.cache.put(key, answer, trace["attempts"][-1]["latency_ms"])
                        return answer
                    tried.add(mid)
        raise GatewayError(502, "attempts_exhausted", "Inference attempts exhausted")

    async def complete(self, request: dict, tenant: str = "local", on_delta=None):
        req = Completion.model_validate(request).model_dump(exclude_none=True)
        meta = req["metadata"]
        if meta.get("cache_safe") and meta.get("cache"):
            req.setdefault("temperature", 0)
        rid = uuid4().hex
        workflow = meta.get("workflow_id", "req-" + rid)
        agent = meta.get("agent_id", "workflow/" + workflow)
        started = time.perf_counter()
        trace = {
            "id": rid,
            "created_at": datetime.now(UTC).isoformat(),
            "mode": self.mode,
            "status": "error",
            "workflow_id": workflow,
            "stage": meta["stage"],
            "policy": meta["policy"],
            "model": None,
            "cache": "bypass",
            "cache_hit": False,
            "decision": {},
            "attempts": [],
            "deadline_ms": meta["deadline_ms"],
            "latency_ms": 0,
            "routing_ms": 0.0,
            "predicted_ms": None,
            "ttft_ms": None,
            "tpot_ms": None,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "usage_complete": True,
            "_emitted": False,
        }
        task = asyncio.current_task()
        self.jobs.add(task)
        try:
            _, workflow_deadline = self.ledger.accounts(
                tenant,
                workflow,
                agent,
                meta.get("budget"),
                meta.get("agent_budget"),
                meta.get("workflow_deadline_ms"),
            )
            seconds = min(
                meta["deadline_ms"] / 1000,
                workflow_deadline - time.time() if workflow_deadline else float("inf"),
            )
            expiry = asyncio.get_running_loop().time() + seconds
            async with asyncio.timeout_at(expiry):
                answer = await self._execute(req, trace, tenant, on_delta, expiry, agent)
                if on_delta and not trace["_emitted"]:
                    msg = answer["choices"][0]["message"]
                    await on_delta(
                        {k: v for k, v in msg.items() if k != "role" and v is not None},
                        answer["model"],
                        rid,
                    )
            trace["status"] = "ok"
            return {**answer, "x_inferopt": trace}
        except TimeoutError as exc:
            trace["error_code"] = "deadline_exceeded"
            raise GatewayError(504, trace["error_code"], "Request deadline exceeded") from exc
        except (BudgetError, Busy, ProviderError, GatewayError) as exc:
            if isinstance(exc, GatewayError):
                trace["error_code"] = exc.code
                raise
            code, status = (
                ("budget_exhausted", 409)
                if isinstance(exc, BudgetError)
                else ("queue_full", 429)
                if isinstance(exc, Busy)
                else (exc.code, exc.status)
            )
            trace["error_code"] = code
            message = str(exc)
            if isinstance(exc, ProviderError) and status == 429:
                message = "The inference provider is rate-limiting requests. Wait and retry, or select another free model."
            raise GatewayError(status, code, message) from exc
        except asyncio.CancelledError:
            trace["error_code"] = "cancelled"
            raise
        finally:
            self.jobs.discard(task)
            trace.pop("_emitted")
            trace["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
            trace["tokens"] = trace["input_tokens"] + trace["output_tokens"]
            trace["equivalent_usd"] = (
                trace["input_tokens"] * float(os.getenv("INFEROPT_EQ_INPUT_PER_M", "1"))
                + trace["output_tokens"] * float(os.getenv("INFEROPT_EQ_OUTPUT_PER_M", "3"))
            ) / 1e6
            trace["slo_met"] = trace["status"] == "ok" and trace["latency_ms"] <= trace["deadline_ms"]
            self.ledger.trace(tenant, trace)
            telemetry.requests.labels(self.mode, trace["status"], trace["cache"]).inc()
            telemetry.latency.labels(self.mode).observe(trace["latency_ms"] / 1000)
            for direction in ("input", "output"):
                telemetry.tokens.labels(self.mode, direction).inc(trace[direction + "_tokens"])
            telemetry.logger.info(
                json.dumps(
                    {
                        k: trace[k]
                        for k in ("id", "mode", "status", "model", "tokens", "cache", "latency_ms")
                    }
                )
            )

    async def overview(self, tenant):
        try:
            models = await self.models()
        except ProviderError:
            models = []
        traces = self.ledger.history(tenant)
        hits = sum(t["cache_hit"] for t in traces)
        report = Path(os.getenv("INFEROPT_BENCHMARK_REPORT", "benchmarks/results.json"))
        try:
            evaluation = json.loads(report.read_text())
        except (OSError, ValueError):
            evaluation = None
        return {
            "mode": self.mode,
            "models": models,
            "provider_health": {
                self.mode: self.health,
                "circuits_open": sum(d > time.monotonic() for _, d in self.circuits.values()),
                "active": self.scheduler.active,
                "queued": len(self.scheduler.waiters),
            },
            "traces": traces,
            "workflows": self.ledger.workflows(tenant),
            "agents": self.ledger.accounts_view(tenant, "agent"),
            "evaluation": evaluation,
            "cache": {
                "hits": hits,
                "misses": sum(t["cache"] == "miss" for t in traces),
                "bypasses": sum(t["cache"] == "bypass" for t in traces),
                "window": len(traces),
                "embedding": self.cache.embeddings.name,
                "redis": "configured" if self.cache.redis else "in-process",
            },
        }

    async def close(self):
        self.scheduler.close()
        jobs = [j for j in self.jobs if j is not asyncio.current_task()]
        for job in jobs:
            job.cancel()
        if jobs:
            await asyncio.gather(*jobs, return_exceptions=True)
        await self.providers.close()
        await self.cache.close()
        self.ledger.close()
