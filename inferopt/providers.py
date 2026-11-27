"""Provider registry and normalized async chat interface."""

import asyncio
import copy
import json
import os
from collections.abc import AsyncIterator, Iterable
from contextlib import aclosing
from time import monotonic

import httpx

from .provider_common import ProviderError
from .provider_mock import Mock, mock_prompt_tokens
from .provider_ollama import Ollama
from .provider_openrouter import OpenRouter, decimal_price

__all__ = ["ProviderError", "Providers", "mock_prompt_tokens"]


class Providers:
    def __init__(
        self,
        mode: str,
        *,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        allow_paid: bool | None = None,
        paid_models: Iterable[str] | None = None,
        paid_max_usd: float | str | None = None,
        ollama_url: str | None = None,
        memory_bytes: int | None = None,
        faults: Iterable[str] = (),
        catalog_ttl: float = 30,
        tiers: dict[str, str] | None = None,
    ):
        if mode not in {"mock", "openrouter", "ollama"}:
            raise ValueError("INFEROPT_PROVIDER must be mock, openrouter, or ollama")
        self.mode = mode
        self._client = httpx.AsyncClient(
            transport=transport, timeout=httpx.Timeout(65, connect=8), follow_redirects=False
        )
        if tiers is None:
            tiers = json.loads(os.getenv("INFEROPT_MODEL_TIERS", "{}"))
        if not isinstance(tiers, dict) or any(
            v not in ("small", "medium", "large") for v in tiers.values()
        ):
            raise ValueError("INFEROPT_MODEL_TIERS must map exact model IDs to small, medium, or large")
        if mode == "mock":
            self._adapter = Mock(faults)
        elif mode == "openrouter":
            if allow_paid is None:
                allow_paid = os.getenv("INFEROPT_ALLOW_PAID", "").strip().lower() == "true"
            if paid_models is None:
                paid_models = [
                    m.strip() for m in os.getenv("INFEROPT_PAID_MODELS", "").split(",") if m.strip()
                ]
            cap = decimal_price(
                paid_max_usd
                if paid_max_usd is not None
                else os.getenv("INFEROPT_PAID_MAX_USD_PER_CALL", "0")
            )
            if cap is None:
                raise ValueError("Invalid maximum paid cost per call")
            key = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY", "")
            self._adapter = OpenRouter(
                self._client, key, set(paid_models) if allow_paid is True else set(), cap, tiers
            )
        else:
            origin = ollama_url or os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434"
            self._adapter = Ollama(self._client, origin, memory_bytes, tiers)
        self._ttl = max(0, catalog_ttl)
        self._expires = 0.0
        self._catalog = []
        self._lock = asyncio.Lock()

    async def models(self) -> list[dict]:
        async with self._lock:
            if monotonic() >= self._expires:
                self._catalog = await self._adapter.models()
                self._expires = monotonic() + self._ttl
            return copy.deepcopy(self._catalog)

    async def generate(
        self,
        model: dict,
        request: dict,
        max_tokens: int,
        reasoning: dict | None = None,
        *,
        reserved_usd: float | None = None,
    ) -> AsyncIterator[dict]:
        # On early consumer exit, propagate closure all the way to the HTTP response.
        async with aclosing(
            self._adapter.generate(model, request, max_tokens, reasoning, reserved_usd)
        ) as stream:
            async for event in stream:
                yield event

    async def close(self):
        await self._client.aclose()
