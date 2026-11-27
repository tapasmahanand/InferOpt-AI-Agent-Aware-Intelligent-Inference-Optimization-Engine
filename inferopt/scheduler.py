"""Bounded queue with priority and FIFO ordering within a priority."""

from __future__ import annotations

import asyncio
import heapq
from collections import Counter
from contextlib import asynccontextmanager
from itertools import count
from collections.abc import AsyncIterator


class Busy(Exception):
    pass


class Scheduler:
    def __init__(self, capacity: int, max_queue: int, tenant_capacity: int):
        self.capacity = capacity
        self.max_queue = max_queue
        self.tenant_capacity = tenant_capacity
        self.active = 0
        self.active_tenants: Counter[str] = Counter()
        self.waiters: list[tuple[int, int, str, asyncio.Future]] = []
        self.sequence = count()
        self.closing = False

    def _release(self, tenant: str) -> None:
        self.active -= 1
        self.active_tenants[tenant] -= 1
        if not self.active_tenants[tenant]:
            del self.active_tenants[tenant]
        self._wake()

    def _wake(self) -> None:
        deferred = []
        while self.active < self.capacity and self.waiters and not self.closing:
            item = heapq.heappop(self.waiters)
            _, _, tenant, ready = item
            if ready.done():
                continue
            if self.active_tenants[tenant] >= self.tenant_capacity:
                deferred.append(item)
                continue
            self.active += 1
            self.active_tenants[tenant] += 1
            ready.set_result(True)
        for item in deferred:
            heapq.heappush(self.waiters, item)

    @asynccontextmanager
    async def slot(self, tenant: str, priority: int) -> AsyncIterator[None]:
        if self.closing or (
            len(self.waiters) >= self.max_queue
            and (self.active >= self.capacity or self.active_tenants[tenant] >= self.tenant_capacity)
        ):
            raise Busy("Inference queue is full")
        ready = asyncio.get_running_loop().create_future()
        item = (priority, next(self.sequence), tenant, ready)
        heapq.heappush(self.waiters, item)
        self._wake()
        try:
            await ready
            yield
        finally:
            if ready.done() and not ready.cancelled() and ready.exception() is None:
                self._release(tenant)
            elif item in self.waiters:
                self.waiters.remove(item)
                heapq.heapify(self.waiters)

    def close(self) -> None:
        self.closing = True
        for _, _, _, ready in self.waiters:
            if not ready.done():
                ready.set_exception(Busy("Gateway is shutting down"))
        self.waiters.clear()
