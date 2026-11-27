import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest

from inferopt.ledger import BudgetError, Ledger
from inferopt.scheduler import Busy, Scheduler


def test_cross_connection_atomicity_restart_and_duplicate_receipts(tmp_path):
    path = str(tmp_path / "concurrent.db")
    ledger = Ledger(path)
    ledger.accounts("tenant", "work", "agent", {"output_tokens": 10}, {"output_tokens": 10})

    def reserve(i):
        connection = Ledger(path)
        try:
            connection.reserve(str(i), "tenant", "work", "agent", {"output_tokens": 3})
            return str(i)
        except BudgetError:
            return None
        finally:
            connection.close()

    with ThreadPoolExecutor(8) as pool:
        ids = list(filter(None, pool.map(reserve, range(20))))
    assert len(ids) == 3
    ledger.close()
    restored = Ledger(path)
    assert restored.workflows("tenant")[0]["used"]["output_tokens"] == 9
    first = restored.settle(ids[0], {"output_tokens": 1})
    assert restored.settle(ids[0], {}) == first
    restored.settle(ids[1], None)
    assert restored.workflows("tenant")[0]["used"]["output_tokens"] == 7
    assert restored.accounts("tenant", "work", "agent", {"output_tokens": 999})[0]["output_tokens"] == 3
    restored.close()


def test_atomic_rollback_when_shared_agent_exhausted():
    ledger = Ledger(":memory:")
    for w in ("a", "b"):
        ledger.accounts("t", w, "shared", agent_budget={"usd": 0.000005})
    ledger.reserve("a", "t", "a", "shared", {"output_tokens": 3})
    ledger.settle("a", {})
    for w in ("x", "y"):
        ledger.accounts("t", w, "shared", budget={"usd": 1})
    ledger.reserve("x", "t", "x", "shared", {"usd": 0.000005})
    with pytest.raises(BudgetError):
        ledger.reserve("y", "t", "y", "shared", {"usd": 0.000001})
    assert ledger.workflows("t")[0]["used"]["usd"] == 0
    ledger.close()


def test_queue_priority_cancellation_backpressure():
    async def run():
        sched = Scheduler(1, 2, 1)
        served = []

        async def waiter(label, priority):
            async with sched.slot(label, priority):
                served.append(label)

        async with sched.slot("first", 0):
            low = asyncio.create_task(waiter("low", 8))
            high = asyncio.create_task(waiter("high", 1))
            await asyncio.sleep(0)
            with pytest.raises(Busy):
                await waiter("overflow", 0)
        await asyncio.gather(low, high)
        assert served == ["high", "low"]
        async with sched.slot("first", 0):
            cancelled = asyncio.create_task(waiter("cancelled", 1))
            await asyncio.sleep(0)
            cancelled.cancel()
            await asyncio.gather(cancelled, return_exceptions=True)
        assert not sched.waiters and sched.active == 0

    asyncio.run(run())
