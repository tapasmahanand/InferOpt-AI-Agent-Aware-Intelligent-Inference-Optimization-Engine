"""Single-host, durable reservations shared by agents, workflows and processes."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from threading import RLock
from typing import Any
from collections.abc import Iterator

FIELDS = ("input_tokens", "output_tokens", "usd", "tool_calls")
NANO = Decimal(10**9)
DEFAULT_LIMITS = {"input_tokens": 4000000, "output_tokens": 16384, "usd": 0.0, "tool_calls": 64}


class BudgetError(ValueError):
    pass


def packed(values: dict) -> list[int]:
    amounts = [Decimal(str(values.get(k, 0))) for k in FIELDS]
    if any(not v.is_finite() or v < 0 for v in amounts):
        raise BudgetError("Resource amounts must be finite and nonnegative")
    amounts[2] *= NANO
    return [int(v.to_integral_value(rounding=ROUND_CEILING)) for v in amounts]


def unpacked(values: list[int]) -> dict:
    return dict(
        zip(FIELDS, [values[0], values[1], float(Decimal(values[2]) / NANO), values[3]], strict=True)
    )


class Ledger:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, isolation_level=None, timeout=5, check_same_thread=False)
        self.lock = RLock()
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS accounts(
                tenant TEXT, kind TEXT, name TEXT, limits TEXT NOT NULL, used TEXT NOT NULL,
                expires REAL, PRIMARY KEY(tenant,kind,name)
            );
            CREATE TABLE IF NOT EXISTS reservations(
                id TEXT PRIMARY KEY, tenant TEXT, workflow TEXT, agent TEXT,
                reserved TEXT NOT NULL, charged TEXT, created REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS traces(
                id TEXT PRIMARY KEY, tenant TEXT NOT NULL, stamp REAL NOT NULL, payload TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS trace_history ON traces(tenant,stamp DESC);
            CREATE TABLE IF NOT EXISTS cache_versions(tenant TEXT PRIMARY KEY, epoch INTEGER NOT NULL);
        """)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.lock:
            self.db.execute("BEGIN IMMEDIATE")
            try:
                yield self.db
                self.db.execute("COMMIT")
            except BaseException:
                self.db.execute("ROLLBACK")
                raise

    def accounts(
        self,
        tenant: str,
        workflow: str,
        agent: str,
        budget: dict | None = None,
        agent_budget: dict | None = None,
        lifetime_ms: int | None = None,
    ) -> tuple[dict, float | None]:
        """First stage fixes limits and the workflow clock. Later stages can only spend."""
        with self.transaction() as db:
            remaining = []
            deadline = None
            for kind, name, supplied in (
                ("workflow", workflow, budget),
                ("agent", agent, agent_budget),
            ):
                expiry = (
                    time.time() + lifetime_ms / 1000 if kind == "workflow" and lifetime_ms else None
                )
                limits = packed({**DEFAULT_LIMITS, **(supplied or {})})
                db.execute(
                    "INSERT OR IGNORE INTO accounts VALUES (?,?,?,?,?,?)",
                    (tenant, kind, name, json.dumps(limits), "[0,0,0,0]", expiry),
                )
                cap, used, expires = db.execute(
                    "SELECT limits,used,expires FROM accounts WHERE tenant=? AND kind=? AND name=?",
                    (tenant, kind, name),
                ).fetchone()
                if expires is not None:
                    deadline = expires
                    if expires <= time.time():
                        raise BudgetError("Workflow deadline has elapsed")
                remaining.append(
                    [c - u for c, u in zip(json.loads(cap), json.loads(used), strict=True)]
                )
            return unpacked([max(0, min(pair)) for pair in zip(*remaining, strict=True)]), deadline

    def reserve(self, rid: str, tenant: str, workflow: str, agent: str, resources: dict) -> None:
        vector = packed(resources)
        with self.transaction() as db:
            for kind, name in (("workflow", workflow), ("agent", agent)):
                key = (tenant, kind, name)
                row = db.execute(
                    "SELECT limits,used,expires FROM accounts WHERE tenant=? AND kind=? AND name=?", key
                ).fetchone()
                if row is None:
                    raise BudgetError("Unknown budget account")
                cap, used, expires = row
                if expires is not None and expires <= time.time():
                    raise BudgetError("Workflow deadline has elapsed")
                total = [u + r for u, r in zip(json.loads(used), vector, strict=True)]
                for field, spent, limit in zip(FIELDS, total, json.loads(cap), strict=True):
                    if spent > limit:
                        raise BudgetError(f"Insufficient {kind} {field} budget")
                db.execute(
                    "UPDATE accounts SET used=? WHERE tenant=? AND kind=? AND name=?",
                    (json.dumps(total), *key),
                )
            db.execute(
                "INSERT INTO reservations VALUES (?,?,?,?,?,NULL,?)",
                (rid, tenant, workflow, agent, json.dumps(vector), time.time()),
            )

    def settle(self, rid: str, actual: dict | None) -> dict:
        """None retains the full reservation for ambiguous upstream usage. Duplicates are harmless."""
        with self.transaction() as db:
            row = db.execute(
                "SELECT tenant,workflow,agent,reserved,charged FROM reservations WHERE id=?", (rid,)
            ).fetchone()
            if row is None:
                raise BudgetError("Unknown reservation")
            tenant, workflow, agent, raw, previous = row
            if previous is not None:
                return unpacked(json.loads(previous))
            reserved = json.loads(raw)
            charged = reserved if actual is None else packed(actual)
            for kind, name in (("workflow", workflow), ("agent", agent)):
                key = (tenant, kind, name)
                used_raw = db.execute(
                    "SELECT used FROM accounts WHERE tenant=? AND kind=? AND name=?", key
                ).fetchone()[0]
                updated = [
                    u - r + a for u, r, a in zip(json.loads(used_raw), reserved, charged, strict=True)
                ]
                db.execute(
                    "UPDATE accounts SET used=? WHERE tenant=? AND kind=? AND name=?",
                    (json.dumps(updated), *key),
                )
            db.execute("UPDATE reservations SET charged=? WHERE id=?", (json.dumps(charged), rid))
            return unpacked(charged)

    def accounts_view(self, tenant: str, kind: str, limit: int = 100) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT name,limits,used,expires FROM accounts WHERE tenant=? AND kind=? ORDER BY rowid DESC LIMIT ?",
                (tenant, kind, limit),
            ).fetchall()
        return [
            {
                kind + "_id": n,
                "limits": unpacked(json.loads(cap)),
                "used": unpacked(json.loads(used)),
                "expires_at": expires,
            }
            for n, cap, used, expires in rows
        ]

    def workflows(self, tenant: str, limit: int = 100) -> list[dict]:
        return self.accounts_view(tenant, "workflow", limit)

    def trace(self, tenant: str, event: dict[str, Any]) -> None:
        with self.lock:
            self.db.execute(
                "INSERT INTO traces VALUES(?,?,?,?)",
                (event["id"], tenant, time.time(), json.dumps(event, allow_nan=False)),
            )

    def history(self, tenant: str, limit: int = 100) -> list[dict]:
        with self.lock:
            rows = self.db.execute(
                "SELECT payload FROM traces WHERE tenant=? ORDER BY stamp DESC LIMIT ?", (tenant, limit)
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def epoch(self, tenant: str, bump: bool = False) -> int:
        with self.lock:
            if bump:
                self.db.execute(
                    "INSERT INTO cache_versions VALUES(?,1) ON CONFLICT(tenant) DO UPDATE SET epoch=epoch+1",
                    (tenant,),
                )
            row = self.db.execute(
                "SELECT epoch FROM cache_versions WHERE tenant=?", (tenant,)
            ).fetchone()
            return row[0] if row else 0

    def close(self) -> None:
        self.db.close()
