"""Compare routing policies on a bounded, paired sample of free hosted requests."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from .engine import Engine, GatewayError
from .evaluation import read_rows, request_for, validate, write_json
from .workflow import DATA

POLICIES = ("strongest", "pareto")
DATASET = DATA / "golden.jsonl"


def select_tasks(rows, count):
    by_category = {}
    for row in rows:
        by_category.setdefault(row["category"], row)
    return list(by_category.values())[:count]


def summarize(runs):
    result = {}
    for policy in POLICIES:
        rows = [row for row in runs if row["policy"] == policy]
        tokens = sum(row["reported_tokens"] for row in rows)
        successes = sum(row["correct"] for row in rows)
        complete = all(row["usage_complete"] for row in rows)
        result[policy] = {
            "offered": len(rows),
            "correct": successes,
            "provider_attempts": sum(len(row["attempts"]) for row in rows),
            "rate_limited_requests": sum(row["error"] == "provider_http_429" for row in rows),
            "reported_tokens": tokens,
            "usage_complete": complete,
            "tokens_per_success": tokens / successes if complete and successes else None,
        }
    return result


async def compare(count, output):
    load_dotenv()
    if not os.getenv("OPENROUTER_API_KEY"):
        raise SystemExit("Set OPENROUTER_API_KEY in .env")
    os.environ["INFEROPT_ALLOW_PAID"] = "false"
    # Use the cold-start policies rather than a locally configured predictor.
    os.environ.pop("INFEROPT_PREDICTOR_PATH", None)
    tasks = select_tasks(read_rows(DATASET), count)
    started = datetime.now(UTC).isoformat()
    runs = []
    # Use independent in-memory ledgers and distinct circuits so one policy's history
    # does not affect the other. Alternating trial order limits timing bias.
    engines = {policy: Engine("openrouter", ":memory:", redis_url="") for policy in POLICIES}
    try:
        for index, task in enumerate(tasks):
            for policy in POLICIES if index % 2 == 0 else reversed(POLICIES):
                engine = engines[policy]
                request = request_for(task)
                request["max_tokens"] = 256
                request["metadata"].update(
                    policy=policy, max_retries=0, deadline_ms=25000, budget={"usd": 0}
                )
                correct = False
                error = None
                try:
                    result = await engine.complete(request)
                    trace = result["x_inferopt"]
                    correct = validate(task, result["choices"][0]["message"]["content"])
                except GatewayError as exc:
                    trace = engine.ledger.history("local", 1)[0]
                    error = exc.code
                runs.append(
                    {
                        "task": task["id"],
                        "category": task["category"],
                        "policy": policy,
                        "error": error,
                        "correct": correct,
                        "model": trace["model"],
                        "reported_tokens": trace["tokens"],
                        "usage_complete": trace["usage_complete"],
                        "actual_usd": trace["cost_usd"],
                        "latency_ms": trace["latency_ms"],
                        "ttft_ms": trace["ttft_ms"],
                        "tpot_ms": trace["tpot_ms"],
                        "attempts": [
                            {"model": a["model"], "status": a["status"]} for a in trace["attempts"]
                        ],
                    }
                )
    finally:
        await asyncio.gather(*(engine.close() for engine in engines.values()))
    write_json(
        output,
        {
            "provenance": "live OpenRouter free-model requests",
            "started_at": started,
            "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
            "protocol": {
                "cache": False,
                "max_retries": 0,
                "max_completion_tokens": 256,
                "deadline_ms": 25000,
                "usd_limit": 0,
            },
            "runs": runs,
            "summary": summarize(runs),
        },
    )
    print(f"Recorded {len(runs)} hosted requests in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, choices=range(1, 8), default=4)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/openrouter-comparison.json"))
    args = parser.parse_args()
    asyncio.run(compare(args.tasks, args.output))
