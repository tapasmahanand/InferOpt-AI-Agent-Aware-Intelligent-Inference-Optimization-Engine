"""Run a bounded live check on the preferred free OpenRouter models."""

import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

from .engine import Engine, GatewayError
from .provider_openrouter import PREFERRED


async def main():
    load_dotenv(".env")
    if not os.getenv("OPENROUTER_API_KEY"):
        raise SystemExit("Set OPENROUTER_API_KEY in .env")
    os.environ["INFEROPT_ALLOW_PAID"] = "false"
    engine = Engine("openrouter", ":memory:", redis_url="")
    rows = []
    try:
        catalog = await engine.models()
        free = [m for m in catalog if not m["paid"] and m["input_price"] == m["output_price"] == 0]
        preferred = [m for m in free if m["id"] in PREFERRED]
        for model in (preferred or free)[:2]:
            row = {"model": model["id"]}
            request = {
                "model": model["id"],
                "messages": [
                    {"role": "user", "content": "What is 18 + 24? Reply only with the number."}
                ],
                "max_tokens": 512,
                "metadata": {
                    "reasoning_policy": "adaptive",
                    "max_retries": 0,
                    "deadline_ms": 45000,
                    "budget": {"usd": 0},
                },
            }
            try:
                result = await engine.complete(request)
                trace = result["x_inferopt"]
                body = result["choices"][0]["message"]["content"] or ""
                row.update(
                    status="ok",
                    correct=body.strip() == "42",
                    **{
                        k: trace[k]
                        for k in ("latency_ms", "ttft_ms", "tokens", "usage_complete", "cost_usd")
                    },
                )
            except GatewayError as exc:
                trace = engine.ledger.history("local", 1)[0]
                row.update(
                    status="error",
                    code=exc.code,
                    attempts=len(trace["attempts"]),
                    latency_ms=trace["latency_ms"],
                )
            rows.append(row)
        report = {
            "provenance": "Live OpenRouter free-model smoke test",
            "generated_at": datetime.now(UTC).isoformat(),
            "eligible_models": len(free),
            "runs": rows,
        }
        Path("benchmarks/openrouter-smoke.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        return int(not any(r.get("correct") for r in rows))
    finally:
        await engine.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
