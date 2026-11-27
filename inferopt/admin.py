"""Local initialization, capability discovery and sample workflow entry points."""

import argparse
import asyncio
import json
import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

from .engine import Engine
from .ledger import Ledger
from .providers import Providers
from .workflow import DEFAULT_QUERY, run_workflow


def init():
    path = Path(os.getenv("INFEROPT_DB", ".data/inferopt.db"))
    Ledger(str(path)).close()
    key = Path(".data/monitor/metrics-key")
    key.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        fd = os.open(key, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return
    with os.fdopen(fd, "w") as output:
        output.write(secrets.token_urlsafe(32) + "\n")
    key.chmod(0o644)  # Bind-mounted into Prometheus; containing host directory is private.


async def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["init", "discover", "demo"])
    parser.add_argument("--mode", choices=["mock", "openrouter", "ollama"])
    parser.add_argument("--query", default=DEFAULT_QUERY)
    args = parser.parse_args()
    if args.action == "init":
        init()
        return
    if args.action == "discover":
        providers = Providers(args.mode or "openrouter")
        try:
            print(json.dumps(await providers.models(), indent=2))
        finally:
            await providers.close()
        return
    e = Engine(args.mode or "mock", os.getenv("INFEROPT_DB", ".data/inferopt.db"))
    try:
        result = await run_workflow(e.complete, args.query)
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in ("workflow_id", "success", "usage", "latency_ms", "report", "failure")
                },
                indent=2,
            )
        )
        if not result["success"]:
            raise SystemExit(1)
    finally:
        await e.close()


if __name__ == "__main__":
    asyncio.run(main())
