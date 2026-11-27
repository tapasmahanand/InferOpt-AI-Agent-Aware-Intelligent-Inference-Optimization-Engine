"""Run a bounded Ollama experiment on already installed, memory-eligible weights."""

import argparse
import asyncio
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import httpx

from .provider_ollama import available_memory_bytes
from .providers import Providers


def workloads():
    system = "Answer with the requested value only."
    short = "Reference record: sample B has code ORANGE-314. What is the code for sample B?"
    prefix = "\n".join(f"Sample X{i} has code BLUE-{740 + i}." for i in range(26))
    return {
        "arithmetic": (system, "What is 18 + 24? Answer with a single integer.", "42"),
        "short_extraction": (system, short, "ORANGE-314"),
        "long_extraction": (system, prefix + "\n" + short, "ORANGE-314"),
    }


async def measure(client, origin, model, name, task, condition):
    sysmsg, prompt, answer = task
    payload = {
        "model": model["id"].removeprefix("ollama/"),
        "messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": prompt}],
        "stream": True,
        "keep_alive": "2m",
        "options": {
            "num_ctx": model["context_length"],
            "num_predict": 16,
            "temperature": 0.0,
            "seed": 42,
        },
    }
    started = perf_counter()
    first = last = None
    content_chunks = 0
    text = ""
    async with client.stream("POST", origin + "/api/chat", json=payload) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line:
                continue
            item = json.loads(line)
            if item.get("error"):
                raise RuntimeError("Local daemon rejected generation")
            chunk = item.get("message", {}).get("content") or ""
            if chunk:
                content_chunks += 1
                last = perf_counter()
                if first is None:
                    first = last
                text += chunk
            if item.get("done"):
                duration = perf_counter() - started
                prompt_tokens, output = item.get("prompt_eval_count"), item.get("eval_count")
                eval_ns = item.get("eval_duration")
                return {
                    "model": model["id"],
                    "digest": model["version"],
                    "task": name,
                    "condition": condition,
                    "context_limit": model["context_length"],
                    "response": text,
                    "valid_exact": text.strip() == answer,
                    "expected": answer,
                    "input_tokens": prompt_tokens,
                    "output_tokens": output,
                    "latency_ms": round(1000 * duration, 3),
                    "ttft_ms": round(1000 * (first - started), 3) if first is not None else None,
                    "tpot_ms": round(1000 * (last - first) / (output - 1), 3)
                    if content_chunks > 1 and output and output > 1
                    else None,
                    "content_chunks": content_chunks,
                    "daemon_decode_tokens_per_second": round(output / (eval_ns * 1e-9), 3)
                    if output and eval_ns
                    else None,
                    "daemon_load_ms": round(item["load_duration"] / 1e6, 3)
                    if "load_duration" in item
                    else None,
                    "daemon_cached_prompt_tokens": item.get("prompt_eval_cached_count"),
                    "billed_usd": 0.0,
                }
    raise RuntimeError("Local stream ended before the daemon reported completion")


async def residents(client, origin):
    r = await client.get(origin + "/api/ps")
    r.raise_for_status()
    return r.json()["models"]


async def unload(client, origin, name):
    r = await client.post(
        origin + "/api/generate", json={"model": name, "keep_alive": 0, "stream": False}
    )
    r.raise_for_status()


def physical_memory():
    try:
        if platform.system() == "Darwin":
            return int(
                subprocess.check_output(
                    ["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True, timeout=2
                ).strip()
            )
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


async def benchmark(origin, max_models, timeout):
    registry = Providers("ollama", ollama_url=origin, catalog_ttl=0)
    tasks = workloads()
    report = {
        "provenance": "measured_local_ollama",
        "started_at": datetime.now(UTC).isoformat(),
        "os": platform.platform(),
        "architecture": platform.machine(),
        "physical_memory_bytes": physical_memory(),
        "initial_available_bytes_estimate": available_memory_bytes(),
        "workloads": list(tasks),
        "observations": [],
        "models": [],
        "pair_wall_ms": [],
        "errors": [],
    }
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=5)) as client:
            before = await residents(client, origin)
            before_ids = {m["digest"] for m in before}
            report["initial_resident_models"] = [m["name"] for m in before]
            tags = (await client.get(origin + "/api/tags")).raise_for_status().json()["models"]
            report["installed"] = [
                {
                    "name": t.get("name"),
                    "bytes": t.get("size"),
                    "quantization": (t.get("details") or {}).get("quantization_level"),
                }
                for t in tags
            ]
            catalog = sorted(await registry.models(), key=lambda m: m["size_bytes"])
            seen = set()
            for m in catalog:
                if not m.get("version") or m["version"] in seen or len(seen) >= max_models:
                    continue
                if before_ids and m["version"] not in before_ids:
                    continue  # Preserve other resident workloads.
                seen.add(m["version"])
                name = m["id"].removeprefix("ollama/")
                report["models"].append(
                    {k: m[k] for k in ("id", "size_bytes", "version", "quantization", "context_length")}
                )
                try:
                    for task, condition in (
                        (
                            "arithmetic",
                            "initially_warm" if m["version"] in before_ids else "cold_runner",
                        ),
                        ("arithmetic", "warm_repeated_prompt"),
                        ("short_extraction", "warm_short"),
                        ("long_extraction", "warm_long"),
                    ):
                        report["observations"].append(
                            await measure(client, origin, m, task, tasks[task], condition)
                        )
                    loaded = await residents(client, origin)
                    resident = next((r for r in loaded if r["digest"] == m["version"]), {})
                    report["models"][-1]["daemon_resident_bytes"] = resident.get("size")
                    report["models"][-1]["daemon_vram_bytes"] = resident.get("size_vram")
                    for condition in ("sequential_pair", "concurrent_pair"):
                        started = perf_counter()
                        if condition == "sequential_pair":
                            pair = [
                                await measure(client, origin, m, t, tasks[t], condition)
                                for t in ("arithmetic", "short_extraction")
                            ]
                        else:
                            # TaskGroup cancels the other stream if either request fails.
                            async with asyncio.TaskGroup() as group:
                                jobs = [
                                    group.create_task(
                                        measure(client, origin, m, t, tasks[t], condition)
                                    )
                                    for t in ("arithmetic", "short_extraction")
                                ]
                            pair = [j.result() for j in jobs]
                        report["observations"].extend(pair)
                        report["pair_wall_ms"].append(
                            {
                                "model": m["id"],
                                "condition": condition,
                                "wall_ms": round(1000 * (perf_counter() - started), 3),
                            }
                        )
                except (httpx.HTTPError, RuntimeError, ExceptionGroup) as exc:
                    report["errors"].append({"model": m["id"], "kind": type(exc).__name__})
                finally:
                    if m["version"] not in before_ids:
                        loaded = await residents(client, origin)
                        if any(r.get("digest") == m["version"] for r in loaded):
                            await unload(client, origin, name)
            report["final_resident_models"] = [m["name"] for m in await residents(client, origin)]
            report["completed_at"] = datetime.now(UTC).isoformat()
    finally:
        await registry.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-limit", type=int, choices=(1, 2), default=2)
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.timeout <= 180:
        parser.error("--timeout must be positive and at most 180 seconds")
    origin = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    report = asyncio.run(benchmark(origin, args.model_limit, args.timeout))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{len(report['observations'])} local observations from {len(report['models'])} models")


if __name__ == "__main__":
    main()
