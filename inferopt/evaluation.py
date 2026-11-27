"""Collect labeled model responses, fit numeric predictors, and replay held-out workloads."""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from . import learning
from .optimization import choose
from .provider_common import ProviderError
from .workflow import DATA, DEFAULT_QUERY, run_workflow

DEFAULT_ROWS = Path("var/observations.jsonl")
DEFAULT_MODEL = Path("var/predictor.json")
DEFAULT_REPORT = Path("benchmarks/results.json")
CAP = 96
SLO = 60000
BUDGET = {"input_tokens": 4_000_000, "output_tokens": 16384, "tool_calls": 64, "usd": 0.0}


def read_rows(path):
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Readers see either the complete prior artifact or the complete new artifact.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(text)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, data):
    write_text(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def fingerprint(task):
    return hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()


def validate(task, answer):
    if not isinstance(answer, str):
        return False
    truth = task["gold"]
    answer = answer.strip()
    if task["validator"] == "exact":
        return answer.casefold() == truth.casefold()
    if task["validator"] == "json":
        try:
            return json.loads(answer) == truth
        except ValueError:
            return False
    if task["validator"] == "facts":
        return len(answer.split()) <= 35 and all(fact.casefold() in answer.casefold() for fact in truth)
    raise ValueError(f"Unknown validator {task['validator']}")


def request_for(task):
    return {
        "model": "inferopt/auto",
        "max_tokens": CAP,
        "messages": [
            {"role": "system", "content": task["system"]},
            {"role": "user", "content": task["prompt"]},
        ],
        "metadata": {"task_category": task["category"], "deadline_ms": SLO, "cache": False},
    }


async def _observe(providers, task, model, effort, embeddings):
    request = request_for(task)
    if model["provider"] == "mock":
        from .provider_mock import mock_prompt_tokens

        request["_input_tokens"] = mock_prompt_tokens(request)
    request["_embedding"] = await embeddings.get(task["prompt"], "evaluation")
    request["_embedding_name"] = embeddings.name
    info = learning.profile(request)
    x = learning.features(info, model, CAP, effort, SLO, BUDGET["output_tokens"])
    started = time.perf_counter()
    content, receipt, first, last = [], None, None, None
    reasoning = {"effort": effort} if effort else None
    error = None
    try:
        async with asyncio.timeout(SLO / 1000):
            async for event in providers.generate(model, request, CAP, reasoning):
                if event.get("content"):
                    last = time.perf_counter()
                    if first is None:
                        first = last
                    content.append(event["content"])
                if event.get("usage"):
                    receipt = event["usage"]
    except (TimeoutError, ProviderError) as exc:
        error = getattr(exc, "code", type(exc).__name__)
    ended = time.perf_counter()
    count = (receipt or {}).get("completion_tokens")
    input_count = (receipt or {}).get("prompt_tokens")
    cost = (receipt or {}).get("cost")
    return {
        "task_id": task["id"],
        "task_hash": fingerprint(task),
        "family": task["family"],
        "category": task["category"],
        "source": model["provider"],
        "model": model["id"],
        "config": model,
        "max_tokens": CAP,
        "effort": effort,
        "features": x,
        "encoder": info["encoder"],
        "success": int(error is None and validate(task, "".join(content))),
        "error": error,
        "latency_ms": (ended - started) * 1000,
        "ttft_ms": None if first is None else (first - started) * 1000,
        "tpot_ms": (last - first) * 1000 / (count - 1)
        if first is not None and last > first and count and count > 1
        else None,
        "input_tokens": input_count,
        "output_tokens": count,
        "actual_usd": cost,
    }


async def collect(source, tasks, requested=None, seed=17):
    from .cache import Embeddings
    from .providers import Providers

    providers = Providers(mode=source)
    embeddings = Embeddings(os.getenv("INFEROPT_BGE_PATH", ""))
    try:
        models = [
            m
            for m in await providers.models()
            if m["input_price"] == m["output_price"] == 0 and not m.get("paid")
        ]
        if requested:
            missing = set(requested) - {m["id"] for m in models}
            if missing:
                raise ValueError(f"Unavailable free models: {sorted(missing)}")
            models = [m for m in models if m["id"] in requested]
        else:
            # One model per tier bounds public provider usage.
            models = list({m["tier"]: m for m in reversed(models)}.values())
        if not models:
            raise ValueError("No eligible free models discovered")
        jobs = [
            (task, m, e)
            for task in tasks
            for m in models
            for e in (
                (m.get("reasoning_efforts") or ["low", "medium", "high"])
                if "reasoning" in m["supported_parameters"]
                else [None]
            )
        ]
        random.Random(seed).shuffle(jobs)
        rows = []
        for task, model, effort in jobs:
            rows.append(await _observe(providers, task, model, effort, embeddings))
        return rows
    finally:
        await providers.close()


def calibration_error(probabilities, labels):
    if not probabilities:
        return None
    total = 0.0
    for lo in range(5):
        bucket = [i for i, p in enumerate(probabilities) if min(4, int(p * 5)) == lo]
        if bucket:
            total += abs(sum(probabilities[i] - labels[i] for i in bucket))
    return total / len(labels)


def mean(values):
    good = [x for x in values if x is not None]
    return statistics.mean(good) if good else None


def score_predictor(artifact, splits):
    measurements = []
    for row in splits["test"]:
        p = learning.predict(artifact, row["config"], row["features"], SLO, row["encoder"])
        if p is None:
            continue
        train_times = [
            r["latency_ms"] for r in splits["train"] if r["model"] == row["model"] and not r["error"]
        ]
        hist = mean(train_times)
        ewma = train_times[0]
        for t in train_times[1:]:
            ewma = 0.35 * t + 0.65 * ewma
        measurements.append((row, p, hist, ewma, learning.quantile(train_times, 0.90)))
    probabilities = [p["quality"] for _, p, *_ in measurements]
    ys = [r["success"] for r, *_ in measurements]
    timed = [(r, p, h, e, tail) for r, p, h, e, tail in measurements if not r["error"]]
    return {
        "held_out_rows": len(measurements),
        "quality_brier": mean([(p - y) ** 2 for p, y in zip(probabilities, ys, strict=True)]),
        "raw_quality_brier": mean(
            [(p["quality_raw"] - r["success"]) ** 2 for r, p, *_ in measurements]
        ),
        "calibration_ece_5bin": calibration_error(probabilities, ys),
        "latency_mae_ms": mean([abs(p["latency_ms"] - r["latency_ms"]) for r, p, *_ in timed]),
        "historical_mean_mae_ms": mean([abs(h - r["latency_ms"]) for r, _, h, *_ in timed]),
        "historical_p90_mae_ms": mean([abs(tail - r["latency_ms"]) for r, _, _, _, tail in timed]),
        "ewma_mae_ms": mean([abs(e - r["latency_ms"]) for r, _, _, e, _ in timed]),
        "p90_coverage": mean([int(r["latency_ms"] <= p["latency_p90_ms"]) for r, p, *_ in timed]),
        "output_length_mae_tokens": mean(
            [
                abs(p["tokens"] - r["output_tokens"])
                for r, p, *_ in timed
                if r["output_tokens"] is not None
            ]
        ),
        "ttft_mae_ms": mean(
            [
                abs(p["ttft_ms"] - r["ttft_ms"])
                for r, p, *_ in timed
                if p["ttft_ms"] is not None and r["ttft_ms"] is not None
            ]
        ),
        "tpot_mae_ms": mean(
            [
                abs(p["tpot_ms"] - r["tpot_ms"])
                for r, p, *_ in timed
                if p["tpot_ms"] is not None and r["tpot_ms"] is not None
            ]
        ),
    }


def experiments(splits):
    """Optional offline comparisons; gateway deployment uses the portable numeric artifact."""
    from sklearn.ensemble import (
        GradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.linear_model import LinearRegression, LogisticRegression

    models = {
        "logistic_linear": (LogisticRegression(max_iter=500, random_state=17), LinearRegression()),
        "random_forest": (
            RandomForestClassifier(n_estimators=40, random_state=17),
            RandomForestRegressor(n_estimators=40, random_state=17),
        ),
    }
    unavailable = []
    try:
        from xgboost import XGBClassifier, XGBRegressor

        models["xgboost"] = (
            XGBClassifier(n_estimators=30, n_jobs=1, random_state=17),
            XGBRegressor(n_estimators=30, n_jobs=1, random_state=17),
        )
    except (ImportError, OSError):
        unavailable.append("xgboost")
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor

        models["lightgbm"] = (
            LGBMClassifier(n_estimators=30, n_jobs=1, random_state=17, verbosity=-1),
            LGBMRegressor(n_estimators=30, n_jobs=1, random_state=17, verbosity=-1),
        )
    except (ImportError, OSError):
        unavailable.append("lightgbm")
    ids = sorted({r["model"] for r in splits["train"]})

    def vector(r):
        return r["features"] + [int(r["model"] == model_id) for model_id in ids]

    training, test = splits["train"], splits["test"]
    observed = [r for r in training if not r["error"]]
    timed = [r for r in test if not r["error"]]
    result = {}
    for name, (classifier, regressor) in models.items():
        metric = {}
        if len({r["success"] for r in training}) > 1:
            classifier.fit([vector(r) for r in training], [r["success"] for r in training])
            preds = classifier.predict_proba([vector(r) for r in test])[:, 1]
            metric["quality_brier"] = mean(
                [(float(p) - r["success"]) ** 2 for p, r in zip(preds, test, strict=True)]
            )
        if observed and timed:
            regressor.fit([vector(r) for r in observed], [r["latency_ms"] for r in observed])
            preds = regressor.predict([vector(r) for r in timed])
            metric["latency_mae_ms"] = mean(
                [abs(float(p) - r["latency_ms"]) for p, r in zip(preds, timed, strict=True)]
            )
        result[name] = metric
    if observed and timed:
        quantile = GradientBoostingRegressor(loss="quantile", alpha=0.9, random_state=17)
        quantile.fit([vector(r) for r in observed], [r["latency_ms"] for r in observed])
        tails = quantile.predict([vector(r) for r in timed])
        result["quantile_regression"] = {
            "p90_coverage": mean([int(r["latency_ms"] <= p) for p, r in zip(tails, timed, strict=True)])
        }
    return {"models": result, "unavailable": unavailable}


@contextmanager
def using_predictor(path):
    old = os.environ.get("INFEROPT_PREDICTOR_PATH")
    if path:
        os.environ["INFEROPT_PREDICTOR_PATH"] = str(path)
    else:
        os.environ.pop("INFEROPT_PREDICTOR_PATH", None)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("INFEROPT_PREDICTOR_PATH", None)
        else:
            os.environ["INFEROPT_PREDICTOR_PATH"] = old


def aggregate(rows, policy):
    n = len(rows)
    succeeded = sum(row["success"] for row in rows)
    latencies = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    known_cost = [r["actual_usd"] for r in rows if r.get("actual_usd") is not None]
    tokens = [
        r["input_tokens"] + r["output_tokens"]
        for r in rows
        if r.get("input_tokens") is not None and r.get("output_tokens") is not None
    ]
    elapsed = sum(latencies) / 1000
    timely = sum(1 for r in rows if r.get("success") and r.get("latency_ms", math.inf) <= SLO)
    return {
        "policy": policy,
        "tasks": n,
        "success_rate": succeeded / n if n else None,
        "tokens": sum(tokens) if len(tokens) == n else None,
        "usage_receipts": len(tokens),
        "output_tokens": sum(r["output_tokens"] for r in rows if r.get("output_tokens") is not None),
        "actual_usd": sum(known_cost) if len(known_cost) == n else None,
        "dollars_per_success": sum(known_cost) / succeeded
        if succeeded and len(known_cost) == n
        else None,
        "latency_p50_ms": learning.quantile(latencies, 0.5),
        "latency_p95_ms": learning.quantile(latencies, 0.95),
        "latency_p99_ms": learning.quantile(latencies, 0.99),
        "slo_attainment": mean(
            [int(not r.get("error") and r.get("latency_ms", math.inf) <= SLO) for r in rows]
        ),
        "serial_goodput_per_s": timely / elapsed if elapsed else None,
        "ttft_ms": mean([r.get("ttft_ms") for r in rows]),
        "tpot_ms": mean([r.get("tpot_ms") for r in rows]),
        "error_rate": mean([int(bool(r.get("error"))) for r in rows]),
        "large_model_calls": sum(r.get("tier") == "large" for r in rows),
        "selection_overhead_ms": mean([r.get("selection_overhead_ms") for r in rows]),
    }


def replay(artifact_path, observations, tasks):
    artifact = json.loads(Path(artifact_path).read_text())
    task_by_id = {t["id"]: t for t in tasks}
    recorded = {r["task_id"]: r for r in observations}
    held_out = {r["task_id"] for r in observations if r["family"] in artifact["families"]["test"]}
    if not held_out:
        raise ValueError("No held-out tasks for replay")
    if any(
        r["source"] != artifact["source"] or r["task_hash"] != fingerprint(task_by_id[r["task_id"]])
        for r in observations
    ):
        raise ValueError("Replay requires the same task definitions and source as collection")
    index = {(r["task_id"], r["model"], r["effort"], r["max_tokens"]): r for r in observations}
    models = list({r["model"]: r["config"] for r in observations}.values())
    reports = []
    for policy in (
        "strongest",
        "static",
        "cheapest",
        "weighted",
        "rule_pareto",
        "pareto",
        "fixed_high",
    ):
        results = []
        with using_predictor(None if policy == "rule_pareto" else artifact_path):
            for task_id in sorted(held_out):
                req = request_for(task_by_id[task_id])
                if artifact["source"] == "mock":
                    from .provider_mock import mock_prompt_tokens

                    req["_input_tokens"] = mock_prompt_tokens(req)
                req["_embedding"] = recorded[task_id]["features"][-16:]
                req["_embedding_name"] = recorded[task_id]["encoder"]
                req["metadata"].update(
                    policy="pareto" if policy in {"rule_pareto", "fixed_high"} else policy,
                    reasoning_policy="high" if policy == "fixed_high" else "adaptive",
                )
                before = time.perf_counter()
                decision = choose(models, req, BUDGET, [])
                overhead = (time.perf_counter() - before) * 1000
                match = index.get(
                    (
                        task_id,
                        decision["model"],
                        (decision["reasoning"] or {}).get("effort"),
                        decision["max_tokens"],
                    )
                )
                if match is None:
                    raise ValueError(
                        f"No matching observed configuration for {task_id}; collect all configurations"
                    )
                results.append(
                    dict(match, tier=match["config"]["tier"], selection_overhead_ms=overhead)
                )
        reports.append(aggregate(results, policy))
    return reports


async def gateway_suite(artifact_path):
    """Real gateway calls through isolated SQLite ledgers using the local mock."""
    from .engine import Engine

    research = [
        (DEFAULT_QUERY, {"BUD", "SLO"}),
        ("How does cache isolation work for tool requests?", {"ISO"}),
        ("How do training groups and calibration guide predictor accuracy?", {"FIT"}),
    ]
    workflows = []
    for name, policy, allocation, effort, aware in (
        ("strongest_equal", "strongest", "equal", "high", True),
        ("equal", "pareto", "equal", "adaptive", True),
        ("static", "pareto", "static", "adaptive", True),
        ("dynamic", "pareto", "dynamic", "adaptive", True),
        ("utility", "pareto", "utility", "adaptive", True),
        ("individual", "pareto", "utility", "adaptive", False),
    ):
        runs = []
        with using_predictor(None if policy == "strongest" else artifact_path):
            for query, required in research:
                engine = Engine(mode="mock", db_path=":memory:", redis_url="")

                async def complete(req, *, workflow_aware=aware, backend=engine):
                    if not workflow_aware:
                        req["metadata"]["workflow_stages_remaining"] = 1
                    return await backend.complete(req)

                try:
                    result = await run_workflow(
                        complete,
                        query,
                        policy,
                        allocation=allocation,
                        reasoning_policy=effort,
                        budget={**BUDGET, "output_tokens": 850},
                    )
                    traces = engine.ledger.history("local")
                    cited = {x for x in required if f"[{x}]" in result["report"]}
                    attempts = [attempt for trace in traces for attempt in trace["attempts"]]
                    runs.append(
                        {
                            "question": query,
                            "completed": result["success"],
                            "failure": result["failure"],
                            "success": result["success"] and cited == required,
                            "required_source_recall": len(cited) / len(required),
                            "latency_ms": result["latency_ms"],
                            "tokens": result["usage"]["total_tokens"],
                            "output_tokens": result["usage"]["completion_tokens"],
                            "stages": len(result["stages"]),
                            "calls": len(attempts),
                            "escalations": sum(max(0, len(t["attempts"]) - 1) for t in traces),
                            "budget_overruns": sum(bool(a["budget_overrun"]) for a in attempts),
                            "actual_usd": sum(t["cost_usd"] for t in traces),
                            "stage_limits": [
                                s["x_inferopt"]["decision"]["stage_allowance"] for s in result["stages"]
                            ],
                            "models": [s["model"] for s in result["stages"]],
                        }
                    )
                finally:
                    await engine.close()
        workflows.append(
            {
                "policy": name,
                "runs": runs,
                "success_rate": mean([int(r["success"]) for r in runs]),
                "tokens": sum(r["tokens"] for r in runs),
                "latency_p95_ms": learning.quantile([r["latency_ms"] for r in runs], 0.95),
            }
        )
    caching = []
    cases = [
        ("Compute 12 + 9", "21"),
        ("Compute 12 + 9", "21"),
        ("Please Compute 12 + 9", "21"),
        ("Compute 12 + 8", "20"),
        ("Compute 12 + 8", "20"),
        ("Please Compute 12 + 8", "20"),
    ]
    for enabled in (False, True):
        engine = Engine(mode="mock", db_path=":memory:", redis_url="")
        hits, correct_hits, correct, calls, tokens = 0, 0, 0, 0, 0
        types = Counter()
        try:
            for prompt, expected in cases:
                result = await engine.complete(
                    {
                        "messages": [{"role": "user", "content": prompt}],
                        "metadata": {"cache": enabled, "cache_safe": True},
                    }
                )
                matches = result["choices"][0]["message"]["content"] == expected
                t = result["x_inferopt"]
                correct += matches
                types[t["cache"]] += 1
                hits += t["cache_hit"]
                correct_hits += t["cache_hit"] and matches
                tokens += result["usage"]["total_tokens"]
                calls += len(t["attempts"])
        finally:
            await engine.close()
        caching.append(
            {
                "enabled": enabled,
                "requests": len(cases),
                "calls": calls,
                "tokens": tokens,
                "correct": correct,
                "hit_rate": hits / len(cases),
                "hit_precision": correct_hits / hits if hits else None,
                "cache_types": dict(types),
            }
        )
    return {"workflows": workflows, "cache_ablation": caching}


def dataset_manifest(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row, sort_keys=True, allow_nan=False).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def fit(rows, source, args):
    artifact, splits = learning.train(rows, source, args.seed)
    artifact["dataset_digest"] = dataset_manifest(rows)
    write_json(args.artifact, artifact)
    report = score_predictor(artifact, splits)
    if getattr(args, "compare_estimators", False):
        report["experiments"] = experiments(splits)
    return artifact, report


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    for action in ("collect", "train", "benchmark", "replay"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--source", choices=["mock", "ollama", "openrouter"], default="mock")
        cmd.add_argument("--observations", type=Path, default=DEFAULT_ROWS)
        cmd.add_argument("--seed", type=int, default=17)
        cmd.add_argument("--dataset", type=Path, default=DATA / "golden.jsonl")
        if action in {"train", "benchmark", "replay"}:
            cmd.add_argument("--artifact", type=Path, default=DEFAULT_MODEL)
        if action in {"train", "benchmark"}:
            cmd.add_argument("--compare-estimators", action="store_true")
        if action in {"collect", "benchmark"}:
            cmd.add_argument("--models", nargs="+", help="Exact eligible free model IDs")
        if action in {"benchmark", "replay"}:
            cmd.add_argument("--output", type=Path, default=DEFAULT_REPORT)
            cmd.add_argument("--mlflow-uri", help="Optional MLflow experiment tracking URI")
            cmd.add_argument("--equivalent-input-per-million", type=float)
            cmd.add_argument("--equivalent-output-per-million", type=float)
    return cli


async def main(args):
    from dotenv import load_dotenv

    load_dotenv()
    tasks = read_rows(args.dataset)
    if args.command == "collect" or (args.command == "benchmark" and not args.observations.exists()):
        rows = await collect(args.source, tasks, args.models, args.seed)
        write_text(args.observations, "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
        if args.command == "collect":
            return {
                "observations": str(args.observations),
                "source": args.source,
                "rows": len(rows),
                "errors": sum(bool(r["error"]) for r in rows),
            }
    else:
        rows = read_rows(args.observations)
    if not rows or any(r["source"] != args.source for r in rows):
        raise ValueError("Observation source must match --source")
    if args.command != "replay":
        artifact, scores = fit(rows, args.source, args)
    else:
        artifact = json.loads(args.artifact.read_text())
        if artifact["dataset_digest"] != dataset_manifest(rows):
            raise ValueError("Artifact and observation datasets differ")
        scores = score_predictor(artifact, learning.grouped_split(rows, artifact["seed"]))
    if args.command == "train":
        return {"artifact": str(args.artifact), "source": args.source, "test_scores": scores}
    policies = replay(args.artifact, rows, tasks)
    if args.equivalent_input_per_million is not None or args.equivalent_output_per_million is not None:
        rates = [args.equivalent_input_per_million, args.equivalent_output_per_million]
        if any(r is None or not math.isfinite(r) or r < 0 for r in rates):
            raise ValueError("Provide both nonnegative equivalent prices per million tokens")
        for policy in policies:
            if policy["tokens"] is not None:
                policy["equivalent_usd"] = (
                    (policy["tokens"] - policy["output_tokens"]) * rates[0]
                    + policy["output_tokens"] * rates[1]
                ) / 1e6
    else:
        rates = None
    result = {
        "generated_at": datetime.now(UTC).isoformat(),
        "provenance": "deterministic mock execution"
        if args.source == "mock"
        else "recorded provider execution",
        "source": args.source,
        "experiment": "held-out matched-configuration replay",
        "seed": artifact["seed"],
        "machine": {
            "system": platform.system(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
        },
        "dataset_digest": artifact["dataset_digest"],
        "observations": len(rows),
        "tasks": len({r["task_id"] for r in rows}),
        "families": artifact["families"],
        "model_ids": sorted(artifact["models"]),
        "encoder": artifact["encoder"],
        "slo_ms": SLO,
        "equivalent_prices_per_million": rates,
        "predictor": scores,
        "policies": policies,
    }
    if args.command == "benchmark" and args.source == "mock":
        result.update(await gateway_suite(args.artifact))
    write_json(args.output, result)
    if args.mlflow_uri:
        import mlflow

        mlflow.set_tracking_uri(args.mlflow_uri)
        mlflow.set_experiment("inferopt-routing")
        with mlflow.start_run():
            mlflow.log_params(
                {"source": args.source, "seed": artifact["seed"], "dataset": artifact["dataset_digest"]}
            )
            mlflow.log_metrics({k: v for k, v in scores.items() if isinstance(v, (int, float))})
            mlflow.log_artifact(str(args.output))
    return {
        "report": str(args.output),
        "observations": len(rows),
        "held_out_rows": scores["held_out_rows"],
        "policies": [p["policy"] for p in policies],
    }


if __name__ == "__main__":
    try:
        print(json.dumps(asyncio.run(main(parser().parse_args())), indent=2, allow_nan=False))
    except (ValueError, OSError, ImportError) as exc:
        sys.exit(str(exc))
