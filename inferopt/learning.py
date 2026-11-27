"""Portable numeric predictors fitted exclusively to measured observations."""

from __future__ import annotations

import json
import math
import os
import random
import re
import statistics
from functools import lru_cache
from pathlib import Path

from .cache import lexical_vector

VERSION = 1
CATEGORIES = ("classification", "extraction", "summary", "math", "coding", "multi-hop", "rag")
TIERS = ("small", "medium", "large")
STAGES = ("decompose", "retrieve", "rank", "verify", "write", "critique")


def quantile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * fraction
    lo = int(pos)
    return ordered[lo] + (ordered[math.ceil(pos)] - ordered[lo]) * (pos - lo)


def prompt_text(request):
    return "\n".join(
        item["content"]
        if isinstance(item.get("content"), str)
        else json.dumps(item.get("content", ""), ensure_ascii=False)
        for item in request.get("messages", [])
    )


def profile(request):
    text = prompt_text(request).lower()
    words = re.findall(r"[\w'-]+", text)
    meta = request.get("metadata") or {}
    reasoning = sum(
        text.count(term)
        for term in (
            "reason",
            "evidence",
            "verify",
            "proof",
            "explain",
            "analyze",
            "compare",
            "algorithm",
            "complex",
            "calculate",
            "critique",
            "relationship",
        )
    )
    complexity = min(
        1.0,
        0.14
        + 0.14 * math.log1p(len(words) / 24)
        + min(0.53, reasoning * 0.09)
        + 0.15 * bool(request.get("tools")),
    )
    vector = [0.0] * 16
    last = next(
        (
            m.get("content", "")
            for m in reversed(request.get("messages", []))
            if m.get("role") == "user"
        ),
        "",
    )
    encoded = request.get("_embedding") or lexical_vector(last if isinstance(last, str) else text)
    for index, value in enumerate(encoded):
        vector[index % len(vector)] += value
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return {
        "encoder": request.get("_embedding_name", "lexical-hash-v1"),
        "complexity": complexity,
        "words": len(words),
        "embedding": [x / norm for x in vector],
        "turns": len(request.get("messages", [])),
        "task_category": meta.get("task_category", ""),
        "input_tokens": request.get("_input_tokens", max(1, len(text.encode()) / 4)),
        "stage": meta.get("stage", ""),
        "structured": bool(request.get("response_format")),
        "tools": bool(request.get("tools")),
    }


def features(info, model, max_tokens, effort, deadline_ms=None, output_remaining=None):
    tier = TIERS.index(model["tier"])
    return [
        1.0,
        info["complexity"],
        min(1.0, math.log1p(info["words"]) / 10),
        min(1.0, info["turns"] / 16),
        float(info["structured"]),
        float(info["tools"]),
        math.log1p(max_tokens) / 12,
        tier / 2,
        info["complexity"] * tier / 2,
        {"low": 0.25, "medium": 0.6, "high": 1.0}.get(effort, 0.0),
        min(1.0, math.log1p(max(deadline_ms or 0, 0)) / 13),
        min(1.0, math.log1p(max(output_remaining or 0, 0)) / 15),
        min(1.0, math.log1p(model.get("context_length", 0)) / 16),
        *[float(info["stage"] == stage) for stage in STAGES],
        *[float(info["task_category"] == cat) for cat in CATEGORIES],
        min(1.0, math.log1p(info["input_tokens"]) / 12),
        *info["embedding"],
    ]


FEATURE_COUNT = 14 + len(STAGES) + len(CATEGORIES) + 16


def grouped_split(rows, seed=17):
    """Every observation of a template family stays in one partition."""
    groups = sorted({row["family"] for row in rows})
    if len(groups) < 5:
        raise ValueError("Training requires at least five independent task families")
    random.Random(seed).shuffle(groups)
    count = max(1, len(groups) // 5)
    members = {
        "test": groups[:count],
        "calibration": groups[count : 2 * count],
        "train": groups[2 * count :],
    }
    return {key: [r for r in rows if r["family"] in families] for key, families in members.items()}


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def logistic(score):
    return 1 / (1 + math.exp(-min(35, max(-35, score))))


def _fit(xs, ys, binary):
    weights = [0.0] * FEATURE_COUNT
    avg = statistics.mean(ys)
    weights[0] = math.log((avg + 0.01) / (1.01 - avg)) if binary else avg
    for _ in range(100):
        gradient = [0.0] * FEATURE_COUNT
        for x, y in zip(xs, ys, strict=True):
            estimate = _dot(x, weights)
            error = (logistic(estimate) if binary else estimate) - y
            for i, value in enumerate(x):
                gradient[i] += value * error
        for i, total in enumerate(gradient):
            weights[i] -= 0.12 * (total / len(ys) + (0.025 * weights[i] if i else 0.0))
    return weights


def _raw(model, x, key):
    score = _dot(model[key], x)
    if key == "quality":
        return logistic(score)
    return max(0, math.expm1(min(30.0, score)))


def train(rows, source, seed=17):
    if source not in {"mock", "openrouter", "ollama"} or any(r["source"] != source for r in rows):
        raise ValueError("Collect one provider per artifact; observations must match training source")
    task_families = {}
    for r in rows:
        if task_families.setdefault(r["task_id"], r["family"]) != r["family"]:
            raise ValueError("Task appears in multiple families")
        if len(r["features"]) != FEATURE_COUNT or not all(math.isfinite(v) for v in r["features"]):
            raise ValueError("Invalid feature vector")
        if r["success"] not in (0, 1):
            raise ValueError("Expected measured binary success label")
    encoders = {r.get("encoder", "lexical-hash-v1") for r in rows}
    if len(encoders) != 1:
        raise ValueError("Training requires one embedding encoder")
    splits = grouped_split(rows, seed)
    fitted = {}
    for model_id in sorted({r["model"] for r in rows}):
        training = [r for r in splits["train"] if r["model"] == model_id]
        calibration = [r for r in splits["calibration"] if r["model"] == model_id]
        if not training or not calibration:
            continue
        fitted_model = {"provider_version": training[0]["config"].get("version")}
        for key, label in (
            ("quality", "success"),
            ("latency_ms", "latency_ms"),
            ("tokens", "output_tokens"),
            ("ttft_ms", "ttft_ms"),
            ("tpot_ms", "tpot_ms"),
        ):
            available = [
                r
                for r in training
                if r.get(label) is not None and (key == "quality" or not r.get("error"))
            ]
            if available:
                ys = [r[label] if key == "quality" else math.log1p(r[label]) for r in available]
                fitted_model[key] = _fit([r["features"] for r in available], ys, key == "quality")
        if not {"quality", "latency_ms", "tokens"} <= fitted_model.keys():
            continue
        # Laplace-regularized bin calibration shrinks sparse bins towards the raw prior.
        bins = [[0, 0] for _ in range(5)]
        residuals = []
        for r in calibration:
            raw = _raw(fitted_model, r["features"], "quality")
            bucket = bins[min(4, int(5 * raw))]
            bucket[0] += r["success"]
            bucket[1] += 1
            if not r.get("error") and r.get("latency_ms") is not None:
                residuals.append(r["latency_ms"] - _raw(fitted_model, r["features"], "latency_ms"))
        if not residuals:
            continue
        fitted_model.update(bins=bins, residuals=sorted(residuals), train_count=len(training))
        fitted[model_id] = fitted_model
    if not fitted:
        raise ValueError(
            "Insufficient successful timing observations in training and calibration partitions"
        )
    artifact = {
        "version": VERSION,
        "source": source,
        "seed": seed,
        "encoder": encoders.pop(),
        "models": fitted,
        "families": {k: sorted({r["family"] for r in v}) for k, v in splits.items()},
    }
    return artifact, splits


def predict(artifact, model, x, deadline_ms, encoder="lexical-hash-v1"):
    if artifact and artifact.get("encoder") != encoder:
        return None
    if not artifact or artifact["source"] != model["provider"] or model["id"] not in artifact["models"]:
        return None
    learned = artifact["models"][model["id"]]
    if learned.get("provider_version") != model.get("version"):
        return None
    raw = _raw(learned, x, "quality")
    yes, count = learned["bins"][min(4, int(5 * raw))]
    quality = (yes + 3 * raw) / (count + 3)
    latency = _raw(learned, x, "latency_ms")
    residuals = learned["residuals"]
    deadline = math.inf if deadline_ms is None else deadline_ms
    return {
        "quality": quality,
        "quality_raw": raw,
        "latency_ms": latency,
        "latency_p90_ms": max(latency, latency + quantile(residuals, 0.9)),
        "tokens": max(1, round(_raw(learned, x, "tokens"))),
        "slo_probability": (1 + sum(latency + r <= deadline for r in residuals)) / (1 + len(residuals)),
        "ttft_ms": _raw(learned, x, "ttft_ms") if "ttft_ms" in learned else None,
        "tpot_ms": _raw(learned, x, "tpot_ms") if "tpot_ms" in learned else None,
        "prediction_source": f"learned:{artifact['source']}:v{VERSION}",
    }


@lru_cache(maxsize=4)
def _read(path, modified_ns, size):
    if size > 16_000_000:
        raise ValueError("Predictor exceeds size limit")
    data = json.loads(Path(path).read_text())
    if data["version"] != VERSION or not isinstance(data["models"], dict):
        raise ValueError("Unsupported predictor")
    for model in data["models"].values():
        for key in ("quality", "latency_ms", "tokens", "ttft_ms", "tpot_ms"):
            if key not in model and key in ("ttft_ms", "tpot_ms"):
                continue
            if len(model[key]) != FEATURE_COUNT or not all(math.isfinite(v) for v in model[key]):
                raise ValueError("Invalid predictor weights")
        if len(model["bins"]) != 5 or any(
            len(b) != 2 or not (0 <= b[0] <= b[1]) for b in model["bins"]
        ):
            raise ValueError("Invalid calibration bins")
        if (
            not isinstance(model["residuals"], list)
            or not model["residuals"]
            or not all(math.isfinite(v) for v in model["residuals"])
        ):
            raise ValueError("Invalid latency residuals")
    return data


def load_artifact():
    path = os.environ.get("INFEROPT_PREDICTOR_PATH")
    if not path:
        return None
    try:
        stat = Path(path).stat()
        return _read(path, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, AttributeError):
        return None
