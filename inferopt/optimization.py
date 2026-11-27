"""Constrained model and reasoning selection for one agent stage."""

from __future__ import annotations

import json
import math
import statistics

from . import learning

STAGE_UTILITY = dict(zip(learning.STAGES, (0.8, 0.7, 0.75, 1.35, 1.8, 1.15), strict=True))
TIER = {"small": 0, "medium": 1, "large": 2}
POLICIES = {"pareto", "strongest", "cheapest", "weighted", "static"}
ALLOCATIONS = {"utility", "equal", "static", "dynamic"}


def estimate_input(request):
    """Conservative text-only admission estimate including chat framing and tool schemas."""
    payload = {
        k: request[k] for k in ("messages", "tools", "response_format", "tool_choice") if k in request
    }
    return (
        12
        + 4 * len(request.get("messages", []))
        + len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode())
    )


def _stages(meta):
    stage = meta.get("stage", "request")
    remaining = meta.get("workflow_stages_remaining", 1)
    if isinstance(remaining, list):
        if len(remaining) > 1000 or any(not isinstance(s, str) for s in remaining):
            raise ValueError("Invalid workflow stage list")
        return remaining if remaining and remaining[0] == stage else [stage, *remaining]
    count = int(remaining)
    if not 1 <= count <= 1000:
        raise ValueError("workflow_stages_remaining must be between 1 and 1000")
    if stage in learning.STAGES:
        index = learning.STAGES.index(stage)
        suffix = list(learning.STAGES[index : index + count])
        return suffix + ["request"] * (count - len(suffix))
    return [stage] + ["request"] * (count - 1)


def stage_allowance(remaining, meta, complexity, history):
    """Maximize sum w_i log(1+b_i/k_i) under a shared stage token budget."""
    stages = _stages(meta)
    method = meta.get("allocation", "utility")
    if method not in ALLOCATIONS:
        raise ValueError("Unknown allocation policy")
    if len(stages) == 1:
        return max(0, int(remaining))
    reserve = math.ceil(remaining * 0.05)
    available = max(0, remaining - reserve)
    weights = [STAGE_UTILITY.get(s, 1.0) for s in stages]
    if method == "equal":
        return available // len(stages)
    if method == "static":
        return int(available * weights[0] / sum(weights))
    recent = {}
    for s in set(stages):
        samples = [
            r["output_tokens"]
            for r in history[:100]
            if r.get("stage") == s
            and r.get("output_tokens", 0) > 0
            and not r.get("cache_hit")
            and r.get("status", "ok") == "ok"
        ]
        recent[s] = statistics.median(samples) if samples else 64 * STAGE_UTILITY.get(s, 1.0)
    needs = [recent[s] for s in stages]
    needs[0] *= 0.8 + complexity
    if method == "dynamic":
        return int(available * needs[0] / sum(needs))
    # Inverse marginal utility gives b_i=max(0, w_i/lambda-k_i).
    weights[0] *= 0.85 + 0.7 * complexity
    # Give every stage a small base allowance before distributing surplus.
    base = min(24, available // len(stages))
    extra = available - base * len(stages)
    low, high = 0.0, (extra + max(needs)) / min(weights)
    for _ in range(34):
        multiplier = (low + high) / 2
        if sum(max(0.0, w * multiplier - k) for w, k in zip(weights, needs, strict=True)) > extra:
            high = multiplier
        else:
            low = multiplier
    return base + int(max(0.0, weights[0] * low - needs[0]))


def dominates(a, b):
    keys = ("latency_ms", "tokens", "usd", "escalation_risk", "slo_violation_risk")
    return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)


def rank_frontiers(feasible):
    # Every strictly dominating point precedes its dominated points in objective order.
    ordered = sorted(
        feasible,
        key=lambda c: (
            c["latency_ms"],
            c["tokens"],
            c["usd"],
            c["escalation_risk"],
            c["slo_violation_risk"],
        ),
    )
    for i, candidate in enumerate(ordered):
        rank = (
            max(
                (previous["pareto_rank"] for previous in ordered[:i] if dominates(previous, candidate)),
                default=-1,
            )
            + 1
        )
        candidate["pareto_rank"] = rank
        candidate["frontier"] = rank == 0
    return [c for c in feasible if c["frontier"]]


def _history(model, history):
    return [
        r
        for r in history[:100]
        if r.get("model") == model["id"]
        and r.get("status", "ok") == "ok"
        and not r.get("cache_hit")
        and r.get("latency_ms", 0) > 0
    ][:24]


def _estimate(model, info, cap, effort, deadline, output_remaining, history, artifact):
    recent = _history(model, history)
    tier = TIER[model["tier"]]
    complexity = info["complexity"]
    x = learning.features(info, model, cap, effort, deadline, output_remaining)
    learned = learning.predict(artifact, model, x, deadline, info["encoder"])
    times = [r["latency_ms"] for r in recent]
    drift = False
    if learned and len(times) >= 6:
        ratio = statistics.median(times[:6]) / max(0.1, learned["latency_ms"])
        drift = ratio > 2.0 or ratio < 0.5
    if learned and not drift:
        learned["tokens"] = min(cap, learned["tokens"])
        return learned
    strength = {"low": 0, "medium": 1, "high": 2}.get(effort, 0)
    expected = max(6, round((14 + info["words"] * 0.14 + complexity * 65) * (1 + strength * 0.32)))
    quality = min(
        0.985,
        0.89
        - complexity * (0.62 - 0.21 * tier)
        + 0.032 * tier
        + complexity * (0, 0.07, 0.105)[strength],
    )
    quality *= min(1.0, 0.25 + 0.75 * cap / expected)
    tokens = min(cap, expected)
    ttft = (5 + 3 * tier if model["provider"] == "mock" else 220 + 160 * tier) + info["words"] * 0.04
    tpot = 0.18 + 0.12 * tier if model["provider"] == "mock" else 8.0 + 6 * tier
    latency = ttft + max(0, tokens - 1) * tpot
    p90 = latency * 1.5
    source = "heuristic"
    if times:
        latency = times[-1]
        for value in reversed(times[:-1]):
            latency = 0.35 * value + 0.65 * latency
        p90 = max(latency, learning.quantile(times, 0.9))
        ttft_samples = [r["ttft_ms"] for r in recent if r.get("ttft_ms") is not None]
        ttft = statistics.median(ttft_samples) if ttft_samples else None
        tpot_samples = [r["tpot_ms"] for r in recent if r.get("tpot_ms") is not None]
        tpot = statistics.median(tpot_samples) if tpot_samples else None
        source = "ewma_drift_fallback" if drift else "historical_ewma"
    probability = 1.0
    if deadline is not None:
        probability = (
            (1 + sum(ms <= deadline for ms in times)) / (len(times) + 2)
            if times
            else learning.logistic((deadline - latency) / max(1.0, latency * 0.25))
        )
    return {
        "quality": learned["quality"] if drift else quality,
        "latency_ms": latency,
        "latency_p90_ms": p90,
        "tokens": tokens,
        "slo_probability": probability,
        "ttft_ms": ttft,
        "tpot_ms": tpot,
        "prediction_source": source,
    }


def _capability(request, model):
    supported = set(model.get("supported_parameters", []))
    for key in (
        "tools",
        "tool_choice",
        "temperature",
        "top_p",
        "seed",
        "stop",
        "frequency_penalty",
        "presence_penalty",
        "parallel_tool_calls",
    ):
        if request.get(key) is not None and key not in supported:
            return f"{key} unsupported"
    fmt = (request.get("response_format") or {}).get("type", "text")
    if fmt == "json_schema" and "structured_outputs" not in supported:
        return "structured outputs unsupported"
    if fmt == "json_object" and "response_format" not in supported:
        return "JSON mode unsupported"
    if request.get("reasoning") and "reasoning" not in supported:
        return "reasoning unsupported"
    return None


def _reasoning_choices(request, model, mode):
    if request.get("reasoning") is not None:
        return [request["reasoning"]]
    if "reasoning" not in model.get("supported_parameters", []):
        return [None]
    choices = model.get("reasoning_efforts") or ["low", "medium", "high"]
    return [{"effort": e} for e in choices if mode == "adaptive" or e == mode]


def choose(models: list[dict], request: dict, remaining: dict, history: list[dict]) -> dict:
    meta = request.get("metadata") or {}
    policy = meta.get("policy", "pareto")
    reasoning_policy = meta.get("reasoning_policy", "adaptive")
    if policy not in POLICIES or reasoning_policy not in {"adaptive", "low", "medium", "high"}:
        raise ValueError("Unknown routing or reasoning policy")
    info = learning.profile(request)
    cap = int(request.get("max_completion_tokens") or request.get("max_tokens") or 512)
    input_count = int(request.get("_input_tokens", estimate_input(request)))
    output_remaining = int(remaining.get("output_tokens", cap * len(_stages(meta))))
    allowance = stage_allowance(output_remaining, meta, info["complexity"], history)
    deadline = meta.get("deadline_ms")
    if deadline is not None and (not math.isfinite(deadline) or deadline <= 0):
        raise ValueError("deadline_ms must be finite and positive")
    workflow_ms = meta.get("workflow_remaining_ms")
    if workflow_ms is not None:
        stages = _stages(meta)
        fraction = STAGE_UTILITY.get(stages[0], 1.0) / sum(STAGE_UTILITY.get(s, 1.0) for s in stages)
        deadline = min(deadline if deadline is not None else math.inf, workflow_ms * fraction)
    min_quality = float(meta.get("min_quality", 0))
    if not math.isfinite(min_quality) or not 0 <= min_quality <= 1:
        raise ValueError("min_quality must be between zero and one")
    artifact = learning.load_artifact()
    candidates = []
    for model in models:
        if model.get("paid") and request.get("model") != model["id"]:
            continue
        if request.get("model") not in (
            None,
            "",
            "auto",
            "inferopt/auto",
            "inferopt-auto",
            model["id"],
        ):
            continue
        for reasoning in _reasoning_choices(request, model, reasoning_policy):
            effort = (reasoning or {}).get("effort")
            # Preserve user ceilings. Dynamic caps allow harder stages more output.
            adaptive_cap = max(64, round(96 + info["complexity"] * 370 + info["words"] * 0.45))
            if effort in {"medium", "high"}:
                adaptive_cap += 96 if effort == "medium" else 192
            reserved_input = input_count if model["provider"] == "mock" else model["context_length"]
            ceiling = min(
                cap,
                allowance,
                model["context_length"] - input_count,
                model.get("max_completion_tokens") or cap,
            )
            if reasoning_policy == "adaptive":
                ceiling = min(ceiling, adaptive_cap)
            output_price = model["output_price"]
            fixed_cost = reserved_input * model["input_price"]
            usd_remaining = remaining.get("usd", math.inf)
            if output_price > 0 and math.isfinite(usd_remaining):
                ceiling = min(ceiling, math.floor((usd_remaining - fixed_cost) / output_price + 1e-9))
            predicted = _estimate(
                model, info, max(1, ceiling), effort, deadline, output_remaining, history, artifact
            )
            reserved_cost = fixed_cost + max(0, ceiling) * output_price
            reason = _capability(request, model)
            if model.get("available") is False:
                reason = "model unavailable"
            elif effort and model.get("reasoning_efforts") and effort not in model["reasoning_efforts"]:
                reason = "reasoning effort unsupported"
            elif reasoning and "max_tokens" in reasoning and reasoning["max_tokens"] > ceiling:
                reason = "reasoning allowance exceeds completion ceiling"
            elif reserved_input > remaining.get("input_tokens", math.inf) or ceiling < 1:
                reason = "input, context, cost or stage token budget exhausted"
            elif request.get("tools") and remaining.get("tool_calls", 1) < 1:
                reason = "tool-call budget exhausted"
            elif reserved_cost > usd_remaining + 1e-12:
                reason = "monetary budget exhausted"
            elif predicted["quality"] < min_quality:
                reason = "below minimum quality"
            elif deadline is not None and predicted["latency_p90_ms"] > deadline:
                reason = "predicted tail latency exceeds deadline"
            candidate = dict(
                predicted,
                model=model["id"],
                tier=model["tier"],
                reasoning=reasoning,
                max_tokens=max(0, ceiling),
                input_tokens=reserved_input,
                estimated_input_tokens=input_count,
                usd=input_count * model["input_price"] + predicted["tokens"] * output_price,
                reserved_usd=reserved_cost,
                escalation_risk=1 - predicted["quality"],
                slo_violation_risk=1 - predicted["slo_probability"],
                feasible=reason is None,
                reason=reason or "within constraints",
                selected=False,
                frontier=False,
                pareto_rank=None,
                remaining_output_after_reservation=max(0, output_remaining - max(0, ceiling)),
            )
            candidates.append(candidate)
    feasible = [c for c in candidates if c["feasible"]]
    if not feasible:
        reasons = ", ".join(sorted({c["reason"] for c in candidates}))
        raise ValueError(f"No feasible configuration ({reasons or 'no matching model'})")
    frontier = rank_frontiers(feasible)
    if policy == "strongest":
        selected = max(feasible, key=lambda c: (TIER[c["tier"]], c["quality"], -c["latency_ms"]))
    elif policy == "cheapest":
        selected = min(
            feasible, key=lambda c: (c["usd"], c["tokens"], TIER[c["tier"]], c["latency_ms"])
        )
    elif policy == "static":
        tier = 2 if meta.get("stage") in {"verify", "write", "critique"} else 1
        selected = min(feasible, key=lambda c: (abs(TIER[c["tier"]] - tier), c["model"], c["tokens"]))
    elif policy == "weighted":
        max_ms = max(1.0, max(c["latency_ms"] for c in feasible))
        max_tokens = max(1, max(c["tokens"] for c in feasible))
        max_usd = max(1e-12, max(c["usd"] for c in feasible))
        selected = min(
            feasible,
            key=lambda c: (
                0.5 * c["escalation_risk"]
                + 0.25 * c["latency_ms"] / max_ms
                + 0.15 * c["tokens"] / max_tokens
                + 0.1 * c["usd"] / max_usd
            ),
        )
    else:
        # Satisficing: spend incremental resources only for meaningful success gains.
        aspiration = max(min_quality, 0.76 + 0.08 * info["complexity"])
        eligible = [c for c in frontier if c["quality"] >= aspiration]
        selected = (
            min(eligible, key=lambda c: (c["usd"], c["tokens"], c["latency_ms"], -c["quality"]))
            if eligible
            else max(frontier, key=lambda c: (c["quality"], -c["usd"], -c["latency_ms"]))
        )
    selected["selected"] = True
    reason = (
        f"{policy} selected {selected['model']} from {len(feasible)} feasible configurations "
        f"with an output allowance of {allowance} tokens"
    )
    return {
        "model": selected["model"],
        "max_tokens": selected["max_tokens"],
        "reasoning": selected["reasoning"],
        "predicted_ms": selected["latency_ms"],
        "prediction_source": selected["prediction_source"],
        "reason": reason,
        "candidates": candidates,
        "stage_allowance": allowance,
        "input_tokens": selected["input_tokens"],
    }
