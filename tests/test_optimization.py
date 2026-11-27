import pytest

from inferopt.optimization import choose, rank_frontiers, stage_allowance


def model(name="small", **changes):
    return {
        "id": "mock/" + name,
        "tier": name,
        "provider": "mock",
        "context_length": 4096,
        "supported_parameters": [],
        "input_price": 0.0,
        "output_price": 0.0,
        **changes,
    }


def req(**kwargs):
    return {"messages": [{"role": "user", "content": "Add 2 and 5."}], "_input_tokens": 12, **kwargs}


def test_frontier_layers_preserve_duplicate_and_cross_objective_tradeoffs():
    rows = [
        dict(latency_ms=ms, tokens=t, usd=0, escalation_risk=0.1, slo_violation_risk=0)
        for ms, t in ((1, 5), (1, 5), (2, 3), (3, 10), (4, 12))
    ]
    frontier = rank_frontiers(rows)
    assert len(frontier) == 3
    assert [r["pareto_rank"] for r in rows] == [0, 0, 0, 1, 2]


def test_context_budget_and_model_cap_apply_before_selection():
    decision = choose(
        [model(max_completion_tokens=20), model("large", context_length=10)],
        req(max_tokens=35),
        {"input_tokens": 12, "output_tokens": 25},
        [],
    )
    assert decision["model"] == "mock/small"
    assert decision["max_tokens"] == 20
    assert not decision["candidates"][1]["feasible"]
    with pytest.raises(ValueError, match="No feasible"):
        choose([model()], req(), {"input_tokens": 11}, [])


def test_generation_parameters_and_component_specific_reasoning():
    medium = model("medium", supported_parameters=["reasoning", "seed"], reasoning_efforts=["low"])
    result = choose([model(), medium], req(seed=42), {}, [])
    assert result["model"] == "mock/medium"
    assert result["reasoning"] == {"effort": "low"}
    assert not result["candidates"][0]["feasible"]
    with pytest.raises(ValueError, match="reasoning effort"):
        choose([medium], req(reasoning={"effort": "high"}), {}, [])
    with pytest.raises(ValueError, match="ceiling"):
        choose([medium], req(reasoning={"max_tokens": 64}, max_tokens=32), {}, [])
    assert choose([model()], req(), {}, [])["reasoning"] is None


def test_reservation_consumes_full_hosted_input_and_limits_paid_routing():
    m = model(
        provider="openrouter",
        id="hosted",
        context_length=1000,
        paid=True,
        input_price=0.0001,
        output_price=0.001,
    )
    with pytest.raises(ValueError, match="No feasible"):
        choose([m], req(), {"usd": 4}, [])
    with pytest.raises(ValueError, match="No feasible"):
        choose([m], req(model="hosted"), {"input_tokens": 999, "usd": 2}, [])
    selected = choose([m], req(model="hosted", max_tokens=64), {"input_tokens": 1000, "usd": 0.11}, [])
    assert selected["max_tokens"] == 10
    assert selected["input_tokens"] == 1000
    assert selected["candidates"][0]["reserved_usd"] == pytest.approx(0.11)


@pytest.mark.parametrize("meta", [{"min_quality": 1.0}, {"deadline_ms": 0.01}])
def test_unattainable_quality_and_deadline_reject(meta):
    with pytest.raises(ValueError, match="No feasible"):
        choose([model()], req(metadata=meta), {}, [])


def test_stage_allocation_and_emergency_reserve():
    for mode in ("equal", "static", "dynamic", "utility"):
        opts = {
            "stage": "verify",
            "workflow_stages_remaining": ["verify", "write", "critique"],
            "allocation": mode,
        }
        cap = stage_allowance(300, opts, 0.7, [])
        assert 0 < cap < 285
        assert stage_allowance(300, {**opts, "workflow_stages_remaining": 1}, 0.7, []) == 300
    assert stage_allowance(300, {**opts, "allocation": "equal"}, 0.7, []) == 95
    assert stage_allowance(600, {**opts, "allocation": "utility"}, 0.7, []) > cap
