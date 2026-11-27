import asyncio
import json

import pytest

from inferopt import learning
from inferopt.evaluation import BUDGET, collect, read_rows, request_for
from inferopt.optimization import choose
from inferopt.workflow import DATA


@pytest.fixture(scope="module")
def observations():
    return asyncio.run(collect("mock", read_rows(DATA / "golden.jsonl")[::2], ["mock/small"]))


@pytest.fixture(scope="module")
def trained(observations):
    return learning.train(observations, "mock")


def test_partitions_and_predictions_do_not_cross_providers(observations, trained):
    artifact, split = trained
    groups = [set(artifact["families"][k]) for k in ("train", "calibration", "test")]
    assert all(not a.intersection(b) for i, a in enumerate(groups) for b in groups[i + 1 :])
    row = split["test"][0]
    p = learning.predict(artifact, row["config"], row["features"], 60000)
    assert p["prediction_source"].startswith("learned:mock:")
    assert 0 <= p["quality"] <= 1
    assert p["latency_p90_ms"] >= p["latency_ms"] >= 0
    assert (
        learning.predict(artifact, {**row["config"], "provider": "openrouter"}, row["features"], 1000)
        is None
    )
    assert (
        learning.predict(artifact, {**row["config"], "version": "new"}, row["features"], 1000) is None
    )
    assert learning.predict(artifact, row["config"], row["features"], 1000, "other-encoder") is None
    with pytest.raises(ValueError, match="source"):
        learning.train(observations, "openrouter")
    with pytest.raises(ValueError, match="multiple families"):
        learning.train([*observations, {**observations[0], "family": "other"}], "mock")


def test_drift_and_unavailable_artifacts_degrade_deterministically(tmp_path, monkeypatch, trained):
    artifact, split = trained
    path = tmp_path / "predictor.json"
    path.write_text(json.dumps(artifact))
    monkeypatch.setenv("INFEROPT_PREDICTOR_PATH", str(path))
    m = split["test"][0]["config"]
    request = request_for(read_rows(DATA / "golden.jsonl")[0])
    assert choose([m], request, BUDGET, [])["prediction_source"].startswith("learned:")
    history = [{"model": m["id"], "status": "ok", "latency_ms": 5000.0}] * 8
    result = choose([m], request, BUDGET, history)
    assert result["prediction_source"] == "ewma_drift_fallback"
    assert result["predicted_ms"] == pytest.approx(5000)
    path.write_text('{"version":1,"models":{"oops":false}}')
    assert choose([m], request, BUDGET, [])["prediction_source"] == "heuristic"
