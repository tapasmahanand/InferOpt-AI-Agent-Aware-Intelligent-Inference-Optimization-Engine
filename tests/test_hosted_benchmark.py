from inferopt.hosted_benchmark import summarize


def test_summary_includes_failed_requests_and_does_not_infer_missing_usage():
    rows = [
        {
            "policy": "pareto",
            "reported_tokens": 24,
            "correct": True,
            "usage_complete": True,
            "attempts": [{}],
            "error": None,
        },
        {
            "policy": "pareto",
            "reported_tokens": 0,
            "correct": False,
            "usage_complete": False,
            "attempts": [{}],
            "error": "deadline_exceeded",
        },
        {
            "policy": "strongest",
            "reported_tokens": 0,
            "correct": False,
            "usage_complete": True,
            "attempts": [{}],
            "error": "provider_http_429",
        },
    ]
    result = summarize(rows)
    assert result["pareto"]["offered"] == 2
    assert result["pareto"]["correct"] == 1
    assert result["pareto"]["tokens_per_success"] is None
    assert result["strongest"]["rate_limited_requests"] == 1


def test_benchmark_writes_complete_report_after_closing_engines(monkeypatch, tmp_path):
    import asyncio
    import json

    from inferopt import hosted_benchmark
    from inferopt.engine import Engine

    def mock_engine(_mode, *args, **kwargs):
        return Engine("mock", *args, **kwargs)

    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setattr(hosted_benchmark, "Engine", mock_engine)
    path = tmp_path / "report.json"
    asyncio.run(hosted_benchmark.compare(2, path))
    report = json.loads(path.read_text())
    assert len(report["runs"]) == 4
    for policy in hosted_benchmark.POLICIES:
        assert report["summary"][policy]["offered"] == 2
