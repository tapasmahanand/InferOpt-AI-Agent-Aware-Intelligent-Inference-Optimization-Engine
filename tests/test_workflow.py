import asyncio
import json

import pytest

from inferopt.engine import Engine
from inferopt.workflow import DEFAULT_QUERY, run_workflow, valid_report, verified_quotes


def test_all_six_stages_flow_through_gateway_and_quote_real_sources():
    async def run():
        engine = Engine(mode="mock", db_path=":memory:", redis_url="")
        try:
            result = await run_workflow(engine.complete, DEFAULT_QUERY, budget={"output_tokens": 850})
            assert result["success"], result["failure"]
            assert [r["stage"] for r in result["stages"]] == [
                "decompose",
                "retrieve",
                "rank",
                "verify",
                "write",
                "critique",
            ]
            assert valid_report(result["report"], result["verified_quotes"])
            assert "[BUD]" in result["report"] and "[SLO]" in result["report"]
            assert 0 < result["usage"]["completion_tokens"] <= 850
            assert len(engine.ledger.history("local")) == 6
        finally:
            await engine.close()

    asyncio.run(run())


def test_made_up_source_or_quote_fails_verification():
    docs = [{"id": "A", "text": "Available tomorrow. Return Friday."}]
    with pytest.raises(ValueError, match="match"):
        verified_quotes(json.dumps([{"id": "A", "quote": "Available today."}]), docs)
    assert not valid_report("An invented claim. [A]", [{"id": "A", "quote": "Available tomorrow."}])


def test_failure_returns_incomplete_stage_and_no_fabricated_report():
    async def invalid(request):
        return {"choices": [{"message": {"content": "not-json"}}], "model": "invalid"}

    result = asyncio.run(run_workflow(invalid, DEFAULT_QUERY))
    assert result["failure"]["stage"] == "decompose"
    assert not result["success"] and not result["report"]
