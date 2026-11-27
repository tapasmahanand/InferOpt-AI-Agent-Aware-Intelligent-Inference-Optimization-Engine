import asyncio
import json

import pytest

from inferopt.evaluation import collect, dataset_manifest, main, parser, read_rows, replay, validate
from inferopt.workflow import DATA


def test_validators_check_labels_fields_and_required_facts():
    assert validate({"validator": "exact", "gold": "42"}, "42")
    assert not validate({"validator": "exact", "gold": "42"}, "142")
    assert validate({"validator": "json", "gold": {"n": 2}}, '{"n": 2}')
    assert not validate({"validator": "json", "gold": {"n": 2}}, '{"n": "2"}')
    assert not validate(
        {"validator": "facts", "gold": ["friday", "shipping"]}, "Shipping starts Monday."
    )


def test_training_and_matched_replay_cli_with_digest(tmp_path):
    tasks = read_rows(DATA / "golden.jsonl")[::2]
    rows = asyncio.run(collect("mock", tasks, ["mock/small"]))
    p = tmp_path / "obs.jsonl"
    p.write_text("".join(json.dumps(row) + "\n" for row in rows))
    model, report = tmp_path / "model.json", tmp_path / "report.json"
    shared = ["--artifact", str(model), "--observations", str(p)]
    asyncio.run(main(parser().parse_args(["train", *shared])))
    asyncio.run(main(parser().parse_args(["replay", *shared, "--output", str(report)])))
    results = json.loads(report.read_text())
    assert results["source"] == "mock"
    assert len(results["policies"]) >= 7
    assert all(r["tasks"] == len(results["families"]["test"]) for r in results["policies"])
    rows[0]["success"] = int(not rows[0]["success"])
    assert dataset_manifest(rows) != results["dataset_digest"]
    mismatch = [{**task, "gold": "changed"} for task in tasks]
    with pytest.raises(ValueError, match="same task"):
        replay(model, rows, mismatch)
