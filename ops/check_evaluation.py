"""Protect deterministic workflow, budget and cache invariants in CI."""

import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
assert report["source"] == "mock"
assert report["predictor"]["held_out_rows"] > 0
assert all(run["budget_overruns"] == 0 for policy in report["workflows"] for run in policy["runs"])
assert all(
    run["completed"]
    for policy in report["workflows"]
    if policy["policy"] == "utility"
    for run in policy["runs"]
)
cache = next(record for record in report["cache_ablation"] if record["enabled"])
assert cache["hit_precision"] == 1 and cache["cache_types"]["semantic"] > 0
