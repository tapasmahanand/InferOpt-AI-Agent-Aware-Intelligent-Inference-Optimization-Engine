# Benchmark methodology

Use frozen tasks for classification, extraction, summarization, math, coding, multi-hop QA and local-corpus research. Separate training, calibration and test splits by task/workflow family and time. Record dataset versions, model IDs, provider, policy version, seed when supported, hardware, concurrency and cache state. Randomize/interleave live baseline and optimized trials to reduce provider time bias.

| ID | Baseline | Treatment |
|---|---|---|
| E1 | Strong model only | Learned routing |
| E2 | Static per-stage models | Workflow-aware routing |
| E3 | Fixed reasoning | Adaptive reasoning |
| E4 | No cross-request cache | Exact then semantic and embedding ablations |
| E5 | Equal allocation | Utility-based workflow budgeting |
| E6 | Historical percentile / EWMA | ML latency risk prediction |
| E7 | Cheapest feasible / weighted policy | Constrained Pareto policy |
| E8 | Per-request optimization | Joint workflow optimization |
| E9 | Local unquantized | Local quantized (optional) |
| E10 | Cold local prefix | Warm local prefix (optional) |

Report task success on all offered tasks, quality retention, tokens per successful task including retries, model calls, actual billed cost, shadow cost, TTFT, TPOT where observable, P50/P95/P99, SLO goodput, cache precision, rejection rate, budget violations and routing overhead. TTFT is measured from request start to first generated content; distinguish gateway and upstream timing. TPOT uses subsequent generated tokens when timestamps and counts permit; otherwise label unavailable. Report sample sizes, repeated trials and confidence intervals where feasible. Do not drop failed/rejected tasks to inflate results. Compare prediction calibration and interval coverage, not only MAE/MAPE. Separate mock, replay, live API and local hardware results.

