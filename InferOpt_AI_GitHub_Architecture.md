# InferOpt AI — GitHub repository blueprint

This master document contains the target repository architecture and ready-to-commit documentation. Based on the supplied project specification. All implementation and benchmark claims remain pending.

## File: `docs/architecture.md`

# Repository and system architecture

Status: proposed target layout, not an inventory of implemented files.

## Repository tree

```text
InferOpt-AI/
├── README.md
├── AGENTS.md
├── CONTRIBUTING.md
├── SECURITY.md
├── .env.example
├── .gitignore
├── pyproject.toml
├── uv.lock
├── Makefile
├── compose.yaml
├── .github/workflows/
│   ├── ci.yml
│   └── evaluation.yml
├── configs/
│   ├── models.yaml
│   ├── routing.yaml
│   ├── budgets.yaml
│   ├── cache.yaml
│   └── slo.yaml
├── src/inferopt/
│   ├── __init__.py
│   ├── app.py
│   ├── settings.py
│   ├── contracts/
│   │   ├── requests.py
│   │   ├── decisions.py
│   │   └── usage.py
│   ├── gateway/
│   │   ├── routes.py
│   │   ├── middleware.py
│   │   ├── streaming.py
│   │   └── workflow_context.py
│   ├── providers/
│   │   ├── base.py
│   │   ├── registry.py
│   │   ├── openrouter.py
│   │   ├── mock.py
│   │   └── local_mlx.py
│   ├── intelligence/
│   │   ├── features.py
│   │   ├── complexity.py
│   │   ├── quality.py
│   │   ├── latency.py
│   │   ├── calibration.py
│   │   ├── reasoning.py
│   │   └── cost.py
│   ├── caching/
│   │   ├── controller.py
│   │   ├── exact.py
│   │   ├── semantic.py
│   │   ├── embeddings.py
│   │   ├── eligibility.py
│   │   └── invalidation.py
│   ├── budget/
│   │   ├── ledger.py
│   │   ├── allocator.py
│   │   ├── reservations.py
│   │   └── reconciliation.py
│   ├── optimization/
│   │   ├── candidates.py
│   │   ├── constraints.py
│   │   ├── pareto.py
│   │   ├── baselines.py
│   │   └── policy.py
│   ├── execution/
│   │   ├── manager.py
│   │   ├── admission.py
│   │   ├── queue.py
│   │   ├── resilience.py
│   │   └── validation.py
│   ├── storage/
│   │   ├── postgres.py
│   │   └── redis.py
│   └── observability/
│       ├── metrics.py
│       ├── tracing.py
│       └── logging.py
├── migrations/
├── agents/
│   ├── README.md
│   ├── research/
│   │   ├── graph.py
│   │   ├── nodes.py
│   │   └── corpus/
│   └── integrations/langgraph_adapter.py
├── ml_training/
│   ├── README.md
│   ├── collect.py
│   ├── split.py
│   ├── train_quality.py
│   ├── train_latency.py
│   ├── evaluate.py
│   └── promote.py
├── evaluation/
│   ├── README.md
│   ├── datasets/
│   ├── validators/
│   ├── judges/
│   └── regression.py
├── benchmarks/
│   ├── README.md
│   ├── scenarios/
│   ├── replay.py
│   ├── run.py
│   └── report.py
├── experiments/local_inference/
│   ├── README.md
│   ├── quantization.py
│   └── prompt_cache.py
├── dashboard/
│   ├── README.md
│   ├── package.json
│   ├── package-lock.json
│   └── src/
├── deployment/
│   ├── Dockerfile
│   ├── prometheus.yml
│   └── grafana/
├── scripts/
│   ├── bootstrap.sh
│   └── smoke_test.sh
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── contract/
│   ├── security/
│   ├── fault_injection/
│   └── fixtures/
└── docs/
    ├── architecture.md
    ├── api.md
    ├── benchmarking.md
    ├── benchmark_report.md
    ├── cost_analysis.md
    ├── failure_modes.md
    ├── roadmap.md
    └── adr/
        ├── 0001-modular-monolith.md
        ├── 0002-free-only-provider-policy.md
        └── 0003-atomic-budget-ledger.md
```

Every Python package should contain `__init__.py` as needed. Keep generated models, raw traces, private corpora and credentials out of Git; publish sanitized aggregate results and dataset manifests instead.

## System and workflow

```mermaid
flowchart TB
    Client["Agent clients / React dashboard"] --> API["FastAPI gateway"]
    subgraph Mac["Local Mac — modular Python application"]
      API --> Context["Workflow context + admission"]
      Context --> Cache["Adaptive cache controller"]
      Cache <--> Redis[("Redis: response + embedding caches")]
      Cache --> Embed["Local embedding service"]
      Cache --> Profile["Feature extraction on miss"]
      Profile --> Pred["Quality / latency / token predictors"]
      Registry["Model capability + price registry"] --> Pred
      Pred --> Opt["Constrained Pareto policy"]
      Ledger["Budget allocator + atomic ledger"] <--> Opt
      Ledger <--> PG[("PostgreSQL")]
      Opt --> Exec["Async execution + resilience"]
      Exec --> Validate["Validation + reconciliation"]
      Validate --> Ledger
      Validate --> Cache
      Obs["OpenTelemetry / Prometheus / MLflow"]
      API -. traces .-> Obs
      Exec -. metrics .-> Obs
      Validate -. outcomes .-> Obs
    end
    Exec --> OR["OpenRouter: verified free models"]
    Exec --> Local["Optional native MLX / Ollama"]
    Exec --> Mock["Deterministic mock backend"]
    OR --> Validate
    Local --> Validate
    Mock --> Validate
    Validate --> Client
    Cache -->|Eligible hit| Client
    Obs --> Dash["Grafana / evaluation reports"]
```

```mermaid
flowchart TD
    A["Authenticate, validate, resolve run and deadline"] --> B{"Cache eligible?"}
    B -->|Yes| C{"Exact hit?"}
    C -->|Yes| R["Return eligible cached response"]
    C -->|No| D["Get cached embedding or compute once"]
    D --> E{"Semantic match AND equivalence valid?"}
    E -->|Yes| R
    E -->|No| F["Extract features and filter supported free candidates"]
    B -->|No| F
    F --> G["Predict quality, latency risk and tokens"]
    G --> H["Select feasible Pareto candidate"]
    H --> I{"Candidate exists and atomic reservation succeeds?"}
    I -->|No| J["Explicit constraint / budget error"]
    I -->|Yes| K["Dispatch within deadline"]
    K --> L["Record usage and reconcile attempt"]
    L --> M{"Validation passed?"}
    M -->|Yes| N["Admit safe response to cache; return"]
    M -->|No| O{"Retry or escalation allowed within remaining budget?"}
    O -->|Yes| F
    O -->|No| P["Return explicit failure or policy-approved degraded result"]
    R --> T["Record cache hit and workflow outcome"]
    N --> T
    J --> T
    P --> T
```

```mermaid
flowchart LR
    A["Research question"] --> B["Decompose"]
    B --> C["Retrieve from local corpus"]
    C --> D["Rank evidence"]
    D --> E["Verify evidence"]
    E --> F["Write report"]
    F --> G["Critic / refinement"]
    G -->|Bounded retry| F
    G -->|Accepted| H["Evidence-backed report"]
    B -. inference .-> I["InferOpt gateway"]
    D -. inference .-> I
    E -. inference .-> I
    F -. inference .-> I
    G -. inference .-> I
    I <--> J["Shared run budget and deadline"]
```

## Module boundaries

- `contracts`: shared typed request, decision and usage models; no infrastructure dependencies.
- `gateway`: HTTP/SSE boundary, authentication and workflow identity; delegates to orchestration in `execution`.
- `providers`: capability discovery, normalized usage and provider adapters; mock backend is deterministic.
- `intelligence`: features, quality and latency estimation, reasoning and cost estimation; no provider dispatch.
- `caching`: safe reuse and shared embeddings, tenant-aware keys and invalidation.
- `budget`: authoritative PostgreSQL transaction ledger, idempotent attempts, stage allocation. Redis is not a second authoritative ledger.
- `optimization`: pure candidate filtering/scoring; returns a decision, not side effects.
- `execution`: coordinates cache, prediction, optimization, reservations, provider calls, validation and reconciliation.
- `storage` and `observability`: infrastructure adapters; avoid circular dependencies.
- `ml_training`, `evaluation`, `benchmarks`: offline pipelines, separate from request serving.
- `agents`: reference workflow and integration adapter; gateway must not depend on agents.

## Decision contract

A candidate combines model, provider (if selectable), supported reasoning controls and token cap. Filter on capability, price policy, context fit, remaining budget and deadline; rank nondominated candidates by expected resource use subject to minimum quality and calibrated deadline probability. If none is feasible, return an explicit constraint error. Store policy version, prediction uncertainty, reason codes and rejected candidates in a redacted decision trace.

## Data and state

PostgreSQL stores workflow runs, stage budgets, attempt reservations, usage events, decisions and model registry snapshots. Use integer token counts and fixed-point monetary amounts; unique attempt IDs prevent double reconciliation. Unknown provider usage remains pending, never assumed zero. Reserve conservative upper bounds including prompt and completion limits; only promise hard limits where the provider actually supports them. Tool-call budget enforcement requires the agent adapter to participate.

Redis stores versioned exact response keys, embedding vectors and semantic index entries with tenant, permission, model policy, context and freshness metadata. Similarity is insufficient for equivalence. Cache bypass on outage is allowed; budget ledger failure must fail closed for new paid/resource-consuming attempts.

## ML lifecycle

Collect genuine model outcomes and timing measurements; split by task family or workflow and time to avoid leakage. Compare heuristics, logistic regression/random forest and gradient boosting for quality; historical percentile/EWMA and quantile regression for latency. Evaluate calibration, drift and end-to-end impact before promotion. Use pre-dispatch features only; unknown provider identity is represented explicitly. Fall back to versioned heuristics on missing or stale predictors.

## Deployment

One application process initially, local PostgreSQL and Redis via Compose; optional monitoring profile and native Mac inference outside Docker. Keep GPU-specific functionality behind optional adapters. No Kubernetes, Terraform, distributed KV-cache index or replica scheduler in current scope.



---

## File: `README.md`

# InferOpt AI

**Agent-Aware Intelligent Inference Optimization Engine**

> Intelligent model selection, adaptive reasoning and resource optimization for agentic AI systems.

**Status:** Architecture proposal / pre-implementation documentation. No benchmark results or completed capabilities are claimed.

## What it is

InferOpt is a planned OpenAI-compatible inference gateway that optimizes both individual model calls and entire agent workflows. It selects a model, supported reasoning configuration, cache policy and execution strategy using predicted task quality, latency risk, token consumption and remaining workflow budget.

## Objective, problem and intended impact

| Problem | Proposed solution | Intended impact |
|---|---|---|
| Strong models used indiscriminately | Learned model routing and bounded escalation | Fewer unnecessary strong-model calls |
| Repeated requests and vectorization | Exact, semantic and embedding caches | Less redundant work |
| Agents exhaust resources before finishing | Shared workflow budget ledger and adaptive allocation | More predictable task completion |
| Variable provider latency | Calibrated API-level SLO risk prediction | Fewer deadline misses |
| Conflicting quality, latency and resource goals | Constrained Pareto selection | Explainable trade-offs |
| Provider failures and rate limits | Admission, bounded retries and circuit breakers | More resilient execution |

The goal is to demonstrate measurable improvements against strong baselines, not simply wrap an LLM API. With exclusively free models, monetary API savings cannot be claimed; report actual billed cost separately from shadow-priced estimates.

## Architecture

```mermaid
flowchart TB
    Client["Agent clients / React dashboard"] --> API["FastAPI gateway"]
    subgraph Mac["Local Mac — modular Python application"]
      API --> Context["Workflow context + admission"]
      Context --> Cache["Adaptive cache controller"]
      Cache <--> Redis[("Redis: response + embedding caches")]
      Cache --> Embed["Local embedding service"]
      Cache --> Profile["Feature extraction on miss"]
      Profile --> Pred["Quality / latency / token predictors"]
      Registry["Model capability + price registry"] --> Pred
      Pred --> Opt["Constrained Pareto policy"]
      Ledger["Budget allocator + atomic ledger"] <--> Opt
      Ledger <--> PG[("PostgreSQL")]
      Opt --> Exec["Async execution + resilience"]
      Exec --> Validate["Validation + reconciliation"]
      Validate --> Ledger
      Validate --> Cache
      Obs["OpenTelemetry / Prometheus / MLflow"]
      API -. traces .-> Obs
      Exec -. metrics .-> Obs
      Validate -. outcomes .-> Obs
    end
    Exec --> OR["OpenRouter: verified free models"]
    Exec --> Local["Optional native MLX / Ollama"]
    Exec --> Mock["Deterministic mock backend"]
    OR --> Validate
    Local --> Validate
    Mock --> Validate
    Validate --> Client
    Cache -->|Eligible hit| Client
    Obs --> Dash["Grafana / evaluation reports"]
```

## Request workflow

```mermaid
flowchart TD
    A["Authenticate, validate, resolve run and deadline"] --> B{"Cache eligible?"}
    B -->|Yes| C{"Exact hit?"}
    C -->|Yes| R["Return eligible cached response"]
    C -->|No| D["Get cached embedding or compute once"]
    D --> E{"Semantic match AND equivalence valid?"}
    E -->|Yes| R
    E -->|No| F["Extract features and filter supported free candidates"]
    B -->|No| F
    F --> G["Predict quality, latency risk and tokens"]
    G --> H["Select feasible Pareto candidate"]
    H --> I{"Candidate exists and atomic reservation succeeds?"}
    I -->|No| J["Explicit constraint / budget error"]
    I -->|Yes| K["Dispatch within deadline"]
    K --> L["Record usage and reconcile attempt"]
    L --> M{"Validation passed?"}
    M -->|Yes| N["Admit safe response to cache; return"]
    M -->|No| O{"Retry or escalation allowed within remaining budget?"}
    O -->|Yes| F
    O -->|No| P["Return explicit failure or policy-approved degraded result"]
    R --> T["Record cache hit and workflow outcome"]
    N --> T
    J --> T
    P --> T
```

Budget reservations happen before each billable or resource-consuming attempt; reconcile each attempt before escalation. Cache hits do not bypass authentication, deadlines or applicable local resource accounting. For streaming, choose policy before emitting tokens; buffer responses that require validation before release.

## Reference agent workflow

```mermaid
flowchart LR
    A["Research question"] --> B["Decompose"]
    B --> C["Retrieve from local corpus"]
    C --> D["Rank evidence"]
    D --> E["Verify evidence"]
    E --> F["Write report"]
    F --> G["Critic / refinement"]
    G -->|Bounded retry| F
    G -->|Accepted| H["Evidence-backed report"]
    B -. inference .-> I["InferOpt gateway"]
    D -. inference .-> I
    E -. inference .-> I
    F -. inference .-> I
    G -. inference .-> I
    I <--> J["Shared run budget and deadline"]
```

The reference research agent uses a local corpus; no search API key is required. Compare identical tasks with baseline and optimized policies.

## Engineering scope

| Module | Responsibility |
|---|---|
| Gateway | OpenAI-compatible chat, streaming, authentication and metadata |
| Model intelligence | Learned quality prediction, calibration and escalation |
| Caching | Exact response, semantic response, shared embedding reuse |
| Budget | Atomic reservations, reconciliation, stage-aware allocation |
| Latency | API-level TTFT, TPOT, end-to-end and deadline-risk prediction |
| Reasoning | Model-supported adaptive reasoning budgets |
| Optimization | Feasibility filtering, Pareto frontier, decision explanations |
| Execution | Async queues, admission, retries, provider fallback |
| Evaluation | Held-out quality tests, replay, observability, regression gates |
| Optional local inference | Apple Silicon prompt cache and quantization experiments |

No distributed GPU serving, GPU autoscaling, vLLM/SGLang deployment, or prefill/decode disaggregation is required. OpenRouter is a hosted dependency; the control plane runs locally.

## Technology stack

Python, FastAPI, HTTPX, asyncio, Redis/RedisVL, PostgreSQL, scikit-learn, XGBoost, LightGBM, NumPy/SciPy, optional pymoo, MLflow, OpenTelemetry, Prometheus, Grafana, Pytest, React/TypeScript, Docker Compose, GitHub Actions. Optional native MLX-LM or Ollama.

## Quick start (planned command contract)

Prerequisites: Apple Silicon Mac, Git, Docker with Compose, Python environment tooling (`uv` proposed), Node.js for dashboard. Codex must implement and verify these commands before marking them working.

```bash
cp .env.example .env
# Set OPENROUTER_API_KEY in .env; never commit it.
make setup
make up
make test
make discover-models
make run
```

Default to mock mode for tests and offline demonstrations. Live mode must allow only verified zero-price model/provider combinations; do not silently fall back to paid models. Model IDs from the specification are preferred candidates, not guaranteed available. No additional external API credential is required. Local services may use generated development credentials.

## Evaluation and impact

| Metric | Proposed objective | Measured result |
|---|---|---|
| Total tokens | 30–50% reduction | Not measured |
| Strong-model calls | 40–60% reduction | Not measured |
| P95 latency | 15–30% reduction | Not measured |
| Quality retention | ≥98% of baseline | Not measured |
| Semantic cache precision | ≥99% of eligible hits | Not measured |
| Hard budget violations | Zero in supported tests | Not measured |
| Actual billed cost | Report provider usage | Not measured |

Run paired held-out workloads, report failures and rejects, distinguish cold/warm caches and live/replay/mock data. Report cost per successful task, quality-adjusted goodput and predictor calibration alongside latency. See [benchmark methodology](docs/benchmarking.md).

## Documentation

- [Architecture](docs/architecture.md)
- [API contract](docs/api.md)
- [Benchmark methodology](docs/benchmarking.md)
- [Benchmark results](docs/benchmark_report.md)
- [Cost accounting](docs/cost_analysis.md)
- [Failure modes](docs/failure_modes.md)
- [Roadmap](docs/roadmap.md)
- [Security](SECURITY.md)
- [Contributor guide](CONTRIBUTING.md)
- [Codex instructions](AGENTS.md)

## References

- [RouteLLM](https://github.com/lm-sys/RouteLLM)
- [FrugalGPT](https://arxiv.org/abs/2305.05176)
- [AgentOpt](https://github.com/AgentOptimizer/agentopt)
- [ToolOrchestra](https://github.com/NVlabs/ToolOrchestra)
- [RedisVL](https://github.com/redis/redis-vl-python)
- [MLX-LM](https://github.com/ml-explore/mlx-lm)
- [OpenRouter documentation](https://openrouter.ai/docs)

Reference links are carried forward from the supplied specification; verify versions, licenses and API behavior during implementation.

## Limitations and future work

Remote GPU state is not observable; forecasts are API-level and probabilistic. Free model availability and quotas vary. Learned policies require real labeled data and fall back to heuristics until validated. Local inference depends on available memory. Distributed serving is deferred to future AgentOS integration through provider and policy interfaces.



---

## File: `AGENTS.md`

# Codex implementation instructions

Read README.md, docs/architecture.md and docs/roadmap.md before coding. Treat the supplied project specification as the feature source of truth. Build a modular monolith, not distributed GPU infrastructure. Default to deterministic mock tests and free-only live calls. Require only OPENROUTER_API_KEY externally; never expose secrets or commit .env. Implement proposed Makefile commands and verify on the actual machine. Keep API capability checks, atomic budget accounting, cache isolation and honest benchmark reporting mandatory. Do not invent performance metrics. Use heuristic fallbacks until genuine data supports trained models. Update docs and tests with each phase. Do not push remotely without explicit instruction.



---

## File: `CONTRIBUTING.md`

# Contributing

Create a branch, implement a scoped change, add tests and update relevant documentation. Run formatting, linting, typing and offline tests through the proposed Makefile. Use deterministic mock fixtures in CI. Live benchmarks require explicit opt-in and quota limits. Include architecture decision records for consequential changes. Verify dependency licenses and do not commit raw private prompts, model weights or secrets.



---

## File: `SECURITY.md`

# Security

Use server-side secrets, local-only default binding, authenticated workflow ownership, request size limits, tenant-aware caches, redacted telemetry and least-privilege database credentials. Treat model output as untrusted. Never replay transactional tool actions from response caches. Reject unverified paid fallback. Report vulnerabilities privately to the repository owner; configure a reporting channel before public release. This is a planned security posture, not a completed audit.



---

## File: `agents/README.md`

# Agents

Reference LangGraph research workload: decomposition, local corpus retrieval, ranking, verification, writing and bounded critique. Pass run/stage metadata and route all LLM calls through InferOpt. Compare baseline and optimized modes.


---

## File: `benchmarks/README.md`

# Benchmarks

Run paired experiments described in ../docs/benchmarking.md. Save sanitized traces and manifests. Export aggregate reports; no fabricated results. Replay is not live performance evidence.


---

## File: `dashboard/README.md`

# Dashboard

Planned React/TypeScript UI: playground, decision trace, budgets, cache analytics, Pareto plot, prediction vs actual latency, SLO, provider health and benchmarks. Label synthetic data explicitly; do not expose credentials.


---

## File: `docs/adr/0001-modular-monolith.md`

# ADR 0001 — Modular monolith
Proposed: one Python application with explicit interfaces, local services and optional native inference. Avoid distributed serving to reduce expense and operational complexity.


---

## File: `docs/adr/0002-free-only-provider-policy.md`

# ADR 0002 — Free-only default
Proposed: discover and verify model/provider pricing and capabilities, fail closed if uncertain, require explicit opt-in for paid execution.


---

## File: `docs/adr/0003-atomic-budget-ledger.md`

# ADR 0003 — Authoritative budget ledger
Proposed: PostgreSQL transactional reservations and idempotent reconciliation. Redis is a cache, not independent accounting truth. Unknown usage stays pending.


---

## File: `docs/api.md`

# Proposed API contract

| Endpoint | Purpose |
|---|---|
| POST /v1/chat/completions | OpenAI-style inference, streaming or non-streaming |
| GET /v1/models | Available, policy-approved model catalog |
| POST /v1/workflows | Create run with budget, deadline, quality target |
| GET /v1/workflows/{run_id} | Remaining, reserved and committed usage |
| GET /v1/decisions/{request_id} | Authorized redacted decision trace |
| GET /healthz | Process health |
| GET /readyz | Required dependency readiness |
| GET /metrics | Protected operational metrics |

Proposed workflow metadata: run ID, stage ID, request/attempt ID, deadline, priority and minimum quality. Pass via validated headers or documented extension; do not forward arbitrary metadata upstream. Verify ownership server-side. Use structured errors for rate limits, provider outages, exhausted budget and infeasible constraints. Streaming and tool-call support must be capability-tested; do not claim full OpenAI API compatibility beyond implemented endpoints.



---

## File: `docs/benchmark_report.md`

# Benchmark report — pending execution

No measurements yet. For each experiment record: date, commit SHA, dataset hash, model/provider versions, hardware, policy config, sample size, cache state, baseline, treatment, effect size, uncertainty, failures and limitations. Publish sanitized aggregate data and reproducibility commands. Do not replace missing metrics with target values.



---

## File: `docs/benchmarking.md`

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



---

## File: `docs/cost_analysis.md`

# Cost accounting

Actual billed cost comes from provider usage records; unknown is not zero. Shadow cost applies a dated equivalent paid-model price schedule to measured usage and is not actual savings. Track input/output/reasoning usage without double-counting provider totals. Free-only runs optimize tokens, calls, latency and quality; percentage monetary reduction is undefined when baseline billed cost is zero. Local inference energy and hardware are separate from API charges. Default paid usage disabled; reject unavailable or unverifiable pricing.



---

## File: `docs/failure_modes.md`

# Failure modes and required tests

| Failure | Expected behavior |
|---|---|
| Redis unavailable | Safe cache bypass |
| PostgreSQL unavailable | Fail closed for new budgeted attempts |
| Concurrent reservations | Transactionally enforce bounds |
| Duplicate usage event | Idempotent reconciliation |
| Missing usage / timeout | Keep conservative pending reservation, reconcile later |
| Provider 429 / 5xx | Deadline-aware bounded retry, approved fallback only |
| Provider free model removed | Refresh registry; explicit unavailable error |
| Stale ML predictor | Heuristic fallback |
| Semantic near-match with different numbers | Reject cached answer |
| Client disconnect | Cancel where supported; reconcile incurred usage |
| Invalid output | Bounded escalation before streaming commitment or explicit failure |
| Queue saturation | Backpressure, rejection and fairness |
| No feasible candidate | Explicit constraint failure |

Fault injection must cover mock providers, cache and database failure; no live API key required in CI.



---

## File: `docs/roadmap.md`

# Implementation roadmap

1. Foundation: typed contracts, registry, mock and OpenRouter adapters, gateway, telemetry. Gate: offline smoke and contract tests.
2. Caching: exact, semantic and embedding caches; eligibility and isolation. Gate: correctness and leakage tests.
3. Model intelligence: real labeled collection, heuristic baseline, quality prediction and calibration. Gate: held-out comparison; no promotion without evidence.
4. Budget and latency: atomic ledger, adaptive allocation, reasoning controls and quantile predictor. Gate: concurrency and calibration tests.
5. Optimization: Pareto selection, explainable decisions, bounded async execution; optional native MLX. Gate: feasibility and failure tests.
6. Evaluation and release: reference agent, replay, benchmarks, dashboard, documentation and security. Gate: reproducible reports and verified setup.

Codex should inspect actual Mac memory and toolchain, implement incrementally and update the README status only after tests pass.



---

## File: `evaluation/README.md`

# Evaluation

Use versioned golden datasets, deterministic validators and calibrated judges where needed. Keep evaluation labels out of training test splits. Report all offered tasks and separate mock from live.


---

## File: `experiments/local_inference/README.md`

# Local Inference

Optional native Apple Silicon MLX-LM/Ollama experiments. Check memory before downloading models. Compare precision, warm/cold prompt cache, context length and concurrency; do not claim CUDA or distributed GPU results.


---

## File: `ml_training/README.md`

# Ml Training

Collect real labeled outcomes and pre-dispatch telemetry; split by task family and time. Train and calibrate quality and quantile latency models; track artifacts in MLflow; promote only after held-out evaluation. Default to heuristics until ready.
