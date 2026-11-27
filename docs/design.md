# InferOpt architecture and implementation plan

A single asynchronous Python gateway owns the request lifecycle. React uses the same gateway as agent applications. The first deployment target is a single Apple Silicon host. SQLite WAL is the default durable, transactional store. Redis Stack and a local BGE encoder are optional accelerators. OpenRouter is the primary hosted adapter. A credential-free deterministic provider supports development, CI and fault injection.

```mermaid
flowchart LR
  Client --> Gateway[Authentication and admission]
  Gateway --> Cache{Isolated response cache}
  Cache -->|valid hit| Client
  Cache -->|miss| Profile[Embedding and workload profile]
  Profile --> Candidates[Quality and API latency estimates]
  Candidates --> Frontier[Constrained Pareto selection]
  Ledger[(Workflow and agent ledger)] --> Frontier
  Frontier --> Reserve[Atomic reservation]
  Reserve --> Dispatch[Deadline-aware provider execution]
  Dispatch --> Validate[Usage reconciliation and validation]
  Validate -->|bounded escalation| Frontier
  Validate -->|valid result| Client
  Validate --> Storage[(Redacted request traces)]
  Storage --> Dashboard
  Storage --> Evaluation
```

## Boundaries

- `inferopt/providers.py` owns model discovery, pricing checks, wire compatibility and normalized provider events.
- `inferopt/engine.py`, `ledger.py`, and `cache.py` own online orchestration, hard resource constraints, cache isolation, and telemetry.
- `inferopt/optimization.py` and `learning.py` own feature extraction, candidate generation, predictors, fallback estimates, uncertainty and decisions.
- `inferopt/evaluation.py`, `workflow.py`, and `datasets/` own independent outcome labels, replay, a local evidence corpus and a six-stage demonstration.
- `inferopt/app.py` owns the HTTP contract. `dashboard/` contains the React/TypeScript client. `ops/` and CI own repeatable deployment and verification.

## Implementation sequence and acceptance

1. Foundation. Verify discovery, free-only dispatch, normalized completions and structured errors using HTTP fixtures.
2. Cache. Verify canonical matching, permission isolation, bypasses, equivalence checks, expiry and a functioning fallback when Redis is unavailable.
3. Model intelligence. Verify feature generation and that mock observations cannot train hosted predictors. Split by task family before model selection and scoring.
4. Budget and SLO. Race reservations against a small hard limit. Check idempotent settlement and retained liabilities after ambiguous failures. Estimate API-visible timing and expose the origin of predictions.
5. Joint optimization. Verify dominance, hard feasibility, stage allocation, reasoning parameter support, escalation limits and cancellation. Log candidate estimates and the winning policy.
6. Integration. Run a six-stage workflow, reproduce baseline comparisons, exercise the dashboard through the gateway, build release assets, and record observed outcomes with provenance.

## Trust and persistence

The authenticated principal defines the tenant and permission namespace. Client-supplied agent and workflow IDs are scoped below it. Provider credentials stay server-side. Store numeric aggregates, model identifiers and decision evidence in traces. Never persist prompts or response bodies in traces. Cache content only for eligible requests in an isolated namespace. When a dispatched call loses its usage receipt, conservatively charge its reservation. Restore capacity for work known to have been rejected before execution. Keep estimated financial equivalents distinct from billing.

## Measurement contract

Offline deterministic execution exercises routing and reliability. It cannot establish hosted quality, latency, or dollar savings. Use independently validated outcomes and grouped held-out tasks for learned routing. A cold start uses explicit heuristic estimates. Carry data provenance, model identity and predictor version into reports. The numerical improvement targets in the brief are hypotheses to test.
