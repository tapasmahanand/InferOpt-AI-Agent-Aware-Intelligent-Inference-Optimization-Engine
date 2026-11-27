# Repository and system architecture

InferOpt is a single-process, local-first inference gateway. The current package is `inferopt/`. The [repository blueprint](../InferOpt_AI_GitHub_Architecture.md) describes the proposed package split and PostgreSQL deployment. This page maps those boundaries to the working implementation.

| Boundary | Implementation |
| --- | --- |
| HTTP API and contracts | `inferopt/app.py`, `schema.py` |
| Capabilities and provider adapters | `inferopt/providers.py`, `provider_openrouter.py`, `provider_ollama.py`, `provider_mock.py` |
| Routing, reasoning and prediction | `inferopt/optimization.py`, `learning.py` |
| Versioned response and embedding caches | `inferopt/cache.py` |
| Transactional agent and workflow accounting | `inferopt/ledger.py` |
| Request execution and resource admission | `inferopt/engine.py`, `scheduler.py` |
| Reference research agent and LangGraph integration | `inferopt/workflow.py`, `langgraph_adapter.py`, `datasets/corpus.json` |
| Training, evaluation and replay | `inferopt/evaluation.py`, `datasets/`, `benchmarks/` |
| Observability and deployment | `inferopt/telemetry.py`, `ops/`, `compose.yaml` |
| Interactive console | `dashboard/` |

```mermaid
flowchart LR
  Client --> API["FastAPI authentication and validation"]
  API --> Cache{"Response cache"}
  Cache -->|Hit| Client
  Cache -->|Miss| Queue["Priority admission"]
  Queue --> Route["Features, prediction, and Pareto selection"]
  Route --> Ledger["Atomic SQLite WAL reservation"]
  Ledger --> Execute["OpenRouter, Ollama, or mock"]
  Execute --> Validate["Validate output and reconcile usage"]
  Validate -->|bounded escalation| Route
  Validate --> Client
  Validate --> Trace["Redacted traces, Prometheus, OTLP"]
  Trace --> Dashboard["React console"]
```

A cache hit uses no provider tokens. Cache admission requires an explicit immutable single-turn request. Redis vector results must also pass a deterministic equivalence check. The ledger keeps the full reservation if a dispatched request loses its usage receipt. The provider rechecks published price and capability before inference. Paid routing requires a separate operator opt-in and an explicitly selected model.

SQLite WAL provides the verified local budget store. PostgreSQL and distributed coordination remain extension work. The optional native backend uses already-installed Ollama models selected against available resources. Model estimates use provider-scoped artifacts when compatible and fall back to observable history or heuristics.

See the [phase roadmap](roadmap.md), [API reference](api.md), [operating constraints](operations.md), and [project specification](project_specification.md).
