# Implementation roadmap

1. Foundation: typed contracts, registry, mock and OpenRouter adapters, gateway, telemetry. Gate: offline smoke and contract tests.
2. Caching: exact, semantic and embedding caches; eligibility and isolation. Gate: correctness and leakage tests.
3. Model intelligence: real labeled collection, heuristic baseline, quality prediction and calibration. Gate: held-out comparison; no promotion without evidence.
4. Budget and latency: atomic ledger, adaptive allocation, reasoning controls and quantile predictor. Gate: concurrency and calibration tests.
5. Optimization: Pareto selection, explainable decisions, bounded async execution; optional native MLX. Gate: feasibility and failure tests.
6. Evaluation and release: reference agent, replay, benchmarks, dashboard, documentation and security. Gate: reproducible reports and verified setup.

Codex should inspect actual Mac memory and toolchain, implement incrementally and update the README status only after tests pass.

## Implementation and release status

| Phase | Implemented | Verification |
| --- | --- | --- |
| Foundation | Typed chat and metadata contracts, streaming, dynamically discovered OpenRouter capabilities and mock adapter | Gateway streaming and provider HTTP fixture tests |
| Caching | Exact reuse, conservative semantic proof, shared embedding memory, Redis vector storage and local fallback | Isolation, canonical reuse, invalidation and Redis integration tests |
| Model intelligence | Measured outcome collection, grouped splits, calibrated portable predictors and optional offline estimators | Held-out mock replay and a bounded hosted policy comparison |
| Budget and latency | Durable SQLite WAL ledger, stage utility allocation, output caps, deadline risk and drift fallback | Concurrent reservation, metering, deterministic fallback and held-out predictor tests |
| Optimization | Capability constraints, non-dominated candidates, reasoning-aware scoring, bounded retries and admission control | Optimizer, backpressure, validation and multi-model rate-limit tests |
| Evaluation and release | Research workflow, dashboard, local Ollama runner, Docker profiles, CI evaluation gates and benchmarks | Setup builds, browser tests and measured reports |

The functioning deployment uses SQLite WAL and Ollama. PostgreSQL, native MLX, broader semantic equivalence, and production-scale hosted validation remain roadmap items. Keep the original specification and blueprint as design inputs. Use the benchmark report for observed results.
