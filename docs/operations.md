# Operations and security

Keep the gateway on loopback for local use. Configure bearer keys and a TLS reverse proxy before allowing remote clients. Each key maps to a server-defined tenant and permissions namespace. Clients sharing a namespace share traces, budgets and reusable responses. Store `.env` with owner-only permissions. Use a dedicated Redis service with restricted access for cached response bodies.

OpenRouter is free by default. Paid use requires operator opt-in, an exact model allowlist, a positive per-call maximum, a matching explicit request model, and funded workflow and agent budgets. Before dispatch the adapter rechecks catalog prices, constrains provider prices, and pins a verified endpoint for paid requests. Provider-side metering and capability changes remain an external dependency. The ledger records any receipt that exceeds its reservation and blocks further spending against exhausted accounts.

| Failure | Expected behavior |
| --- | --- |
| Redis unavailable | Temporary backoff with local bounded cache. A miss proceeds through normal budgeted inference |
| Embedding runtime unavailable | Lexical vectors with conservative equivalence checks |
| Timeout, cancellation or missing meter after dispatch | Preserve the reservation as a conservative charge |
| Provider rejects work before dispatch | Refund, then consider a feasible retry |
| Invalid JSON or tool arguments | Reject and try another feasible model within the remaining time and budget |
| No feasible model | Return a structured error explaining the constraint |
| Process stops after commit | Durable outstanding reservations remain charged |
| Incomplete stream | End the stream with an error event. A stream that emitted content cannot safely be replayed |

Logs and traces omit raw prompts, response bodies, credentials, and tool arguments. Cache eligibility requires caller attestation and filters stateful, sensitive, and time-sensitive requests. Semantic equivalence currently covers narrowly normalized prompts with matching complete content. Use immutable context versions and invalidate a namespace after changes. SQLite traces and account records have no automatic retention policy. Back up or rotate the database with the gateway stopped.

Prometheus is at `localhost:9090`, Grafana at `localhost:3000`, and Jaeger at `localhost:16686` with the optional Compose profile. To emit spans, set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://127.0.0.1:4318/v1/traces` and restart. `/metrics` accepts the dedicated scrape token created by `make init`. Use the configured operator bearer key for manual access.

## Scaling

Queues, circuit breakers, response coalescing and throttling run in one process. The supported deployment is one gateway per host. SQLite transactions support concurrent reservations across connections. A future AgentOS deployment can replace the ledger with PostgreSQL, coordinate leases and admission across replicas, and move telemetry to a retained store.
