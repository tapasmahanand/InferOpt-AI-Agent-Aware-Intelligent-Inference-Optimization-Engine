# Failure modes and required tests

| Failure | Expected behavior |
|---|---|
| Redis unavailable | Bounded in-memory cache and temporary Redis backoff |
| SQLite write or transaction failure | Fail closed for new budgeted attempts |
| Concurrent reservations | Transactionally enforce bounds |
| Duplicate usage event | Idempotent reconciliation |
| Missing usage / timeout | Conservatively charge the reservation if a usable receipt is missing |
| Provider 429 / 5xx | Deadline-aware bounded retry, approved fallback only |
| Provider free model removed | Refresh registry; explicit unavailable error |
| Stale ML predictor | Heuristic fallback |
| Semantic near-match with different numbers | Reject cached answer |
| Client disconnect | Cancel where supported; reconcile incurred usage |
| Invalid output | Bounded escalation before streaming commitment or explicit failure |
| Queue saturation | Backpressure, rejection and tenant concurrency limits |
| No feasible candidate | Explicit constraint failure |

Fault injection must cover mock providers, cache and database failure; no live API key required in CI.


See [operations](operations.md) for deployment details. The local ledger has no automatic stale reservation refund because the provider may have consumed resources.
