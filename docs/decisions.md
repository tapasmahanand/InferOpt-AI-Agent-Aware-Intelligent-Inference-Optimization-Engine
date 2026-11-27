# Architecture decisions

## 001 · Single-host transactional ledger

Use SQLite WAL with atomic reservations across agent and workflow accounts. This keeps the default setup local while exercising realistic contention, restart recovery and billing invariants. Store monetary reservations in integer billionths of a dollar. The hosted prompt reservation uses the model's full published context ceiling because API tokenization and templates are opaque. Small hosted input budgets can therefore reject otherwise short prompts.

## 002 · Bounded enumeration and transparent fallback

Enumerate available models and compatible reasoning efforts. Apply hard feasibility, then construct the Pareto frontier and rank candidates under the chosen policy. Calibrated numeric predictor artifacts are portable JSON. Cold starts use heuristics and recent measurements can supply an EWMA fallback. Each decision names its estimate source.

## 003 · Shared embeddings and narrow cache equivalence

Use Redis vector queries with namespace filters and a deterministic equivalence proof. Cache exact responses and embeddings independently. Bounded in-process storage supports local use and downtime. A local BGE installation can replace the lexical encoder.

## References

The implementation was written for this repository. The routing and cascade baselines draw on the published designs in [RouteLLM](https://github.com/lm-sys/RouteLLM) and [FrugalGPT](https://arxiv.org/abs/2305.05176). Stage-aware evaluation uses the general workflow optimization problem also studied in [AgentOpt](https://github.com/AgentOptimizer/agentopt) and [ToolOrchestra](https://github.com/NVlabs/ToolOrchestra). Inference timing uses client-observable events. [OpenRouter model API](https://openrouter.ai/docs/api/api-reference/models/list-all-models-and-their-properties), [Redis vector search](https://redis.io/docs/latest/develop/ai/search-and-query/vectors/), [Ollama chat API](https://docs.ollama.com/api/chat)
