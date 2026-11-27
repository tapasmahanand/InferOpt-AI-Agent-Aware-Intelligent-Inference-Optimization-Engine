# Codex implementation instructions

Read README.md, docs/architecture.md and docs/roadmap.md before coding. Treat the supplied project specification as the feature source of truth. Build a modular monolith, not distributed GPU infrastructure. Default to deterministic mock tests and free-only live calls. Require only OPENROUTER_API_KEY externally; never expose secrets or commit .env. Implement proposed Makefile commands and verify on the actual machine. Keep API capability checks, atomic budget accounting, cache isolation and honest benchmark reporting mandatory. Do not invent performance metrics. Use heuristic fallbacks until genuine data supports trained models. Update docs and tests with each phase. Do not push remotely without explicit instruction.

