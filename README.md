# InferOpt AI

InferOpt is a local-first, OpenAI-compatible inference gateway for agents. It routes model and reasoning configurations across quality, latency, and resource constraints, reserves workflow budgets before dispatch, and records the evidence behind each decision. The React console includes an inference playground, six-stage research demo, interactive Pareto chart, request traces, cache statistics, and evaluation reports.

## Run locally

Requires Python 3.11–3.13, uv, and Node.js 22.13 or later.

```bash
cp -n .env.example .env
make setup
make run
```

Open [the console](http://127.0.0.1:8000/) or [the OpenAPI reference](http://127.0.0.1:8000/docs). With an `OPENROUTER_API_KEY` in `.env`, the gateway selects OpenRouter and discovers free models. Set `INFEROPT_PROVIDER=mock` for offline development or `INFEROPT_PROVIDER=ollama` to discover compatible models already installed locally. The default HTTP listener binds to loopback.

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inferopt/auto","messages":[{"role":"user","content":"Compute 18 + 24"}],"metadata":{"deadline_ms":10000}}'
```

Add `Authorization: Bearer <gateway-key>` if you configured gateway credentials. Use the gateway key for clients and the OpenRouter key only on the server.

| Command | Purpose |
| --- | --- |
| `make discover` | List eligible OpenRouter models and their published capabilities |
| `make demo` | Run the six-stage research workflow against the offline provider |
| `make services` | Start Redis 8. Set `REDIS_URL=redis://127.0.0.1:6389/0` in `.env` |
| `make observe` | Start Prometheus, Grafana and Jaeger. Restart the gateway after setup to read the generated metrics key |
| `make benchmark` | Measure and replay the mock evaluation corpus and run workflow and cache ablations |
| `make hosted-benchmark` | Run eight real requests on OpenRouter with a zero-dollar budget |
| `make experiments` | Compare statistical models using the optional local ML dependencies |
| `make test && make check` | Run backend and console tests, lint, and type checks |

## Results and design

- [Verified benchmark report](docs/benchmark_report.md)
- [Evaluation methodology and limitations](docs/evaluation.md)
- [Held-out mock replay and workflow measurements](benchmarks/results.json)
- [Live OpenRouter checks](benchmarks/openrouter-smoke.json)
- [Local Ollama measurements](benchmarks/local-ollama.json)
- [Architecture and module inventory](docs/architecture.md) · [Phase roadmap](docs/roadmap.md) · [Project specification](docs/project_specification.md)
- [API and LangGraph examples](docs/api.md)
- [Deployment, security and failure modes](docs/operations.md)
- [Architecture decisions](docs/decisions.md)
