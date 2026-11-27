# Measured benchmark report

The evaluated environment was an Apple M4 Mac with 16 GB of memory, macOS 26.6.2, and Python 3.13.9. Reproduction commands and metric definitions are in [evaluation.md](evaluation.md) and [benchmarking.md](benchmarking.md).

## Live free OpenRouter · 27 November 2026

Four fixed tasks covered classification, extraction, arithmetic, and summarization. Each policy received all four tasks. Cache and retries were disabled, the per-request deadline was 25 seconds, and the spending ceiling was $0. The report records model IDs, dataset SHA-256, attempts, timings, and observed usage.

| Policy | Correct / offered | Rate limits | Reported tokens | Tokens per successful task |
| --- | ---: | ---: | ---: | ---: |
| Strongest | 4 / 4 | 0 | 523 | 130.75 |
| Pareto | 1 / 4 | 2 | 360 | 360 |

Validation rejected one Pareto response. All attempts recorded $0 in billed cost. In this sample, Pareto used more tokens per successful task. Four pairs cannot establish a stable ranking, savings, or production latency. [Raw hosted measurements](../benchmarks/openrouter-comparison.json)

## Deterministic mock replay

The benchmark collected 294 configuration outcomes across 42 tasks. The held-out set contained 56 configuration observations. Strongest and Pareto each answered 8 of 8 replayed questions correctly with 403 tokens. Cheapest answered 4 of 8 correctly with 393 tokens. In the separate six-request cache ablation, enabling caching reduced calls from six to two and reported tokens from 98 to 32. All six answers were correct in both conditions. [Mock measurements and predictor comparisons](../benchmarks/results.json)

## Local Ollama

The separately recorded Apple Silicon run tested one installed Llama 3.2 quantized variant. It returned eight of eight exact answers in small arithmetic and extraction cases. The cold and warm arithmetic observations were 3,359 ms and 65 ms respectively. This comparison includes runner loading. FP16 and controlled KV-cache quantization remain unmeasured. [Local measurements](../benchmarks/local-ollama.json)
