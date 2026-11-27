# Evaluation

The bundled golden corpus contains 42 tasks in 21 template families. It covers classification, extraction, summary, math, coding, multi-hop answers and research with supplied context. Deterministic answer validators produce labels. All observations from a task family stay together during fitting, calibration and evaluation. The replay compares matched configurations and keeps measured timings distinct from selection overhead. The research demo also checks verbatim quotations and source coverage for the benchmark questions.

```bash
make collect
make train
make benchmark
make replay
make experiments
```

Use `INFEROPT_PREDICTOR_PATH=var/predictor.json` to serve a matching artifact. Mock artifacts apply only to mock model IDs and their training encoder. Set `INFEROPT_BGE_PATH` to a local BGE directory after installing the `embeddings` extra. Offline estimator comparisons include linear and logistic regression, random forests, XGBoost, LightGBM and gradient-boosted quantile regression when their native libraries are available. The evaluation CLI can log a run with `MLFLOW_ALLOW_FILE_STORE=1` and `--mlflow-uri file:./mlruns` and the experiments extra.

The checked-in mock report contains held-out replay, workflow allocation comparisons and exact/semantic cache ablation. It measures deterministic adapter behavior. Use the raw report for sample counts, individual outcomes, and estimator metrics. Small samples cannot establish production tail latency or broad cache precision.

The live smoke report measures a few real free-model requests. Use `python -m inferopt.hosted_smoke` to reproduce them. For a larger free-model run, collect with `python -m inferopt.evaluation collect --source openrouter --observations var/hosted.jsonl` and train with matching arguments and a separate artifact path. This consumes free-provider quota. Rate limits and availability can reduce usable observations. Hosted model quality targets remain unverified at scale.

The Ollama report covers measured cold and warm runner behavior, short and long inputs, and sequential and concurrent requests on the installed model that fit available memory. Use `python -m inferopt.local_benchmark --out benchmarks/local-ollama.json` to rerun. FP16, controlled KV quantization, and cross-model comparisons require compatible local models and additional headroom.

For a paired real-provider comparison, run `make hosted-benchmark`. It alternates strongest and Pareto on four fixed tasks, disables caching and retries, and sets a zero-dollar budget. Every offered request appears in the report, including rate-limited or invalid answers. This is a small gateway check. Repeated samples across provider load conditions are needed before promoting a policy.
