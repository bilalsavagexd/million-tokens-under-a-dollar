# Million Tokens Under a Dollar

**Can a self-hosted open LLM serve a million tokens for less than a dollar, and still feel fast?**

This project answers that with real measurements. It takes an open 7 to 9B model, serves it with [vLLM](https://docs.vllm.ai) on a rented cloud GPU, benchmarks it, tunes it, and then runs it on Kubernetes with autoscaling and monitoring. Every number in this repo comes from a benchmark you can rerun.

> Status: in progress. Results appear here as each phase finishes.

## Results

| Setup | GPU | Output tokens/s | p50 TTFT | p95 TTFT | Cost per 1M output tokens |
|---|---|---|---|---|---|
| Baseline (Phase 1) | NVIDIA L4 | pending | pending | pending | pending |
| Tuned (Phase 2) | NVIDIA L4 | pending | pending | pending | pending |

## Roadmap

| Phase | Goal | Status |
|---|---|---|
| 0. Setup | Repo, structure, cost guardrails | done |
| 1. Baseline | Pick a model by sizing math, serve it with vLLM, measure TTFT, TPOT, throughput and cost per million tokens | in progress: model chosen ([Qwen3-8B-FP8](docs/phase-1-model-selection.md)) |
| 2. Tuning | Batching limits, prefix caching, FP8 and 4-bit quantization, context limits; before and after for each | not started |
| 3. Infrastructure as code and observability | Terraform for the GPU instance; Prometheus and Grafana for vLLM and GPU metrics | not started |
| 4. Kubernetes | NVIDIA GPU Operator, vLLM Deployment, rate-limited gateway, KEDA autoscaling on queue depth, failure testing | not started |
| 5. Write-up | Architecture diagram, results, lessons learned | not started |

## Repository layout

| Path | Contents |
|---|---|
| `docs/` | One write-up per phase, plus a running journal |
| `benchmarks/` | Load-test scripts; raw results in `benchmarks/results/` |
| `serving/` | vLLM launch configuration and the API gateway |
| `infra/terraform/` | The GPU instance as code |
| `deploy/k8s/` | Kubernetes manifests |
| `scripts/` | Helper scripts |

## Ground rules

- Every published number links to the raw benchmark output that produced it.
- Cost per million tokens = hourly instance price / (output tokens per second x 3,600) x 1,000,000.
- What broke and how it was fixed is documented, not hidden.

## License

MIT
