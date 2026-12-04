# Million Tokens Under a Dollar

**Can a self-hosted open LLM serve a million tokens for less than a dollar, and still feel fast?**

This project answers that with real measurements. It takes an open 8B model, serves it with [vLLM](https://docs.vllm.ai) on a rented cloud GPU, benchmarks it, tunes it, and then runs it on Kubernetes with autoscaling and monitoring. Every number in this repo comes from a benchmark you can rerun.

> Status: in progress. Results appear here as each phase finishes.

## Results

| Setup | GPU | Output tokens/s | p50 TTFT | p95 TTFT | Cost per 1M output tokens |
|---|---|---|---|---|---|
| Baseline, 8 concurrent requests | Tesla T4 (g4dn.xlarge) | 148 | 2.0 s | 3.1 s | $0.99 |
| Baseline, 32 concurrent requests | Tesla T4 (g4dn.xlarge) | 204 | 4.8 s | 11.4 s | $0.72 |
| + prefix caching, 16 concurrent requests* | Tesla T4 (g4dn.xlarge) | 228 | pending | 1.9 s | $0.64 |
| + prefix caching, 32 concurrent requests* | Tesla T4 (g4dn.xlarge) | 265 | pending | 3.0 s | $0.55 |

\*Half of each prompt (256 tokens) is a shared start, like a system prompt. Prefix caching only helps when requests share their opening text. [Details](docs/phase-2-tuning/p1-prefix-caching.md).

**How to read the cost:** $0.99 at 8 concurrent requests means that with 8 users keeping the server busy, it takes about 1.9 hours to generate a million output tokens (about 3,900 requests, 3 million tokens in and out), and 1.9 hours of the GPU costs about $0.99. It assumes the server is never idle. [Worked example](docs/phase-1-baseline/p2-serving-and-benchmark.md#how-to-read-the-cost-numbers).

Model: `Qwen/Qwen3-8B-AWQ`, 512 input and 256 output tokens per request. Full table and method: [Phase 1 baseline](docs/phase-1-baseline/p2-serving-and-benchmark.md). Raw results: [`benchmarks/results/`](benchmarks/results/).

## Roadmap

| Phase | Goal | Status |
|---|---|---|
| 0. Setup | Repo, structure, cost guardrails | done |
| 1. Baseline | Pick a model by sizing math, serve it with vLLM, measure TTFT, TPOT, throughput and cost per million tokens | done on a T4 ([model choice](docs/phase-1-baseline/p1-model-selection.md), [results](docs/phase-1-baseline/p2-serving-and-benchmark.md)); L4 rerun pending capacity |
| 2. Tuning | Batching limits, prefix caching, FP8 and 4-bit quantization, context limits; before and after for each | in progress: [prefix caching](docs/phase-2-tuning/p1-prefix-caching.md) done |
| 3. Infrastructure as code and observability | Terraform for the GPU instance; Prometheus and Grafana for vLLM and GPU metrics | not started |
| 4. Kubernetes | NVIDIA GPU Operator, vLLM Deployment, rate-limited gateway, KEDA autoscaling on queue depth, failure testing | not started |
| 5. Write-up | Architecture diagram, results, lessons learned | not started |

## Repository layout

| Path | Contents |
|---|---|
| [`docs/`](docs/) | One folder per phase, with numbered parts (`p1`, `p2`...), plus a running journal. Start at the [docs index](docs/README.md) |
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
