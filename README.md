# Million Tokens Under a Dollar

**Can a self-hosted open LLM serve a million tokens for less than a dollar, and still feel fast?**

This project answers that with real measurements. It takes an open 8B model, serves it with [vLLM](https://docs.vllm.ai) on a rented cloud GPU, benchmarks it, tunes it, and then runs it on Kubernetes with autoscaling and monitoring. Every number in this repo comes from a benchmark you can rerun.

> Status: in progress. Results appear here as each phase finishes.

## Results

| Setup | GPU | Output tokens/s | p50 TTFT | p95 TTFT | Cost per 1M output tokens |
|---|---|---|---|---|---|
| Baseline, 8 concurrent requests | Tesla T4 (g4dn.xlarge) | 148 | 2.0 s | 3.1 s | $0.99 |
| Baseline, 32 concurrent requests | Tesla T4 (g4dn.xlarge) | 204 | 4.8 s | 11.4 s | $0.72 |
| Baseline, 16 concurrent requests | NVIDIA L4 (g6.xlarge) | 280 | 1.8 s | 2.8 s | $0.80 |
| Baseline, 48 concurrent requests | NVIDIA L4 (g6.xlarge) | 485 | 2.4 s | 7.9 s | $0.46 |

T4: `Qwen/Qwen3-8B-AWQ` at $0.526/hour. L4: `Qwen/Qwen3-8B-FP8` at $0.8048/hour. Both 512 input and 256 output tokens per request. The L4 is slower than the T4 for a single user (it reads twice the bytes of weights per token) but nearly twice as fast under load, and saturates around 48 concurrent requests instead of 16. Details: [T4 baseline](docs/phase-1-baseline/p2-serving-and-benchmark.md), [L4 baseline](docs/phase-1-baseline/p3-l4-baseline.md).

**After tuning (Phase 2):** vLLM's defaults were already close to right for this workload, so the L4 numbers above stand. A shared system prompt with prefix caching (on by default) cut the worst first-word waits by up to 76% in my T4 test (an overestimate: that run was flattered by a benchmark bug), and a per-step token limit of 512 makes streaming smoother at the cost of a slightly slower first word. [Phase 2 summary](docs/phase-2-tuning/p3-summary.md).

**How to read the cost:** $0.99 at 8 concurrent requests means that with 8 users keeping the server busy, it takes about 1.9 hours to generate a million output tokens (about 3,900 requests, 3 million tokens in and out), and 1.9 hours of the GPU costs about $0.99. It assumes the server is never idle. [Worked example](docs/phase-1-baseline/p2-serving-and-benchmark.md#how-to-read-the-cost-numbers).

Raw results for every number: [`benchmarks/results/`](benchmarks/results/).

## Roadmap

| Phase | Goal | Status |
|---|---|---|
| 0. Setup | Repo, structure, cost guardrails | done |
| 1. Baseline | Pick a model by sizing math, serve it with vLLM, measure TTFT, TPOT, throughput and cost per million tokens | done ([model choice](docs/phase-1-baseline/p1-model-selection.md), [T4](docs/phase-1-baseline/p2-serving-and-benchmark.md), [L4](docs/phase-1-baseline/p3-l4-baseline.md)) |
| 2. Tuning | Batching limits, prefix caching, FP8 and 4-bit quantization, context limits; before and after for each | done ([prefix caching](docs/phase-2-tuning/p1-prefix-caching.md), [per-step token limit](docs/phase-2-tuning/p2-chunked-prefill.md), [summary](docs/phase-2-tuning/p3-summary.md)); quantization and FP8 KV cache left as follow-ups |
| 3. Infrastructure as code and observability | Terraform for the GPU instance; Prometheus and Grafana for vLLM and GPU metrics | not started |
| 4. Kubernetes | NVIDIA GPU Operator, vLLM Deployment, rate-limited gateway, KEDA autoscaling on queue depth, failure testing | not started |
| 5. Write-up | Architecture diagram, results, lessons learned | not started |

## Repository layout

| Path | Contents |
|---|---|
| [`docs/`](docs/) | One folder per phase, with numbered parts (`p1`, `p2`...), plus a running journal. Start at the [docs index](docs/README.md) |
| `benchmarks/` | Load-test scripts; raw results in `benchmarks/results/` |
| `serving/` | vLLM launch scripts (and later the API gateway) |
| `infra/terraform/` | The GPU instance as code |
| `deploy/k8s/` | Kubernetes manifests |
| `scripts/` | Instance setup, benchmark sweep, results table and charts |

## Ground rules

- Every published number links to the raw benchmark output that produced it.
- Cost per million tokens = hourly instance price / (output tokens per second x 3,600) x 1,000,000.
- What broke and how it was fixed is documented, not hidden.

## License

MIT
