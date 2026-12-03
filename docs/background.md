# Background: what I learned before this repo

Before this project I worked through an earlier version called LLMForge. The code and raw benchmark files from that work weren't kept, so nothing here counts as a result of this project. I'm keeping these notes because they shaped the plan, and the numbers below are worth comparing against later.

## The earlier setup

- AWS g4dn.xlarge: 4 vCPUs, 16 GiB RAM, 1x NVIDIA Tesla T4 (about 15 GiB usable VRAM), Ubuntu, Python 3.12.
- vLLM 0.28.0 serving `Qwen/Qwen2.5-1.5B-Instruct` through its OpenAI-compatible API.
- A FastAPI gateway in front of vLLM with `/health`, `/ready` and `/chat`, later moved into Docker Compose.

## What I saw

- An idle vLLM server still held about 13.7 GB of the T4's memory. That's vLLM reserving roughly 90% of VRAM up front, mostly for the KV cache, not the 3 GB model growing.
- GPU utilisation went from 0% idle to 100% with ten concurrent requests, while memory stayed the same. Memory used and GPU busy are two different things.

Benchmark with `vllm bench serve`, 100 input and 100 output tokens per request:

| Concurrency | Requests/s | Output tokens/s | p50 TTFT | p50 TPOT | p50 end-to-end |
|---|---|---|---|---|---|
| 1 | 0.66 | 65.6 | 33 ms | 15.0 ms | 1.52 s |
| 10 | 5.33 | 533 | 160 ms | 17.3 ms | 1.86 s |
| 20 | 8.93 | 893 | 61.7 ms | 21.8 ms | 2.22 s |
| 40 | 11.59 | 1,159 | 381 ms | 26.6 ms | 3.10 s |

The concurrency 1 run used 20 requests and the others used 100, so they're not perfectly comparable.

## Lessons I'm carrying into this project

- Going from 20 to 40 concurrent requests bought only about 30% more throughput, while latency got much worse. The best operating point is where latency still meets the target, not where throughput peaks.
- A missing `\` at the end of one line ran the benchmark with default settings (1,000 requests, no concurrency limit) and produced garbage numbers. Always check the settings the tool prints before trusting a run.
- Speed for one user is roughly memory bandwidth divided by model size. The T4 (about 320 GB/s) with 3 GB of weights has a ceiling of around 107 tokens per second, and I measured 66.
- Keep the inference server bound to `127.0.0.1` and reach it through an SSH tunnel. Don't open port 8000 to the internet.
- Stop the instance when I'm done. The disk survives, but the public IP changes.

At about $0.53 an hour for the g4dn.xlarge, 1,159 output tokens per second works out to roughly $0.13 per million output tokens. That was a 1.5B model on a synthetic workload, though, which is why this project redoes the experiment with a real 7 to 9B model.
