# Phase 1, part 2: serving and benchmarking the baseline

**Short answer for a T4:** yes, a self-hosted 8B model can serve a million output tokens for under a dollar, but only by making users wait. At 8 concurrent requests it costs $0.99 per million output tokens with a 2-second wait for the first word. At 32 it drops to $0.72, but 1 user in 20 waits over 11 seconds and the answer streams at about 8 tokens a second. Cheap or fast, not both, on this GPU.

## Goal

Find the point where sending more requests at once stops making the GPU more productive and only makes users wait.

Batching lets a GPU work on many requests in one go, so total throughput rises as concurrency goes up. But each request then shares the GPU with more others, so every user waits longer for the first word and sees the answer stream more slowly. At some point the extra throughput is small and the extra waiting is large. That point (saturation) tells me how much traffic one GPU can sensibly take, and what a million tokens costs at that load.

## The GPU changed, and why

The plan was an NVIDIA L4 (g6.xlarge). AWS had no g6.xlarge capacity anywhere in us-east-1, and none for the g5.xlarge (A10G) either. My GPU quota is per region, and I've requested it in other regions, but it hadn't come through after seven hours. The g4dn.xlarge (Tesla T4) uses the same quota and was available, so the baseline runs there.

That changed the model build. The T4 (compute capability 7.5) can't run FP8 checkpoints and has no BF16, so I used the AWQ 4-bit build of the same model, `Qwen/Qwen3-8B-AWQ`, with FP16 compute. The L4 baseline with `Qwen3-8B-FP8` is still the plan once capacity frees up.

## Setup

| | |
|---|---|
| Instance | AWS g4dn.xlarge, us-east-1: 4 vCPUs, 16 GiB RAM, 1x Tesla T4 (15,360 MiB) |
| Price | $0.526 per hour, on demand |
| Image | Deep Learning Base AMI with Single CUDA (Ubuntu 24.04), driver 595.112.07 |
| Model | `Qwen/Qwen3-8B-AWQ` (AWQ 4-bit weights, FP16 compute) |

```bash
vllm serve Qwen/Qwen3-8B-AWQ \
  --host 127.0.0.1 --port 8000 \
  --dtype half \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90
```

`--dtype half` because the T4 has no BF16. `--max-model-len 16384` because the cache only holds about 40,000 tokens, so a 32k limit would let two long requests take almost all of it.

## Prediction vs reality

Before launching, I worked out the memory from the model's `config.json` and the GPU size (method in [phase-1-model-selection.md](p1-model-selection.md)).

```
Usable memory   = 15 GB × 0.9                    = 13.5 GB
KV budget       = 13.5 − 6.11 weights − 1.5 overhead = 5.9 GB
KV per token    = 2 × 36 layers × 8 KV heads × 128 × 2 bytes = 147,456 bytes
Tokens that fit = 5.9 GB / 147,456 bytes         ≈ 40,000
```

| | Predicted | vLLM reported | Difference |
|---|---|---|---|
| Weights in GPU memory | ~5,830 MiB (6.11 GB) | ~6,026 MiB used before the cache was allocated (includes the CUDA context) | close |
| KV cache | ~40,000 tokens | **39,424 tokens** | within 1.5% |
| Max concurrency at 16,384 tokens | ~2.4x | **2.41x** | same |

The sizing method holds up on real hardware.

## How I benchmarked

[`scripts/bench_sweep.sh`](../../scripts/bench_sweep.sh) runs `vllm bench serve` against the server at concurrency 1, 4, 8, 16 and 32, on the same machine so the network doesn't affect the numbers.

- Every request is 512 random input tokens and exactly 256 output tokens (`--ignore-eos`), roughly one chat turn.
- Concurrency 1 sends 10 requests; the others send 100.
- Each request needs 768 tokens of cache, so about 51 fit at once (39,424 / 768). I stopped at 32 to measure batching, not queueing for memory.

Raw results and logs: [`benchmarks/results/t4-qwen3-8b-awq/`](../../benchmarks/results/t4-qwen3-8b-awq/). The table below comes from [`scripts/summarize_bench.py`](../../scripts/summarize_bench.py).

## Results

| Concurrency | Completed | Failed | Req/s | Output tok/s | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | TPOT p95 (ms) | E2E p50 (s) | $ per 1M output tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 0 | 0.15 | 38.5 | 401 | 405 | 24.5 | 24.6 | 6.6 | $3.796 |
| 4 | 100 | 0 | 0.42 | 107.3 | 1587 | 1593 | 31.7 | 36.3 | 9.7 | $1.362 |
| 8 | 100 | 0 | 0.58 | 148.2 | 1954 | 3144 | 42.4 | 51.4 | 13.6 | $0.986 |
| 16 | 100 | 0 | 0.71 | 182.9 | 3607 | 5558 | 71.1 | 82.6 | 21.7 | $0.799 |
| 32 | 100 | 0 | 0.80 | 203.8 | 4795 | 11447 | 131.3 | 144.4 | 38.6 | $0.717 |

460 requests, zero failures.

## How to read the cost numbers

Take the concurrency 8 row as an example.

**Req/s is a rate, not a duration.** 0.58 req/s means the server finishes 0.58 requests every second across all 8 users. Each single request takes about 13.6 seconds from start to finish (E2E p50). The two numbers agree through Little's Law: requests in progress = throughput × time per request, and 0.58 × 13.6 ≈ 8.

**$ per 1M output tokens is the cost of the GPU time needed to produce a million output tokens at that rate:**

| Step | Calculation | Result |
|---|---|---|
| Output tokens per second | 0.58 req/s × 256 tokens | ~148 tokens/s |
| Time to produce 1 million | 1,000,000 ÷ 148 | 6,750 s ≈ 1.9 hours |
| Cost of that GPU time | 1.9 h × $0.526 per hour | ~$0.99 |

**What happens in those 1.9 hours:**

| | Count |
|---|---|
| Output tokens generated | ~1,000,000 |
| Input tokens processed | ~2,000,000 (512 per request) |
| Total tokens | ~3,000,000 |
| Requests completed | ~3,900 (1,000,000 ÷ 256) |

In one sentence: with 8 users keeping it busy, the T4 completes about 3,900 requests in 1.9 hours, processing about 3 million tokens (2 million in, 1 million out), and that GPU time costs about $0.99.

Requests and tokens are different units. A request is one question and its answer; tokens are the pieces of text inside it, 768 per request here. API providers charge per token, and they price input and output separately.

**Two assumptions behind every cost figure:**

- The server is never idle. I pay $0.526 every hour whether requests arrive or not. If traffic only keeps it busy half the time, the real cost per million tokens doubles.
- Only output tokens are counted. The input tokens are processed in the same time, but they aren't in the price per output token.

## What I learned

**Throughput flattens around 16.** Each doubling of concurrency buys less:

![Output throughput rises from 38 tokens/s at concurrency 1 to 204 at concurrency 32, flattening after 16](images/t4-awq-throughput.png)

The x-axis is evenly spaced by step, not to scale. Regenerate the chart with [`scripts/plot_bench.py`](../../scripts/plot_bench.py).

| Step | Throughput gain |
|---|---|
| 1 → 4 (×4) | ×2.8 |
| 4 → 8 (×2) | +38% |
| 8 → 16 (×2) | +23% |
| 16 → 32 (×2) | +11% |

Going from 16 to 32 adds 11% more tokens while each user's streaming slows to about half (TPOT 71 → 131 ms) and the p95 wait for the first token doubles (5.6 → 11.4 s).

**The speed formula checks out.** At concurrency 1, TPOT is 24.5 ms, about 41 tokens per second. The ceiling from memory bandwidth is roughly 320 GB/s ÷ 6.1 GB of weights ≈ 52 tokens per second, so the T4 reaches about 78% of it.

**TTFT is pessimistic in this test, and the logs show why.** TTFT jumps from 0.4 s at concurrency 1 to 1.6 s at concurrency 4. Because every request is the same length, they finish together and the next batch arrives together: the `queue_times` in the concurrency 4 result show requests starting in groups of four, about 9.6 seconds apart. Each group's prompts (4 × 512 = 2,048 tokens) are processed at once, which takes about four times as long as one prompt. Real traffic is more spread out, so real TTFT would be better than this.

**Cost here counts output tokens only.** Each request also processed 512 input tokens. API providers price input and output separately, so when I compare against API prices I'll compare like with like.

## Limitations

- Random tokens, not real prompts. Fine for speed, says nothing about answer quality.
- One run per concurrency level, so no error bars yet.
- Synchronised arrivals (see above) make TTFT look worse than real traffic would.
- I didn't record the vLLM version for this run. Next runs will.
- This run used my original sweep script, which sent every round with the same random seed, so later rounds could reuse cached prompts from earlier ones. It matches the later "caching off" run (where reuse is impossible) within 1 to 2%, so the effect looks small, but it isn't ruled out. Found and fixed in [part 3](p3-l4-baseline.md#how-i-benchmarked).

## Next

- Phase 2: tune on this setup (batch limits, prefix caching, chunked prefill) and measure before and after.
- Rerun the same sweep on the L4 with `Qwen3-8B-FP8` when capacity is available, and compare cost per million tokens. Done: [part 3](p3-l4-baseline.md).
