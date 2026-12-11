# Phase 1, part 3: the L4 baseline

**Short answer:** on the L4 the project question finally gets a good answer. At 16 concurrent requests it costs **$0.80 per million output tokens with a 2.8 s worst-case wait** for the first word, and at 48 it's **$0.46**. But with a single user the L4 is *slower* than the T4, because it reads twice as many bytes of weights per token. Newer GPU, bigger weights, and memory bandwidth decides.

## Goal

Same as [part 2](p2-serving-and-benchmark.md): find the point where sending more requests at once stops making the GPU more productive and only makes users wait, and what a million tokens costs there. This time on the GPU the project was designed around, so I can compare it with the T4 on exactly the same workload.

## Setup

| | |
|---|---|
| Instance | AWS g6.xlarge, us-east-1: 4 vCPUs, 16 GiB RAM, 1x NVIDIA L4 (24 GB, 22.04 GiB visible to vLLM) |
| Price | $0.8048 per hour, on demand |
| Software | vLLM 0.34.0, PyTorch 2.14.0 (CUDA 13.0), FlashInfer 0.7.3. Full list: [`serving/l4-pip-versions.txt`](../../serving/l4-pip-versions.txt) |
| Model | `Qwen/Qwen3-8B-FP8` (FP8 weights, BF16 compute) |

```bash
vllm serve Qwen/Qwen3-8B-FP8 --host 127.0.0.1 --port 8000 \
  --max-model-len 16384 --gpu-memory-utilization 0.90 \
  2>&1 | tee server.log
```

Same settings as the T4 run, except `--dtype half`: the L4 supports BF16, so vLLM's default is fine.

## Two problems before the first request

**1. FlashInfer wouldn't compile.** vLLM uses FlashInfer for the sampling step (picking the next token), and FlashInfer compiles that kernel the first time it's used. It failed with `CUDA compiler and CUDA toolkit headers are incompatible`. PyTorch was built for CUDA 13.0, but pip had installed a 13.5 compiler into my virtual environment. I pinned the compiler packages back to 13.0 (`nvidia-cuda-nvcc`, `nvidia-cuda-crt`, `nvidia-nvvm` at 13.0.88, `nvidia-cuda-cccl` at 13.0.85) and pointed `CUDA_HOME` at them:

```bash
export CUDA_HOME=/home/ubuntu/vllm-env/lib/python3.12/site-packages/nvidia/cu13
export PATH="$CUDA_HOME/bin:$PATH"
```

Before that I worked around it with `VLLM_USE_FLASHINFER_SAMPLER=0`, which switches to vLLM's own sampler. That turned out to matter later (see the side note at the end).

**2. The L4's FP8 hardware isn't used.** The startup log warns:

```
Your GPU does not have native support for FP8 computation but FP8 quantization is being used.
Weight-only FP8 compression will be used leveraging the Marlin kernel.
```

The L4 does have FP8 tensor cores. The catch is the checkpoint: `Qwen3-8B-FP8` is *block-quantized* (one scale per 128×128 block of weights), and vLLM has no FP8 tensor-core kernel for that format on this GPU generation. So it falls back to Marlin: weights stay 8-bit in memory, but the maths runs in 16-bit.

| | Effect |
|---|---|
| Memory sizing | None. Weights are still 8-bit in memory. |
| Writing tokens (decode) | Little. It's limited by reading weights from memory, and they're still 8-bit. |
| Reading prompts (prefill) | Slower than real FP8 would be, since the arithmetic is 16-bit. |

Native FP8 was one of my reasons for picking the L4. For this model and vLLM version, it doesn't apply.

## Prediction vs reality

My prediction in [part 1](p1-model-selection.md) was about 72,000 tokens of KV cache (a 10.65 GB budget). vLLM reported **69,120**, 4% lower. The server log breaks down where the memory went:

| | GiB |
|---|---|
| Memory vLLM sees (the "24 GB" card) | 22.04 |
| × 0.90 (`--gpu-memory-utilization`) | 19.83 |
| − weights and other non-PyTorch memory | 9.11 |
| − peak working memory (activations) | 0.53 |
| − pre-recorded GPU work (CUDA graphs) | 0.60 |
| **= KV cache** (vLLM rounds down to whole blocks) | **9.49** |

Where the 0.46 GB gap between 10.65 GB predicted and 9.49 GiB (10.19 GB) measured came from:

| | Predicted | Measured | Gap |
|---|---|---|---|
| Usable memory | 24 GB × 0.9 = 21.6 GB | 22.04 GiB × 0.9 = 19.83 GiB = 21.29 GB | 0.31 GB |
| Weights + overhead | 9.45 + 1.5 = 10.95 GB | 9.11 + 0.53 + 0.60 = 10.24 GiB = 11.00 GB | 0.05 GB |
| Rounding to whole cache blocks | | 9.59 GiB available, 9.49 GiB used | 0.11 GB |

Check: 9.49 GiB ÷ 144 KiB per token (2 × 36 layers × 8 KV heads × 128 × 2 bytes) = **69,120 tokens**, exactly what vLLM reported. Maximum concurrency at 16,384 tokens per request: 4.22x.

Two corrections for my sizing method:

- **Start from the memory the GPU actually reports, not the label.** vLLM sees 22.04 GiB, which is 23.67 GB: about 0.33 GB less than the "24 GB" on the label, kept by the driver. That alone explains most of the gap: usable memory was 21.3 GB, not the 21.6 GB I assumed. (Converting units doesn't lose anything by itself. 24 GB and 22.35 GiB are the same amount of memory; the trap is mixing the two in one calculation.)
- **Overhead is about 1.1 to 1.7 GiB for an 8B model, depending on settings.** My 1.5 GB guess was in the right range. With vLLM's own sampler instead of FlashInfer's, peak activations were 1.14 GiB instead of 0.53, and the cache dropped to 65,024 tokens. Same GPU, same model, one environment variable: 4,096 tokens of difference.

## How I benchmarked

Same workload as the T4: 512 random input tokens and exactly 256 output tokens per request, run with [`scripts/bench_sweep.sh`](../../scripts/bench_sweep.sh) on the same machine. I added concurrency 48 and 64 with 200 requests each, because the L4 was still speeding up at 32. The cache holds about 90 requests of 768 tokens at once (69,120 ÷ 768), so 64 still fits without queueing for memory.

**Every round uses its own random seed.** The first two L4 runs didn't, and that was a bug in my script: every round used seed 0, so later rounds resent prompts from earlier ones and vLLM's prefix cache served them from memory. The server log showed a 30 to 45% cache hit rate on prompts that should share nothing, and the numbers looked better than the GPU really is. The fixed script gives each round a different seed. This run's server log shows a **0.0% hit rate for the whole sweep**. The flawed run is kept in [`benchmarks/results/invalid/`](../../benchmarks/results/invalid/) as evidence. More in the [journal](../journal.md).

Raw results, including `server.log`: [`benchmarks/results/l4-qwen3-8b-fp8/`](../../benchmarks/results/l4-qwen3-8b-fp8/).

## Results

| Concurrency | Completed | Failed | Req/s | Output tok/s | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | TPOT p95 (ms) | ITL p99 (ms) | E2E p50 (s) | $ per 1M output tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 0 | 0.11 | 28.8 | 211 | 214 | 34.0 | 34.0 | 35 | 8.9 | $7.753 |
| 4 | 100 | 0 | 0.40 | 103.6 | 650 | 853 | 36.2 | 37.8 | 36 | 9.9 | $2.157 |
| 8 | 100 | 0 | 0.70 | 179.1 | 973 | 1579 | 38.0 | 42.3 | 38 | 11.1 | $1.248 |
| 16 | 100 | 0 | 1.09 | 280.0 | 1823 | 2778 | 46.4 | 51.5 | 243 | 13.7 | $0.798 |
| 32 | 100 | 0 | 1.53 | 392.2 | 2361 | 5717 | 62.8 | 68.8 | 780 | 18.4 | $0.570 |
| 48 | 200 | 0 | 1.90 | 485.2 | 2376 | 7928 | 82.4 | 88.3 | 791 | 23.6 | $0.461 |
| 64 | 200 | 0 | 2.04 | 521.9 | 2431 | 11057 | 103.0 | 109.2 | 808 | 29.0 | $0.428 |

810 requests, zero failures. ITL p99 is the slowest 1 in 100 gaps between two tokens of the same answer: the freezes a user would notice.

## What I learned

### With one user, the L4 is slower than the T4

28.8 tokens/s against 38.5 on the T4. When one user is getting an answer, each new token means reading all the weights from memory once, so:

**time per token ≈ size of the weights ÷ memory bandwidth**

| | Weights | Bandwidth | Ceiling | Measured | Share of ceiling |
|---|---|---|---|---|---|
| T4, AWQ 4-bit | 6.1 GB | ~320 GB/s | ~52 tokens/s | 41 tokens/s | 78% |
| L4, FP8 | 9.6 GB | ~300 GB/s | ~31 tokens/s | 29 tokens/s | 94% |

The L4 runs closer to its limit, but its limit is lower, because FP8 weights are twice the size of 4-bit weights and the two GPUs have similar bandwidth. **At low traffic, bytes of weights matter more than how new the GPU is.**

### With traffic, the L4 pulls ahead

![p95 time to first token and cost per million output tokens, T4 vs L4, at concurrency 1 to 32](images/t4-vs-l4.png)

With many users, each read of the weights is shared by everyone in the round, so what matters is compute and cache space, and the L4 has more of both. At 32 concurrent requests:

| | T4 | L4 |
|---|---|---|
| Output tokens/s | 204 | 392 (×1.9) |
| p95 time to first token | 11.4 s | 5.7 s |
| Streaming speed (TPOT p50) | 131 ms (~8 tokens/s) | 63 ms (~16 tokens/s) |
| $ per 1M output tokens | $0.72 | $0.57 |

The L4 costs 53% more per hour, so it's only cheaper per token once it's busy: more expensive up to concurrency 8, level at 16 ($0.80 each), cheaper from 32.

### It saturates around 48

![Output throughput rises from 29 tokens/s at concurrency 1 to 522 at 64, flattening after 48](images/l4-fp8-throughput.png)

| Step | Throughput gain | p95 TTFT |
|---|---|---|
| 8 → 16 | +56% | 1.6 → 2.8 s |
| 16 → 32 | +40% | 2.8 → 5.7 s |
| 32 → 48 | +24% | 5.7 → 7.9 s |
| 48 → 64 | +8% | 7.9 → 11.1 s |

From 48 to 64, throughput grows 8% while the slowest first-word waits grow 40% and streaming slows from 12 to 10 tokens a second. The T4 hit the same wall at 16.

Little's Law checks out at every level: at 64, 2.04 requests/s × 29.0 s per request ≈ 59 requests in flight, against 64 seats. (It's a little under because seats sit empty briefly between one request ending and the next starting.)

### The streams start to stutter at 16

ITL p99 stays at 35 to 38 ms up to concurrency 8, then jumps to 243 ms at 16 and about 800 ms from 32. Averages hide this: TPOT at 32 is 63 ms, but 1 gap in 100 is a freeze of almost a second. That's new prompts being read in big rounds while others are streaming, which is exactly what the per-step token limit (`--max-num-batched-tokens`, default 2048 here) controls. It's the next experiment: [Phase 2](../phase-2-tuning/).

### Side note: the sampler made no difference to speed

My first L4 run used vLLM's own sampler (`VLLM_USE_FLASHINFER_SAMPLER=0`). Its numbers for concurrency 1 to 32 match this run, which used FlashInfer's sampler, within 1% (392.2 against 391.2 tokens/s at 32, 5.7 s p95 TTFT in both). So the sampler doesn't change speed here, but it does change memory: vLLM's own sampler needed 0.6 GiB more working memory, which cost 4,096 tokens of cache. That first run also used the old fixed-seed script, so treat it as supporting evidence only: [`benchmarks/results/l4-qwen3-8b-fp8-native-sampler/`](../../benchmarks/results/l4-qwen3-8b-fp8-native-sampler/).

## Answer to the project question, on the L4

| Load | $ per 1M output tokens | p95 first word | Streaming speed |
|---|---|---|---|
| 16 concurrent requests | $0.80 | 2.8 s | ~22 tokens/s |
| 32 concurrent requests | $0.57 | 5.7 s | ~16 tokens/s |
| 48 concurrent requests | $0.46 | 7.9 s | ~12 tokens/s |

Under a dollar and reasonably fast at 16. Cheapest before saturation at 48, if users can wait.

## Limitations

- Random tokens, not real prompts. Good for speed, says nothing about answer quality.
- One run per level, no error bars. The near-identical sampler side run suggests run-to-run noise is around 1% from concurrency 4 up.
- All requests are the same length, so they arrive in synchronised waves, which makes first-token times worse than real traffic would (explained in [part 2](p2-serving-and-benchmark.md#what-i-learned)).
- The T4 baseline ran with the old fixed-seed script. It matched the T4 "caching off" run within 1 to 2%, where reuse is impossible, so the effect there was small, but it isn't zero by construction like this run.

## Next

[Phase 2, part 2](../phase-2-tuning/): the per-step token limit, on the L4, at concurrency 16, 32 and 48. Goal: bring that ~800 ms p99 ITL down without hurting throughput or first-token wait too much.
