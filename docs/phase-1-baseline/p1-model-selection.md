# Phase 1, part 1: choosing the model

I didn't want to pick a model because it was trending. I wanted to pick it because the numbers said it fits the GPU and leaves room to serve a lot of people at once. So I sized every candidate against the GPU before downloading anything.

## The GPU and the budget

- **GPU:** NVIDIA L4, 24 GB, on an AWS g6.xlarge.
- **Usable memory:** vLLM takes about 90% of the GPU by default, so 24 × 0.9 = **21.6 GB**.
- **Overhead:** I'm budgeting 1.5 GB for CUDA, activations and buffers until I measure the real number.
- **Rule for weights:** at most about half of usable memory, roughly **11 GB**. This project is about serving many users at once, so the rest has to go to the KV cache.

## The formulas

```
Weights (GB)          = parameters (billions) × bytes per parameter
Bytes per parameter   = total file size / parameter count
KV per token (bytes)  = 2 × full-attention layers × KV heads × head size × bytes per KV value
KV budget             = 21.6 GB − weights − 1.5 GB overhead
Tokens that fit       = KV budget / KV per token
```

All of these are in decimal GB (10⁹ bytes), the unit GPU labels and Hugging Face use. vLLM's logs use GiB (2³⁰ bytes), so convert before comparing: 1 GB = 0.931 GiB.

> **Update after measuring on the L4** ([part 3](p3-l4-baseline.md#prediction-vs-reality)): the prediction of ~72,000 tokens came out at 69,120, 4% lower. The gap wasn't the formula or the units: vLLM sees 22.04 GiB (23.67 GB) on a "24 GB" card, because the driver keeps some for itself, so usable memory was 21.3 GB, not 21.6. Weights plus overhead (11.0 GB measured against 10.95 GB budgeted) were almost exactly right. Better inputs next time:
>
> ```
> Usable memory = memory the GPU reports (nvidia-smi or vLLM's log) × 0.9
> Overhead      = 1.1 to 1.7 GiB for an 8B model (activations + CUDA graphs)
> ```

Two things I got wrong at first and want to remember:

- **Bytes per KV value is not bytes per parameter.** The weights can be FP8 while the KV cache is still BF16 (2 bytes), which is vLLM's default. They're separate pieces of memory.
- **"Tokens that fit" is not the context length.** Context length is the most one request can hold. Tokens that fit is the whole cache, shared by every request running at that moment.

## Rules for the search

- 7 to 9B parameters, text-only `-Instruct` models.
- Weights of 11 GB or less.
- **Official publisher builds only** (for example `Qwen/` or `meta-llama/`). Community quantizations exist for some of the models I rejected, but I wanted builds I can trust and that vLLM supports out of the box.
- A license that allows commercial use.

## Candidates

| Model | Weights | Precision | Layers | KV heads | Head dim | KV per token | KV budget | Tokens that fit | Max context |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen/Qwen3-8B-FP8** | 9.45 GB | FP8 weights (e4m3), BF16 compute | 36 | 8 | 128 | 144 KiB | 10.65 GB | ~72,000 | 32,768 (131,072 with YaRN) |
| Qwen/Qwen3-8B-AWQ | 6.11 GB | AWQ 4-bit weights, BF16 compute | 36 | 8 | 128 | 144 KiB | 13.99 GB | ~94,900 | 32,768 (131,072 with YaRN) |
| Qwen/Qwen3-VL-8B-Thinking-FP8 | 10.6 GB | FP8 weights, BF16 compute | 36 | 8 | 128 | 144 KiB | 9.5 GB | ~64,400 | 256K (1M extended) |
| meta-llama/Meta-Llama-3-8B-Instruct | 16.08 GB | BF16 weights, BF16 compute | 32 | 8 | 128 | 128 KiB | 4.02 GB | ~30,700 | 8,192 |

All four allow commercial use. The Llama architecture values come from the public model description; I'm waiting on access to the gated repo to confirm them against its `config.json`.

What ~72,000 tokens means in practice for Qwen3-8B-FP8: about 2 users at the full 32k context, 9 users at 8k each, or around 35 users at 2k each, all at the same time.

## What I ruled out without a full row

- **Qwen3.8 and Qwen3.6:** no models in the 7 to 9B range.
- **Qwen3.5:** no official build under 11 GB.
- **The rest of Qwen3:** too large.
- **Z.ai (GLM):** the models small enough to fit are an older generation, and the current ones are too large.
- **Mistral:** nothing in the 6 to 9B range under 11 GB.

## Why not the others

- **Qwen3-VL-8B-Thinking-FP8:** it's a vision-language model, so I'd pay for a vision encoder in memory and get nothing back on a text-only benchmark. It also always reasons at length before answering, which inflates output tokens and makes cost per answer look worse than it should. Its 256K context doesn't fit anyway: one 256K request needs about 37.7 GB of cache against a 9.5 GB budget.
- **Llama 3 8B Instruct:** BF16 weights break the 11 GB rule and leave only about 4 GB for the cache, less than half of the Qwen3 FP8 build. It's also limited to an 8k context. If I ever come back to Llama, it'll be 3.1, which has the same size and a 128k context.
- **Qwen3-8B-AWQ:** not rejected. It leaves 32% more room for the cache, but 4-bit loses a little more quality than FP8. I'm keeping it for Phase 2.

## Decision

**Baseline: `Qwen/Qwen3-8B-FP8`.** It's an official build, FP8 runs natively on the L4's hardware, it loses very little quality, and it leaves a healthy KV cache.

## Set up for Phase 2

Same model, four memory setups, measured instead of guessed:

1. **BF16:** what I'd have run without doing any sizing.
2. **FP8 weights:** the baseline.
3. **FP8 weights + FP8 KV cache** (`--kv-cache-dtype fp8`): halves KV per token to about 72 KiB, which should double the tokens that fit to around 144,000.
4. **AWQ 4-bit:** reads fewer bytes per token, which should help a single user, while FP8 has native hardware support, which may win under heavy load. I don't know which wins yet.

## Notes for later

- An AWQ file is 6.11 GB, not the 4.1 GB the formula predicts for 8.2B parameters at 0.5 bytes. The embedding and output layers stay in BF16: 151,936 vocabulary × 4,096 × 2 layers × 2 bytes ≈ 2.5 GB. Small models with big vocabularies gain less from 4-bit than you'd expect.
- Qwen3 is a thinking model by default. That matters when I measure cost per answer on real prompts.

## Update: the baseline ran on a T4

AWS had no L4 (g6.xlarge) or A10G (g5.xlarge) capacity in us-east-1 when I tried to launch, so the baseline ran on a g4dn.xlarge with a Tesla T4 (16 GB). The T4 can't run FP8 checkpoints, so I used `Qwen/Qwen3-8B-AWQ`, the candidate I'd kept for Phase 2. My sizing predicted about 40,000 tokens of KV cache on the T4, and vLLM reported 39,424. Details and results are in [phase-1-baseline.md](p2-serving-and-benchmark.md). The L4 with `Qwen3-8B-FP8` is still the plan once capacity is available.
