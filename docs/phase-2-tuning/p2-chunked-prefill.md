# Phase 2, part 2: how much work fits in one step (`--max-num-batched-tokens`)

> Status: theory done, benchmark not run yet. Results go here once it's done.

## Goal

Find out how the per-step token limit trades the wait for a new user's first word against smooth streaming for everyone who's already getting an answer, and what it does to throughput and cost on the T4.

## The idea, simply

### The GPU works in rounds

Every request makes the GPU do two kinds of work: **reading the prompt** (once, at the start; this is the wait before the first word) and **writing the answer** (one word at a time).

The GPU doesn't serve one user and then the next. It works in **rounds** (vLLM calls them steps), like a teacher walking around a classroom. In every round, each user who is already getting an answer gets one more word. Short rounds mean smooth streaming for everyone.

### The problem: a new user with a long prompt

A new user arrives with a long prompt. If the GPU reads all of it in one round, that round takes much longer, and everyone else's answer freezes until it's done. Every new arrival makes everyone else stutter.

### The fix: a limit per round

`--max-num-batched-tokens` is **how many tokens the GPU may handle in one round, shared by everyone**. Every round follows the same recipe:

1. **Writers first.** Every user already getting an answer gets 1 token.
2. **Leftover room** = limit − number of writers.
3. **Fill the leftover with new prompts.** If a prompt doesn't fit, the part that fits is read now and the rest next round (this is called *chunked prefill*).
4. **Run the round**, then start again. The rounds never stop: finished users leave, new ones join.

### Watch it happen

![Animation: four users getting answers while a new user's 12-token prompt is read, first with a limit of 8 tokens per round, then 16](images/chunked-prefill.gif)

[Full-quality MP4](images/chunked-prefill.mp4). The animation is drawn by [`scripts/diagrams/chunked_prefill_video.py`](../../scripts/diagrams/chunked_prefill_video.py).

### The same example in numbers

4 users are getting answers and a new user arrives with a 12-token prompt. Pretend each token takes 1 ms, so a round lasts as many ms as it has tokens.

**Limit 8:**

| Round | Writers' tokens | New prompt tokens read | Round length |
|---|---|---|---|
| 1 | 4 | 4 (1–4) | 8 ms |
| 2 | 4 | 4 (5–8) | 8 ms |
| 3 | 4 | 4 (9–12), done | 8 ms |

The writers get a word every 8 ms, smoothly. The new user's first word comes at 24 ms.

**Limit 16:**

| Round | Writers' tokens | New prompt tokens read | Round length |
|---|---|---|---|
| 1 | 4 | 12 (all of it), done | 16 ms |

The new user's first word comes sooner, at 16 ms. But the writers waited 16 ms for that word: their answers froze.

![Summary: the same work with a limit of 8 and of 16, drawn as rounds on a timeline](images/chunked-prefill-summary.png)

### The trade-off

| | Small limit | Big limit |
|---|---|---|
| Users already getting answers | Smooth, never freeze for long | Freeze briefly when someone new arrives |
| New user's first word | Later | Sooner |
| Throughput | Can drop a bit: many small rounds | Usually a bit higher, up to a point |

There's a memory side effect too: vLLM sets memory aside for the biggest round it might run, so a bigger limit leaves less room for the KV cache.

### How this shows up in the benchmark

- **TTFT** (time to first token): the new user's wait. A small limit should push it up.
- **ITL** (inter-token latency): the gap between one word and the next. Its **p99** (the slowest 1 in 100 gaps) catches freezes. A big limit should push it up.
- **TPOT** (average time per output token) mostly hides freezes, because one long gap is averaged together with lots of normal ones.

## The experiment (planned)

Same setup as [Phase 1](../phase-1-baseline/p2-serving-and-benchmark.md): T4, `Qwen/Qwen3-8B-AWQ`, 512 input and 256 output tokens, no shared prefix. Limits of 512, 2048 (the usual default on small GPUs, so it doubles as the control) and 8192, at 8, 16 and 32 concurrent requests.

```bash
vllm serve Qwen/Qwen3-8B-AWQ --host 127.0.0.1 --port 8000 --dtype half \
  --max-model-len 16384 --gpu-memory-utilization 0.90 \
  --max-num-batched-tokens 512

CONCURRENCY_LEVELS="8 16 32" \
BENCH_EXTRA_ARGS="--percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,95,99" \
  scripts/bench_sweep.sh Qwen/Qwen3-8B-AWQ t4-awq-mnbt512 ~/results/mnbt-512
```

## Results

Pending.
