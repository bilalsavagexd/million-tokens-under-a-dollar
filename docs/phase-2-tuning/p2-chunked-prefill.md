# Phase 2, part 2: how much work fits in one step (`--max-num-batched-tokens`)

**Short answer (so far):** on the L4, a limit of 512 halves the typical wait for the first word and caps stream freezes at about 0.25 s (from 0.8 s with the default 2048), for 1 to 3% less throughput. The price is more frequent small bumps in the stream. The 8192 result looked even better for freezes, but that turned out to be an artefact of how my benchmark sends requests, so the final verdict waits for a more realistic test.

## Goal

**The problem:** in the [L4 baseline](../phase-1-baseline/p3-l4-baseline.md), once 16 or more people were using the model, their answers sometimes froze for up to 0.8 s mid-sentence. That happens when the GPU stops to read a new person's question.

**The setting I'm testing:** `--max-num-batched-tokens`, how many tokens the GPU handles in one step.

**What I want to find out:**

1. Does a smaller limit stop the freezes?
2. Does it make new people wait longer for their first word?
3. Does it make the GPU slower or more expensive overall?

So basically, the goal is to ensure that new users come in and the old users aren't affected to much from them coming.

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

## Checking my understanding

Before running anything I answered a few questions. My first answers and what I had to fix:

**With 4 users writing and a limit of 4 tokens per round, how long does a new 12-token prompt wait?**
> "3 rounds, and the writers would not freeze."

The writers part was right. But the 4 writers use the whole limit every round, so there's never room for the new prompt: it waits until a writer finishes. **A limit that's too small doesn't just slow new users down, it can lock them out.** The limit has to be comfortably bigger than the number of users writing at once.

**For a chatbot where people hate a stuttering answer, smaller or bigger limit?**
> "Smaller."

Right.

**My predictions, 512 against 8192:**

| Question | My first answer | After correcting my reasoning |
|---|---|---|
| Which makes new users wait longer for the first word? | 512 | 512 |
| Which gives bigger freezes? | 512 ("rounds are always full") | 8192: a freeze is one long round, and the limit caps the round |
| Which gets more work done per hour? | 2048 | 8192, maybe only slightly: every round has a fixed cost (reading all the weights), so fewer, fuller rounds waste less |
| Which leaves less KV cache? | 2048 | 8192: vLLM sets aside working memory for the biggest round it might run |

I also realised this is a setting you tune once real traffic exists: you start from a load test that guesses the traffic, decide what "good" means (an SLO such as "p99 gap under 200 ms"), then adjust with production metrics.

## The experiment

On the L4 from the [baseline](../phase-1-baseline/p3-l4-baseline.md): `Qwen/Qwen3-8B-FP8`, vLLM 0.34.0. Limits of 512, 2048 (the default here, run again as the control) and 8192, at 16, 32 and 48 concurrent users, 200 requests per level, 512 tokens in and 256 out. Every limit got a freshly restarted server and the same prompts (same seeds), and the server logs show a prefix cache hit rate of 0.0 to 0.5%, so nothing was reused.

```bash
serving/serve_l4_qwen3_8b_fp8.sh ~/results/mnbt-512 --max-num-batched-tokens 512
CONCURRENCY_LEVELS="16 32 48" NUM_PROMPTS=200 \
  scripts/bench_sweep.sh Qwen/Qwen3-8B-FP8 l4-mnbt512 ~/results/mnbt-512
```

Raw results and server logs: [`l4-mnbt-512`](../../benchmarks/results/l4-mnbt-512/), [`l4-mnbt-2048`](../../benchmarks/results/l4-mnbt-2048/), [`l4-mnbt-8192`](../../benchmarks/results/l4-mnbt-8192/).

## Results

![Median time to first token, p99 gap between tokens and output throughput for limits 512, 2048 and 8192 at 16, 32 and 48 users](images/mnbt-fixed-concurrency.png)

At 32 concurrent users (16 and 48 show the same pattern):

| | 512 | 2048 (default) | 8192 |
|---|---|---|---|
| Output tokens/s | 416 | 421 | 424 |
| TTFT p50 | **0.93 s** | 2.22 s | 3.23 s |
| TTFT p95 | 4.99 s | 4.79 s | 5.90 s |
| TPOT p50 | 69 ms | 63 ms | **50 ms** |
| ITL p95 | 231 ms | 51 ms | 51 ms |
| ITL p99 | 234 ms | 767 ms | **52 ms** |
| $ per 1M output tokens | $0.54 | $0.53 | $0.53 |
| KV cache (tokens) | 65,024 | 69,120 | 64,000 |

<details>
<summary>Full tables</summary>

**512**

| Concurrency | Req/s | Output tok/s | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | ITL p99 (ms) | $ per 1M |
|---|---|---|---|---|---|---|---|
| 16 | 1.16 | 297.0 | 858 | 1464 | 49.4 | 217 | $0.753 |
| 32 | 1.63 | 416.0 | 928 | 4987 | 69.5 | 234 | $0.537 |
| 48 | 1.84 | 471.7 | 1000 | 8903 | 91.8 | 251 | $0.474 |

**2048**

| Concurrency | Req/s | Output tok/s | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | ITL p99 (ms) | $ per 1M |
|---|---|---|---|---|---|---|---|
| 16 | 1.16 | 296.5 | 1777 | 2340 | 46.1 | 239 | $0.754 |
| 32 | 1.65 | 421.2 | 2219 | 4792 | 63.3 | 767 | $0.531 |
| 48 | 1.89 | 484.9 | 2375 | 7976 | 82.5 | 792 | $0.461 |

**8192**

| Concurrency | Req/s | Output tok/s | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | ITL p99 (ms) | $ per 1M |
|---|---|---|---|---|---|---|---|
| 16 | 1.16 | 297.3 | 2985 | 3052 | 41.0 | 43 | $0.752 |
| 32 | 1.66 | 424.2 | 3226 | 5896 | 50.0 | 52 | $0.527 |
| 48 | 1.91 | 488.7 | 5791 | 9027 | 68.6 | 95 | $0.457 |

</details>

## Reading the numbers

### 512 against 2048: fewer big freezes, more small bumps

With 2048, 95% of the gaps between tokens are normal (about 50 ms) and the worst 1% are freezes of almost 0.8 s. With 512 the worst freeze is about 0.25 s, but at 32 and 48 users that size of bump happens in 5% of gaps instead of 1%. That's the trade-off from the theory, measured: occasional big freezes swapped for frequent small bumps. It's also why average streaming speed (TPOT) is 7 to 11% slower with 512.

Throughput barely moves: 512 costs 1 to 3% at 32 and 48 users. More rounds means paying the fixed cost per round more often, but it's small.

### The surprise: smaller rounds halve the typical first-word wait

I predicted 512 would make new users wait longer. For the typical user it's the opposite: median TTFT drops from 2.2 s to 0.9 s at 32 users. The slowest 5% wait about the same or slightly longer.

The reason: four new prompts, each taking 1 unit of GPU time to read.

| | When each user gets their first word | Average |
|---|---|---|
| All four read together in one big round (2048) | 4, 4, 4, 4 | 4 |
| Read one after another (512) | 1, 2, 3, 4 | 2.5 |

The last user waits the same either way, but everyone ahead of them gets started sooner. Reading prompts together isn't faster than reading them one by one, because prompt reading already keeps the GPU's arithmetic busy, so batching them only makes everyone share the wait. My "a small limit makes the first word slower" intuition only holds when the rounds are mostly *other people's* work.

### 8192 looks best for freezes, and that's the benchmark fooling me

8192 has the smoothest streams of all (52 ms p99 gap at 32 users) and the slowest first word. Look at 16 users: median TTFT 2.99 s, p95 3.05 s, and almost the same end-to-end time for every request. All 16 requests move in lockstep.

That's how this benchmark works: it keeps N users busy, every request is the same length, and each user sends a new request the moment the last one ends. So they all finish together and the next 16 prompts arrive together.

- **8192:** all 16 prompts (16 × 512 = 8,192 tokens) are read in one round. Nobody is streaming during that round, since everyone just finished, so it freezes nobody. The whole cost lands on the first word, and then everyone streams together undisturbed.
- **2048:** the same prompts take 4 rounds. Users whose prompt was read in round 1 start streaming and get frozen by rounds 2 to 4: the 0.8 s freezes.
- **512:** 16 small rounds, lots of small bumps, but the first users start very quickly.

The limit even changes the traffic: small limits stagger when requests finish, which breaks up the waves; 8192 keeps them locked together. Real users don't arrive in waves, so with real traffic a big 8192 round would land while other people are mid-answer. **A fixed-concurrency test with identical requests can't judge this setting fairly.** The 512 against 2048 comparison is still informative, but the 8192 "win" says more about the benchmark than the setting.

### Memory: the default had the biggest cache

| Limit | Peak working memory | KV cache |
|---|---|---|
| 512 | 1.16 GiB | 65,024 tokens |
| 2048 | 0.53 GiB | 69,120 tokens |
| 8192 | 1.28 GiB | 64,000 tokens |

8192 leaving less room than 2048 fits the prediction. 512 leaving less room than 2048 doesn't, and I can't explain it yet. One clue: the logs for 512 and 8192 say `Chunked prefill is enabled with max_num_batched_tokens=...` and the 2048 log doesn't, as if vLLM treats the default differently. It doesn't matter for these tests (even 64,000 tokens fits 48 users of 768 tokens), so it's an open question for now.

## Scorecard

| Prediction | Result |
|---|---|
| 512 makes the first word slower | Wrong for the typical user (2x faster); about right for the slowest 5% |
| Bigger limit, bigger freezes | Right for 2048 against 512. 8192 looked freeze-free, but only because of the lockstep benchmark |
| Bigger limit, more work per hour | Right, but tiny: 1 to 3% |
| Bigger limit, less KV cache | Right for 8192, wrong for 512 (unexplained) |

## Limitations

- One run per setting. Run-to-run noise on this machine has been about 1%.
- Identical requests at fixed concurrency create the lockstep waves described above.
- Random tokens, so nothing here is about answer quality.

## Next

Run the same three limits with [`scripts/bench_rate.sh`](../../scripts/bench_rate.sh): requests arrive at random times at a set average rate (1.0, 1.4 and 1.8 per second) and lengths vary by ±50%, so requests overlap the way real traffic does. That should show whether 8192 really freezes the stream and whether 512's first-word advantage survives.
