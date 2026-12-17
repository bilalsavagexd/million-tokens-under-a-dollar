# Phase 2, part 3: what tuning taught me

**Short answer:** for this model, GPU and kind of traffic, vLLM's defaults were already close to right. The biggest wins weren't flags: they were writing prompts so their fixed part comes first (prefix caching), and building a benchmark that doesn't lie. I found two flaws in my own benchmark along the way, and both changed the conclusions.

## Goal

Phase 2 asked: which vLLM settings make the L4 cheaper or faster for this workload (512 tokens in, 256 out), and what does each one cost?

## What I tested

| Part | Setting | What it does | Result | Kept |
|---|---|---|---|---|
| [p1](p1-prefix-caching.md) | Prefix caching (on by default) | Reuses the notes for a prompt start that's identical to an earlier one | On the T4, with half of every prompt shared: worst first-word wait at 32 users 12.4 s → 3.0 s, cost $0.72 → $0.55. The "on" numbers are flattered by a benchmark bug (see below) | On, as by default. The lesson is prompt design: fixed part first, changing part last |
| [p2](p2-chunked-prefill.md) | `--max-num-batched-tokens` (default 2048 here) | How many tokens the GPU handles in one step | With realistic traffic: 512 gives the smallest stream freezes (257 against 380 ms at 1.8 requests per second) but a slower first word; 8192 has no upside | 2048, the default. 512 only if smooth streaming matters more than the first word |

## What I didn't test, and why

| Idea | Why it's interesting | Status |
|---|---|---|
| 4-bit weights (AWQ) on the L4 | With few users, speed depends on bytes of weights per token: half the bytes should mean up to ~1.5x faster for one user | Skipped for now. Needs a quality check alongside the speed test |
| FP8 KV cache (`--kv-cache-dtype fp8`) | Halves the notes per token (144 → 72 KiB), so about twice as many tokens fit (69,632 → ~139,000) | Skipped. On this workload the cache was never full, so it would mainly matter for longer conversations |
| Prefix caching, redone on the L4 | Gives an honest number with the fixed benchmark | Skipped. The direction of the result isn't in doubt, only its size |

These are good follow-ups if I come back to tuning.

## The two benchmark flaws I found

Both made results look better or different than they really were, and neither showed up in the client's numbers alone.

**1. The same prompts every round.** My sweep script never set a random seed, so every round reused prompts from earlier rounds, and vLLM served them from its prefix cache. The server log showed a 30 to 45% cache hit rate on prompts that should share nothing. Fix: a different seed for every round. Lesson: **save the server log with every run and read it.** ([details](../phase-1-baseline/p3-l4-baseline.md#how-i-benchmarked))

**2. Requests marching in lockstep.** A fixed number of users sending identical requests means everyone finishes together and the next batch arrives together. That made a limit of 8192 look freeze-free and 512 look twice as fast to the first word. Neither held up with random arrivals and varied lengths. Fix: a second benchmark, [`bench_rate.sh`](../../scripts/bench_rate.sh). Lesson: **test with traffic that looks like the real thing, or at least know how yours differs.** ([details](p2-chunked-prefill.md#8192-looks-best-for-freezes-and-thats-the-benchmark-fooling-me))

## What I'd tell someone tuning vLLM for the first time

1. **Start with the defaults and a baseline you trust.** Most of my Phase 2 time went into making the measurements right, not into changing settings.
2. **Decide what "good" means before tuning.** "p99 gap under 300 ms and p95 first word under 1 s" picks a setting. "Best numbers" doesn't, because every setting wins on something.
3. **Change one thing at a time,** with a freshly restarted server, the same prompts and the same sampler.
4. **Look at tails, not averages.** Average streaming speed hid freezes of almost a second; the p99 gap between tokens showed them.
5. **Prompt design is a tuning knob.** A shared system prompt at the start of every request did more than any flag.

## Where this leaves the project question

The L4 serves a million output tokens for **$0.80 at 16 concurrent requests** (2.8 s worst-case first word) and **$0.46 at 48**, with the default settings. With a shared system prompt and caching, it should do better. All of that assumes the GPU is never idle, which a real service can't guarantee. Phase 3 adds the monitoring to see real usage, and Phase 4 adds autoscaling to stop paying for idle time.

## Next

Phase 3: the GPU instance as code (Terraform) and dashboards for vLLM's own metrics (Prometheus and Grafana).
