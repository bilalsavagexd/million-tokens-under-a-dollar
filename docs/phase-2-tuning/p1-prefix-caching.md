# Phase 2, part 1: prefix caching

**Short answer:** when many requests start with the same text (a system prompt, say), vLLM can skip re-reading that shared start and reuse the work it already did. On my T4, with half of every prompt shared, that cut the slowest first-token waits at 32 concurrent requests from 12.4 s to 3.0 s and brought the cost from $0.72 to $0.55 per million output tokens. At 16 concurrent requests it's $0.64 with a 1.9 s p95 wait, which is the first setup in this project that is both under a dollar and reasonably fast.

The catch: it only helps if the shared text is at the very start of the prompt. That makes this mostly a lesson about how to write prompts, not about a setting, because vLLM already has prefix caching on by default.

## Goal

Measure how much prefix caching helps when requests share the start of their prompt, and understand why it works, so I know when to rely on it and how to write prompts that benefit from it.

I'll be honest: I ran this experiment before I understood it. The numbers came back better and I couldn't explain why. So this page starts with the theory, from the basics, and then gets to the results.

## The theory, from the basics

### What a cache is

A cache is a place where you keep the result of some work so you don't have to do the work again. Your browser caches images so a page loads faster the second time. A DNS resolver caches the IP address for a name so it doesn't ask again every time.

Every cache has the same three questions:

1. **What's stored?** The result of the expensive work.
2. **How do you find it?** Some key that identifies "the same work".
3. **What happens when it's full?** Something old gets thrown out (usually the least recently used).

### The KV cache, a quick recap

When a model reads a prompt, it turns every token into a pair of vectors called a **key** and a **value** (the "KV"). Think of them as the model's notes on that token: what it is, and what it means in this sentence. To write each new word, the model looks back over all the notes so far.

Reading the prompt and making those notes is the **prefill** step. It's the work that happens before the first word appears, so it's most of the **time to first token (TTFT)**. Writing the answer one token at a time is the **decode** step.

vLLM keeps these notes in GPU memory, in the KV cache. On my T4 there's room for about 39,000 tokens of notes, shared across every request running at the same time ([Phase 1](../phase-1-baseline/p2-serving-and-benchmark.md)).

### The waste

Picture a chatbot where every request starts with the same 256-token system prompt ("You are a helpful support assistant for...") and then has the user's own question.

Without prefix caching, every single request makes its own notes on that system prompt from scratch. A hundred users means the GPU reads the same paragraph a hundred times and produces a hundred identical sets of notes.

![Without prefix caching every request reads the system prompt; with it, only the first one does and the rest reuse its notes](images/prefix-caching-without-vs-with.png)

### Prefix caching

Prefix caching fixes that. The first request reads the system prompt and vLLM keeps its notes. When the next request starts with exactly the same tokens, vLLM finds those notes and reuses them. It only has to read the part that's new, the user's question.

Using the three cache questions:

| Question | Answer for prefix caching |
|---|---|
| What's stored? | The KV notes for the start of a prompt |
| How do you find it? | By the exact tokens at the start of the prompt |
| What happens when it's full? | The least recently used notes are thrown out to make room |

Less reading means less prefill work, so the first token comes sooner. And because the reused notes are shared instead of copied, they take less room in the cache, so more requests fit at once.

### Why only the start of the prompt

This was the part I didn't get at first. Why can't vLLM reuse any repeated text, wherever it appears?

Because each token's notes depend on **every token before it**. The model's note on the word "Translate" in "Hello, my name is Ali. Translate this" is different from its note on "Translate" in "Hello, my name is Sara. Translate this", because the model read a different name first.

So two prompts can share notes from the first token up to the first token that differs, and nothing after it. Even if the rest of the text is identical, it was read in a different context, so its notes are different.

![Two prompts share notes up to the first difference; everything after it is recomputed even if the words match](images/prefix-caching-only-the-start.png)

### How vLLM does it

vLLM doesn't look up a prompt token by token. It already stores the KV cache in fixed-size **blocks** (16 tokens each by default, the idea behind PagedAttention). For prefix caching, it gives each full block an ID, a hash, made from the tokens in that block **plus the hash of the block before it**. That second part is how "depends on everything before it" is built in: the same 16 tokens after a different start get a different hash.

When a request comes in:

```mermaid
flowchart TD
    A[New request arrives] --> B[Split the prompt into 16-token blocks]
    B --> C[Take the next block and hash it<br/>with the hash of the block before]
    C --> D{Is a block with this<br/>hash already in the cache?}
    D -- Yes --> E[Reuse it: no work for these tokens]
    E --> F{More blocks?}
    F -- Yes --> C
    D -- No --> G[Stop looking: compute this block<br/>and every block after it]
    F -- No --> H[Prefill only the rest, then start decoding]
    G --> H
    H --> I[Keep the new blocks in the cache<br/>for later requests]
```

Two details that fall out of this:

- **Only full blocks are shared.** A 250-token shared start is 15 full blocks (240 tokens); the last 10 tokens are recomputed. Not a big deal, but it's why a cache hit is never exactly the shared length.
- **Cached blocks can be evicted.** When the cache is full, blocks no request is using are thrown out, least recently used first. A system prompt that every request uses stays hot; one that's used once an hour probably won't survive.

It's on by default in current vLLM. To turn it off (which is how I got the "before" numbers) you pass `--no-enable-prefix-caching`.

### The prompt design rule

Put the fixed part first and the changing part last.

| Prompt | What gets reused |
|---|---|
| `Hello, my name is Ali. Translate this: {text}` | Only "Hello, my name is". Everything from the name on is different per user, so the instructions after it are recomputed every time. |
| `Translate this into French. Keep the tone. Reply with the translation only.` then `User: Ali` then `{text}` | All of the instructions. Only the name and the text are new. |

The same goes for anything you'd put in a prompt: the date, the user's name, a request ID. If it changes per request and sits near the top, it breaks the cache for everything below it. Move it down.

## Checking my understanding

Before writing this up, I answered a few questions to check I actually understood it. My answers, and what I had to fix:

**What does prefix caching save?**
> "The starting of the message or prompt, like the system prompt."

Right, with one correction: it doesn't save the text, it saves the model's notes on the text (the KV cache). The text is cheap; reading it is what costs GPU time.

**Why does it only work for the start?**
> "Because the start of the prompt is basically something that is constantly repeating."

That's why it's *useful* at the start, but not why it *only works* there. The real reason is that every token's notes depend on all the tokens before it. Once two prompts differ, everything after the difference has different notes, even if the words are the same.

**How would I rewrite "Hello, my name is Ali. Translate this: ..." to get more reuse?**
> "I would have kept 'hello my name is' as something like a system prompt."

Close. "Hello, my name is" is already shared. The problem is that the name comes before the instructions, so the instructions are never reused. Move the name below the instructions, as in the table above.

## The experiment

### Setup

Same machine and model as the [Phase 1 baseline](../phase-1-baseline/p2-serving-and-benchmark.md): g4dn.xlarge (Tesla T4, $0.526/hour), `Qwen/Qwen3-8B-AWQ`, `--max-model-len 16384`, `--gpu-memory-utilization 0.90`.

To keep the total the same as Phase 1 (512 input tokens and 256 output tokens per request), each prompt is **256 shared tokens followed by 256 random tokens**. The shared part plays the role of a system prompt; the random part is the user's question.

Two runs, everything else identical:

```bash
# Before: caching off
vllm serve Qwen/Qwen3-8B-AWQ --host 127.0.0.1 --port 8000 --dtype half \
  --max-model-len 16384 --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching

INPUT_LEN=256 BENCH_EXTRA_ARGS="--random-prefix-len 256" \
  scripts/bench_sweep.sh Qwen/Qwen3-8B-AWQ prefix-off ~/results/prefix-off

# After: caching on (vLLM's default), restart the server without the flag
INPUT_LEN=256 BENCH_EXTRA_ARGS="--random-prefix-len 256" \
  scripts/bench_sweep.sh Qwen/Qwen3-8B-AWQ prefix-on ~/results/prefix-on
```

`--random-prefix-len 256` makes the benchmark put the same 256 tokens at the start of every request; `INPUT_LEN=256` is the random part after it.

### Results

Output throughput is in tokens per second. Cost assumes the server is kept busy at that concurrency ([how to read it](../phase-1-baseline/p2-serving-and-benchmark.md#how-to-read-the-cost-numbers)).

| Concurrency | Throughput off | Throughput on | p95 TTFT off | p95 TTFT on | $/1M off | $/1M on |
|---|---|---|---|---|---|---|
| 1 | 37.5 | 38.4 | 0.97 s | 0.85 s | $3.90 | $3.81 |
| 4 | 104.7 | 113.0 | 1.62 s | 0.93 s | $1.40 | $1.29 |
| 8 | 146.7 | 170.9 | 3.18 s | 1.45 s | $1.00 | $0.86 |
| 16 | 180.6 | 227.6 | 5.64 s | 1.89 s | $0.81 | **$0.64** |
| 32 | 202.1 | 265.2 | 12.36 s | 2.98 s | $0.72 | **$0.55** |

![p95 time to first token and cost per million output tokens, caching off vs on, at each concurrency level](images/prefix-caching-results.png)

> These charts and the table were made from the summary output of `summarize_bench.py`. The raw JSON files are going into `benchmarks/results/` and I'll regenerate both from them with `scripts/plot_compare.py`.

## Reading the numbers

**The slow tail is where it shows.** p95 TTFT is the wait that 1 user in 20 gets. At 32 concurrent requests it went from 12.4 s to 3.0 s, 76% less. The median (p50) TTFT dropped by roughly 40 to 50% at every level from 4 up. Waits get long when requests queue behind each other's prefill; cut the prefill in half and the queue drains much faster.

**Concurrency 1 barely moves.** With one request at a time there's no queue, and reading 256 tokens on a T4 only takes a fraction of a second anyway. Prefix caching saves real time when many requests are waiting, not when one is.

**It got faster at writing too.** Time per output token at 32 dropped about 22%. Less prefill work means fewer decode steps get slowed down by someone else's prompt being read in the same batch.

**And cheaper.** Throughput at 32 went up 31% (202 to 265 tokens/s), so the same hour of GPU produces more tokens: $0.72 to $0.55 per million.

**The new sweet spot is 16.** At concurrency 16 with caching, cost is $0.64 and the p95 wait is 1.9 s. That beats the Phase 1 baseline at 32 on both cost and waiting. It's the first point in this project where "under a dollar" and "feels fast" are both true.

**The "off" run is a good control.** With caching off, the numbers match the Phase 1 baseline to within 1 to 2%, which is what you'd expect: same machine, same model, same total prompt length. So the improvement comes from caching, not from a different machine or a lucky run.

## Caveats

- **Half the prompt shared is generous.** Real traffic might share 10% or 90%. The more is shared, the bigger the win; with nothing shared, there's no win at all.
- **Every request shares the same prefix.** A real service might have a few different system prompts competing for cache space. With limited memory, as on the T4, some would get evicted.
- **It's on by default.** I didn't "turn on" an optimisation; I turned it off to see what it was doing. The practical lesson is the prompt design rule, not a flag.
- **Concurrency 1 is noisy.** Only 10 requests in that round, so the p95 there is close to the slowest single request.
- **vLLM version.** The sweep script now saves it next to the results; I'll add it here once the raw files are committed.

## Next

Phase 2, part 2: `--max-num-batched-tokens`, how big a chunk of prompt vLLM reads per step, and how that trades first-token wait against streaming speed.
