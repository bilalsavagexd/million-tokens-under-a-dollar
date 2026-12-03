# Journal

Short notes from each working day: what I did, what I measured, what broke, and what I learned.

## 2026-12-03 — Day 1: starting over, properly this time

I'm a DevOps engineer trying to move into AI infrastructure, and I want to land a job in that space in 2027. I nearly bought a course on scaling web apps, then realised the hard problems in LLM serving are different: GPU memory, the KV cache, token streaming, and cost per million tokens instead of cost per request. So I'm building the project I wish that course had.

The question I want to answer: can a self-hosted open model serve a million tokens for under a dollar and still feel fast? I don't know the answer yet. That's the point.

What I did today:

- Created this repo, set up the folder structure and wrote down the plan (see the README roadmap).
- Set a monthly AWS budget with alerts at 50% and 80%. GPUs left running are the easiest way to waste money, so this went in before anything else.
- Picked the GPU for the first phases: a g6.xlarge with an NVIDIA L4 (24 GB). It's cheap, fits a 7 to 9B model, and supports FP8, which I want to test later.

A bit of history: this isn't my first try. A few months ago I worked through a project I called LLMForge, where I served a small model with vLLM on a T4, benchmarked it, and put a FastAPI gateway in front of it. None of that code survived, so I'm starting clean here. What did survive is what I learned, and I've written the useful parts down in [background.md](background.md).

Next: Phase 1. Choose the model using actual sizing math instead of picking whatever's trending.

### Later the same day: picking the model

Spent the afternoon sizing models against the L4 instead of guessing. I set myself a rule (weights under 11 GB, so there's room left for the KV cache) and went through Qwen, Llama, Mistral and Z.ai.

I got the maths wrong twice before it clicked. First I used bytes per weight parameter in the KV cache formula, but the cache has its own precision (BF16 by default) even when the weights are FP8. Then I confused "tokens that fit" with the model's context length. One is how much a single request can hold; the other is the whole cache shared by everyone at once.

Picked `Qwen/Qwen3-8B-FP8` as the baseline. It leaves room for about 72,000 tokens of cache. Full reasoning is in [phase-1-model-selection.md](phase-1-model-selection.md).

Next: launch the L4 and get the model serving.
