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

Picked `Qwen/Qwen3-8B-FP8` as the baseline. It leaves room for about 72,000 tokens of cache. Full reasoning is in [phase-1-model-selection.md](phase-1-baseline/p1-model-selection.md).

Next: launch the L4 and get the model serving.

### Evening: the GPU wouldn't launch

Tried to launch the g6.xlarge (L4) and spent the evening learning how GPU capacity actually works on AWS.

- **First launch:** "Insufficient capacity". I assumed it was a quota problem. It wasn't. My quota for "Running On-Demand G and VT instances" in us-east-1 is 4 vCPUs, exactly what a g6.xlarge needs. Quota is what AWS lets me run; capacity is whether they have a free machine right now. Two different problems.
- **Second launch:** I SSHed in, ran `nvidia-smi`, and got "couldn't communicate with the NVIDIA driver". Instead of reinstalling drivers, I checked the instance type through the metadata service first. It was a t3.micro. The launch page had fallen back to the default type, so there was no GPU at all. The driver was fine. Lesson: check the hardware is what you think it is before debugging software.
- **Third round:** tried every Availability Zone and kept hitting capacity errors. The error message names zones by ID (use1-az1, use1-az2...), while the subnet menu shows names (us-east-1a, us-east-1b...), and AWS maps names to IDs differently for every account. So I couldn't match them by eye. Setting the subnet to "No preference" didn't help either: there were no g6.xlarge machines free anywhere in us-east-1.
- Quotas are per region, so I can't just switch to Ohio. I've requested the G-instance quota in another region as a backup.

Plan: keep retrying the L4. If it doesn't free up, fall back to a g5.xlarge (A10G). It has the same 24 GB of memory and the same quota family, twice the memory bandwidth, but no native FP8, so the model choice and sizing maths still hold.

## 2026-12-04 — Day 2: first real numbers

Gave up waiting on the L4 and A10G (no capacity, and the quota requests for other regions still hadn't come through) and launched a g4dn.xlarge with a T4 instead. Switched to the AWQ build of the same model, since the T4 can't do FP8.

The best moment today: vLLM reported 39,424 tokens of KV cache, and I'd predicted about 40,000 from the config file before launching. Same for max concurrency, 2.41x against my 2.4x. The maths I'd been struggling with yesterday actually works.

Ran my first proper benchmark: five rounds at 1, 4, 8, 16 and 32 concurrent requests. It took me a few tries to understand that `--max-concurrency` means seats at the counter, not customers, and that the total number of requests is shared across those seats.

The result: under a dollar per million output tokens from concurrency 8 up ($0.72 at 32), but by then the first word takes seconds and the stream crawls. Throughput stops paying off around 16. So on a T4 the answer to "cheap and fast?" is "pick one". Full write-up in [phase-1-baseline.md](phase-1-baseline/p2-serving-and-benchmark.md).

Also noticed TTFT jumps at concurrency 4 because identical requests arrive in synchronised waves. The queue times in the result file show it clearly. Something to fix in how I benchmark.

### Later: lost the instance

Accidentally terminated the instance instead of stopping it. The disk went with it, so the virtual environment, vLLM and the downloaded model are gone. The benchmark results were already in the repo, so nothing important was lost, but setting the machine up again by hand would take a while every time this happens.

So I turned the setup into scripts: `scripts/setup_instance.sh` installs everything on a fresh instance in one command, and `serving/serve_t4_qwen3_8b_awq.sh` starts the server with the same settings every time and keeps its log. Next time I launch one, termination protection goes on first.

### Later: prefix caching, and actually understanding it

Ran my first tuning experiment: the same sweep with prefix caching off and on, where every prompt starts with the same 256 tokens. The numbers came back much better (p95 first-token wait at 32 concurrent requests went from 12.4 s to 3.0 s, cost from $0.72 to $0.55) and I couldn't explain a single one of them.

So I stopped and went back to basics: what a cache is, what the KV cache stores, and why reuse only works for the start of a prompt. The part that finally clicked: every token's notes depend on all the tokens before it, so two prompts can only share work up to their first difference. Which means the order of a prompt matters. Fixed stuff first, changing stuff last.

Also: it's on by default. I didn't switch on an optimisation, I switched it off to see what it does. Write-up with diagrams in [p1-prefix-caching.md](phase-2-tuning/p1-prefix-caching.md).

## 2026-12-11 — the L4 arrived, and my benchmark had a bug

The L4 finally launched. Two things went wrong before it served a single request: FlashInfer failed to compile its sampling kernel because the CUDA compiler in my virtual environment (13.5) didn't match PyTorch's CUDA (13.0). I pinned the compiler packages back to 13.0 and pointed `CUDA_HOME` at them, and it compiled. Also learned that this FP8 checkpoint doesn't use the L4's FP8 tensor cores in vLLM: it's block-quantized, so vLLM falls back to Marlin and does the maths in 16-bit.

Then I reran the baseline to make sure every round used the same sampler setting, and saved the server log this time. That log showed something I didn't expect: a prefix cache hit rate of 30 to 45% on prompts that are pure random tokens. The cause was my sweep script. It never set a seed, so every round used seed 0 and resent prompts from earlier rounds, and vLLM served them from cache. The results looked better than the GPU really is, and two runs could differ just because of what was left in the cache.

Fix: every round now gets its own seed. Lesson: when a number looks too good, check the server's view of what happened, not just the client's. Saving the server log next to the results is now part of every run.

### Later: the clean L4 baseline

Reran with the fixed script and checked the server log while it ran: 0.0% cache hits from start to finish. The L4 is slower than the T4 for one user (it reads twice the bytes of weights per token), nearly twice as fast at 32, saturates around 48, and costs $0.80 per million output tokens at 16 users with a 2.8 s worst-case first word. Also spotted the next problem: from 16 users up, 1 in 100 gaps between tokens is a freeze of up to 0.8 s. That's what Phase 2 part 2 is about. Write-up: [p3-l4-baseline.md](phase-1-baseline/p3-l4-baseline.md).

### Later: tokens per step, and a benchmark that lies

Tested the per-step token limit at 512, 2048 and 8192 on the L4. 512 cut the worst stream freezes from 0.8 s to 0.25 s and, to my surprise, halved the typical wait for the first word, for 1 to 3% less throughput. Reading prompts one after another gets most people started sooner than reading them all together.

8192 looked perfect for freezes, and that was the benchmark: identical requests at fixed concurrency all finish together and arrive together, so the big round happened while nobody was streaming. Real users don't arrive in waves. Added an open-loop benchmark (random arrivals, varied lengths) to test it properly. Write-up: [p2-chunked-prefill.md](phase-2-tuning/p2-chunked-prefill.md).

## 2026-12-16 — the realistic test

Couldn't start the L4 in its usual zone, so I made an image of it to move it if needed (the first snapshot took over 30 minutes), then it started after all. Ran the per-step token limit again with random arrivals and varied lengths. This time the theory held: 512 has the smallest freezes but a slower first word, 8192 the biggest freezes as traffic grows, and 2048 is the best all-rounder. The surprises from the first test were the test's synchronised waves, not the setting. Also found the "512 leaves less memory" puzzle doesn't reproduce: vLLM's startup memory measurement varied between runs.

Spent a while on what the KV cache actually holds: for every token, the model keeps its keys and values from all 36 layers, 73,728 numbers, 144 KiB at 2 bytes each, so it never has to re-read the prompt. "Hello I am Bilal" is 5 tokens (`Hello`, ` I`, ` am`, ` Bil`, `al`), about 720 KiB of cache.

## 2026-12-17 — wrapping up Phase 2

Decided to skip the 4-bit and FP8 KV cache experiments for now and close Phase 2. Honest summary: the defaults were already right for this workload, and most of the work was making the benchmark trustworthy. Two flaws found and fixed (repeated prompts, lockstep requests), and the habit of saving and reading the server log with every run. Write-up: [p3-summary.md](phase-2-tuning/p3-summary.md). Next: Phase 3, Terraform and monitoring.
