# Documentation

Each phase has its own folder. Inside, files are numbered `p1`, `p2` and so on, in the order I worked through them, so you can read a phase from top to bottom.

| Phase | Part | What it covers |
|---|---|---|
| [Phase 0: setup](phase-0-setup/) | [p1: repo and cost guardrails](phase-0-setup/p1-repo-and-cost-guardrails.md) | Repository, budget alerts, GPU choice |
| [Phase 1: baseline](phase-1-baseline/) | [p1: choosing the model](phase-1-baseline/p1-model-selection.md) | Sizing candidate models against the GPU's memory, and picking one |
| | [p2: serving and benchmarking](phase-1-baseline/p2-serving-and-benchmark.md) | Serving with vLLM, predicted vs measured memory, concurrency sweep, cost per million tokens |
| | [p3: the L4 baseline](phase-1-baseline/p3-l4-baseline.md) | Same benchmark on an L4: memory prediction, FP8 fallback, why one user is slower, saturation at 48, a benchmark bug I found and fixed |
| [Phase 2: tuning](phase-2-tuning/) | [p1: prefix caching](phase-2-tuning/p1-prefix-caching.md) | What a cache is, how vLLM reuses a shared prompt start, why prompt order matters, before and after numbers |
| | [p2: per-step token limit](phase-2-tuning/p2-chunked-prefill.md) | How vLLM splits each step between users, and what 512, 2048 and 8192 tokens per step do to first-word wait and freezes on the L4, with fixed and realistic traffic |
| | [p3: summary](phase-2-tuning/p3-summary.md) | What I tested and kept, what I skipped, the two benchmark flaws I found, and advice for tuning vLLM |

Also here:

- [journal.md](journal.md): short daily notes, including what went wrong.
- [background.md](background.md): what I learned from an earlier attempt (LLMForge) before this repo.
