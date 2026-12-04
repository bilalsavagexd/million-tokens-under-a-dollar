# Documentation

Each phase has its own folder. Inside, files are numbered `p1`, `p2` and so on, in the order I worked through them, so you can read a phase from top to bottom.

| Phase | Part | What it covers |
|---|---|---|
| [Phase 0: setup](phase-0-setup/) | [p1: repo and cost guardrails](phase-0-setup/p1-repo-and-cost-guardrails.md) | Repository, budget alerts, GPU choice |
| [Phase 1: baseline](phase-1-baseline/) | [p1: choosing the model](phase-1-baseline/p1-model-selection.md) | Sizing candidate models against the GPU's memory, and picking one |
| | [p2: serving and benchmarking](phase-1-baseline/p2-serving-and-benchmark.md) | Serving with vLLM, predicted vs measured memory, concurrency sweep, cost per million tokens |

Also here:

- [journal.md](journal.md): short daily notes, including what went wrong.
- [background.md](background.md): what I learned from an earlier attempt (LLMForge) before this repo.
