# Phase 0: Setup

## Goal

Prepare the repository and guardrails before spending money on GPUs.

## Done

- Repository created with an MIT license and a Python `.gitignore`.
- Folder structure for docs, benchmarks, serving, infrastructure and Kubernetes manifests.

## To do

- [ ] AWS Budgets: a monthly budget with email alerts at 50% and 80%.
- [ ] Confirm the "Running On-Demand G and VT instances" vCPU quota covers a g6.xlarge (4 vCPUs).

## Decisions

| Decision | Choice | Why |
|---|---|---|
| GPU for Phases 1 to 3 | g6.xlarge, 1x NVIDIA L4 (24 GB) | Low hourly price, enough memory for a 7 to 9B model, native FP8 support for Phase 2 |
| Model | Chosen in Phase 1 by sizing math | The choice should be a documented, reasoned decision |
