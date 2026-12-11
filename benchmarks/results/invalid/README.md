# Invalid runs

Kept as evidence, not used for any result.

## l4-fp8-fixed-seed-rerun

L4 baseline rerun from 2026-12-11, made with the old sweep script, which used seed 0 for every round. Later rounds resent prompts from earlier rounds and vLLM's prefix cache served them: `server.log` shows a rolling prefix cache hit rate of 30 to 45% on prompts that should share nothing. Throughput and first-token times from concurrency 16 up are flattered as a result (for example 489 tokens/s and 1.7 s p95 TTFT at concurrency 32, against 392 tokens/s and 5.7 s in the clean run).

The clean run is in [`../l4-qwen3-8b-fp8/`](../l4-qwen3-8b-fp8/). The fix is in [`scripts/bench_sweep.sh`](../../../scripts/bench_sweep.sh): every round now uses its own seed.
