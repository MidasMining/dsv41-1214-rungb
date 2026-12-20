# LLM-bench results — the adopted rung-B config

Source run: `dsv41-1214-exl3hyb-domrockt-tp4-64gb-v3.0` on 4× CMP 170HX 64 GB
(EPYC 7532, PCIe Gen2 x16), driver 610.43.03, 2026-12-19.
Full sweep in our llm-bench repo; the final adopted config is `seqs=64 +
MOE_V2=1 + spec-3 (adaptive off)`.

## Concurrency ladder (final config, `parallel-seqs64-spec3/`)

| Concurrency | Aggregate tok/s | Per-request tok/s |
|---|---|---|
| 1 (sequential) | 75.4 | 75.4 |
| 2 | 114.7 | 57.4 |
| 4 | 208.9 | 52.2 |
| 8 | 246.2 | 30.8 |
| **16 (peak)** | **341.1** | 21.3 |
| 32 | 245.4 | 7.7 |
| 64 | 238.9 | 3.7 |

- Long-generation sequential (2450-token prompts): **150.4 tok/s**
- Peak aggregate: **341.1 tok/s @ C=16** (2.27× sequential)
- p50 TTFT stays ≤ 1.8 s through C=16, 6.5 s at C=64

## Quality suite (`quality*/` — 4 runs, all identical outcome)

**22/22 (100.0%), zero fails** on every config variant swept:
base v1, seqs=64 re-verify, MOE_V2 re-run, spec-3 final. Long-horizon
capability tests (multi-bug code repair, numeric pipelines, retrieval).

## Raw JSONs

`parallel-seqs64-spec3/parallel_benchmark_20261219_192540.json` and
`quality-spec3/comparison_20261219_200409.json` are the final-config runs;
the other dirs preserve the A/B history (base → seqs64 → moev2 → spec3).

**Note on `quality-seqs64/comparison_20261219_145916.json` (1/22):** this is
the crashed first seqs=64 attempt — the run died mid-suite on the
`Workspace is locked` assert (the bug that led to the workspace-M floor fix
in the port). Its immediate retry (`…_150257.json`) passed 22/22. The failed
file is kept as evidence of the bug, not as a config measurement.
