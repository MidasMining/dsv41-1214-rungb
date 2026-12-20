# dsv41-1214-rungb

Serving-stack configuration for **DSv4.1-Flash-1214 rung B** — the EXL3-hybrid
port on the domrockt/canoziia SM80 base. Exact verified config, quality 22/22,
measured ladder in RECIPE.md.

## Contents

- `RECIPE.md` — the full recipe: stack identity, model-dir layout, image build,
  launch contract, verification ladder, measured numbers, known issues.
- `Dockerfile` — image build (base `dsv41-sm80-hostkv:latest` + port overlay +
  in-image `_exl3_C` extension build; trimmed-toolkit header staging).
- `runb.sh` — the captured launch command (all fix envs/args/binds baked in:
  VLLM_EXL3_HYBRID, FAST_LOAD, --load-format exl3, --mm-encoder-tp-mode data,
  OFFLOAD_VISION_EMBED=0, 3 shard binds, seqs=64 + capture ladders, MOE_V2=1).
- `vllm_edits/` — the two registered vllm files the port overlays
  (`quantization/__init__.py`, `model_loader/__init__.py`).
- `build-hybrid-1214.py` — builds the 1214 hybrid serving dir (expert tensors
  from the EXL3 export, everything else official; symlink layout + index).

## The port (EXL3 code) lives separately

Port workspace: `.53:~/projects/audit-path-b/canoziia-vllm`, branch `exl3-port`
HEAD `beb51e9` — carried EXL3 kernels + the adaptation commits
(env registration, quant-method/load-format registration, DSpark
context_wkv_proj mapping, draft-aliased params, engram-table skip,
**workspace13 pad fix** — the concurrent-shape workspace assert fix).

## Measured (final adopted config)

Quality 22/22 on all four config variants; 32k PASS; 1M needle PASS;
SojMMLU-30 90/90 (thinking on, 64k budget); sequential 150.4 tok/s;
ladder c8 246.2 / **c16 341.1 (peak)** / c32 245.4 / c64 238.9 (all 64/64 ok);
KV 5,740,578 tokens device-side = 5.47× concurrent 1M seats (HOST_KV design:
8.26 GiB host pool). Full A/B history in `results/llm-bench/`.

---

See [CREDITS.md](CREDITS.md) for the projects and people whose code this builds on — domrockt's host-KV stack, the canoziia SM80 base, Morrowmake's EXL3 package (exllamav3-derived kernels), deepseek-ai's checkpoint, Mia-AiLab's EXL3 export, and Sojun80's SojMMLU-30 benchmark.
