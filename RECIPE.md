# RECIPE — DSv4.1-Flash-1214 rung B (EXL3 hybrid on the domrockt stack)

Working config as of 2026-12-19, thread #2. This is the exact, verified
configuration — every piece below ran green end-to-end (quality 22/22,
32k + 1M context PASS, ladder c64 224.2 tok/s 64/64 ok).


## Provenance & reproduction notes (for a fresh clone)

- **Base image**: built from the public `domrockt/dsv41-sm80-hostkv` repo (their
  Dockerfile pins the canoziia base `ghcr.io/canoziia/vllm-sm80@sha256:048c1bfe…`
  and applies their sha-gated patch groups). Build their image first, tag it
  `dsv41-sm80-hostkv:latest`, then build this repo's Dockerfile.
- **The port**: `vllm_sm80_port/` + `csrc/` in this repo are the complete build
  context (branch `exl3-port` state, adaptation of Morrowmake's `vllm_sm80`
  EXL3 package onto the canoziia tree). The 2 files under `vllm_edits/` are
  byte-verified overlays for the two registered vllm files.
- **Paths**: `runb.sh` and `build-hybrid-1214.py` use this box's layout
  (`/home/user/dsv41-1214/models/…`, `/mnt/models/…`, `/home/user/engram-dsv41`,
  `/home/user/dsv41-dom.key`). Adapt the paths/binds to your host.
- **Inputs you must obtain**: the official 476 GB DSv4.1-Flash-1214 checkpoint
  (deepseek-ai, MIT) and the EXL3-2.9bpw export (Mia-AiLab, MIT, 197 GB —
  `exl3_k_map.json` + `encoding/` included). The Engram tables come from the
  official checkpoint via domrockt's `prepare-engram.sh` (190 GiB page-aligned
  shards → Intel SATA SSD or NVMe).
- **Licensing**: the port carries Morrowmake's `vllm_sm80` EXL3 package
  (check their repo license) + exllamav3-derived kernel structure; the vllm
  edits are Apache-2.0 (upstream vLLM); the checkpoints are MIT.
- **Host prerequisites**: docker 29.x, NVIDIA driver 610.43.03-class, 4× SM80
  64 GB, 251 GB host RAM (the Engram hostfunc design), ~1 TB fast disk.

## Stack identity

| Piece | Value |
|---|---|
| Image | `dsv41-exl3-rungb:v9` (built on `.60`, Dockerfile in `~/exl3-rungb/`) |
| Base | `dsv41-sm80-hostkv:latest` (domrockt stack: base + their sha-gated patches) |
| Overlay | `vllm_sm80_port/` package (EXL3 port) + 2 edited vllm files |
| Extension | `_exl3_C.abi3.so` compiled in-image (SM 8.0, CUDA 13.2) |
| Port source | `.53:~/projects/audit-path-b/canoziia-vllm` branch `exl3-port` (7+ commits) |
| Model dir | `/home/user/dsv41-1214/models/DeepSeek-V4.1-Flash-1214-hybrid-exl3-fp8-1214` |

## Model dir layout (hybrid)

- 190,545 tensors: experts (188,928) from `DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw`
  (EXL3 packed: .trellis/.suh/.svh/.mul1), everything else (1,617) from the
  official 1214 checkpoint (fp8 linears + bf16 norms/embed/head/vision).
- 90 shard SYMLINKS with container-side targets: 48 → `/models/DeepSeek-V4.1-Flash-1214/…`
  (the domrockt mount), 42 → `/models/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw/…`
  (needs its own bind at launch), 0 `.engram.embed` keys (the engine's table
  store reads them from `/engram-shm`).
- `config.json` = official 1214 + the hybrid `quantization_config`
  (`quant_method: exl3` + 54 `module_quantization.rules` +
  `non_routed_quantization: deepseek_v4_fp8`).
- Builder: `.60:/home/user/build-hybrid-1214.py` (idempotent, refuses overwrite).

## Image build

```
cd ~/exl3-rungb   # context: Dockerfile + vllm_sm80_port/ + csrc/ + vllm_edits/
nohup env MAX_JOBS=16 docker build -t dsv41-exl3-rungb:v9 . > build.log 2>&1 &
```

- Layer order keeps the extension build cached across package-only changes.
- The base toolkit is TRIMMED (no cusparse/cublas/cusolver headers): the
  Dockerfile stages ONLY those header families from torch's
  `nvidia/cu13/include` into a `CPATH` dir — its bundled `cccl/`+`crt/` clash
  with nvcc 13.2. Do not expose the whole wheel include dir.
- The 2 edited vllm files were byte-verified against the base tree
  (sha256 vs canoziia 61145df) before overlaying.

## Launch (all fixes baked into `runb.sh`)

```
cd ~/exl3-rungb && nohup bash runb.sh > launch.log 2>&1 < /dev/null &
```

Captured docker command (from domrockt `launch.sh dry-run` + edits), critical
env/args beyond the domrockt defaults:

- `VLLM_EXL3_HYBRID=1` — the per-module quant router (else the hybrid config is refused)
- `VLLM_EXL3_FAST_LOAD=1` — plain-tensor loads skip the 138k expert params per call
- `--load-format exl3` — the manifest-driven loader
- `--mm-encoder-tp-mode data` — the port's launch-contract gate
- `VLLM_DSV41_OFFLOAD_VISION_EMBED=0` — rung B has the VRAM; =1 collides with
  the loader's CUDA-ownership check
- Binds: hybrid dir (ro) + EXL3 shard dir → `/models/…-EXL3-2.9bpw` (ro) +
  official dir → `/models/DeepSeek-V4.1-Flash-1214` (ro) + engram → `/engram-shm`
- domrockt defaults kept: HOST_KV=1, RESIDENT_TOKENS=672000, MAX_NUM_SEQS=20,
  spec-decode dspark 5 tokens, API 127.0.0.1:8323

## Verification ladder (in order)

1. CPU preflight (no GPU): `_exl3_C.abi3.so` present; `get_quantization_config('exl3')`
   → Exl3Config; `LoadConfig(load_format='exl3')` → Exl3ModelLoader;
   `ensure_extension()` + `torch.ops._exl3_C` registered.
2. Boot ~14-20 min (first boot compiles CuTe DSL JITs; later boots reuse caches).
3. `/health` on 8323 → smoke completion (`enable_thinking: false`).
4. Full bench: `MidasMining/llm-bench` run_all / parallel / context legs.

## Measured (final adopted config: seqs=64 + MOE_V2=1 + spec-3, adaptive off)

- Quality 22/22 (100.0%) — re-verified on all four config variants
- 32k context PASS; 1M needle PASS (found=True)
- Sequential: 150.4 tok/s (2450-tok generations, DSpark spec-3)
- Parallel ladder: c8 246.2 / **c16 341.1 (peak, 2.27×)** / c32 245.4 /
  c64 238.9 tok/s — all 100% ok, p50 TTFT ≤ 1.8 s through c16
- SojMMLU-30 (thinking on, 64k budget, author's protocol): 90/90 across
  v1+v2+v3 — see `results/sojmmlu-*-thinking64k.json`
- KV 5,740,578 tokens device-side = 5.47× concurrent 1M seats
  (8.26 GiB host pool; device reserve 2.66 GiB/rank)

### Config evolution (bench history in `results/llm-bench/`)

| Config | seq | c8 | c16 | c32 | c64 |
|---|---|---|---|---|---|
| base (spec-5, MOE_V2=0) | 71.3 | 115.2 | 150.7 | 205.3 | 224.2 |
| + MOE_V2=1 | 139.2 | 228.7 | 289.9 | 232.1 | 225.3 |
| **final (+ spec-3)** | **150.4** | **246.2** | **341.1** | **245.4** | **238.9** |


## Known issues

- **Post-stop-cycle IOMMU wedge**: after ANY unclean container teardown, the
  next GPU boot stalls (40 AMD-Vi IO_PAGE_FAULTs vs 9 on clean boots — count
  is the marker). Fix: reboot before the next boot. Reboots clear it every time.
- seqs=64 + the workspace13-pad fix REQUIRED (in the port, exl3-port HEAD):
  without it, concurrent shapes trip `Workspace is locked…` asserts.
- py-spy is the boot debugger (install into the container; dump + `--native`).
