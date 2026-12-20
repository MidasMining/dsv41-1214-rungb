# Credits & Provenance

This repo is an adaptation/composition of several projects. What we built on top of each, and where their code lives in this tree:

## domrockt — `dsv41-sm80-hostkv`
**The foundation everything runs on.** The serving stack: the host-KV offload design (`HOST_KV=1`, engram tables, `prepare-engram.sh`), the sha-gated patch groups on the vLLM tree, the DSpark draft integration, and the model-dir layout. Our `Dockerfile` builds FROM their image; `runb.sh` launches their engine with our EXL3 layer added.
- Repo: public `domrockt/dsv41-sm80-hostkv` (base image pinned `ghcr.io/canoziia/vllm-sm80@sha256:048c1bfe…` inside their Dockerfile)

## canoziia — SM80 vLLM base
The vLLM build for SM80 (CMP 170HX-class) that domrockt pins; the model files in our tree (`vllm/models/deepseek_v41/…`) descend from this base.

## Morrowmake — `vllm_sm80` EXL3 package
The code our port adapts: `vllm_sm80_port/kernels_exl3/{quant,loader,ops,utils}.py` and `csrc/exl3/` are carried from Morrowmake's CMP 170HX vLLM build (EXL3 MoE method against the official `RoutedExperts` dispatch, Exl3Config/Exl3Experts, the EXL3 extension source). Our changes: import-path rewrites, `require_cuda_parameters(skip=file_backed)`, the DSpark `context_wkv_proj` members mapping, and the workspace-M floor fix — see the commit history.

## AlexBrandes / turboderp — exllamav3, EXL3
The EXL3 quantization format and the kernel architecture the `csrc/exl3` sources derive from (dequant-to-INT8 marlin-style operands).

## upstream vLLM — Apache-2.0
The engine itself; the two files under `vllm_edits/` are overlays on upstream-licensed vLLM registration files.

## deepseek-ai — DeepSeek-V4.1-Flash-1214
The official checkpoint (MIT) that the hybrid dir is built from; non-expert weights load verbatim.

## Mia-AiLab — EXL3-2.9bpw export
The 197 GB EXL3 2.9bpw routed-expert export (`exl3_k_map.json` + `encoding/`) that supplies the quantized expert matrices.

## Sojun80 — SojMMLU-30 v1
The benchmark in `results/` is Sojun's SojMMLU-30 (SojBench-30) — a 30-question capability screen for repeatable deployment/quantization comparisons, run per his protocol (thinking on, 64k budget, strict parsing). All 90/90 scores in `results/` were produced on our box with his runner.
- Repo: https://github.com/Sojun80/SojMMLU-30v1

## MidasMining — this port
The EXL3-hybrid adaptation (branch history in this repo), the hybrid dir builder (`build-hybrid-1214.py`), the workspace-size fix, the MOE_V2/spec-3 tuning, the validation sweeps (22/22 quality, SojMMLU 90/90), and the recipe/documentation. Results in `results/` measured on 4× CMP 170HX (EPYC 7532, PCIe Gen2 x16), driver 610.43.03.

## Licensing summary
- `vllm_edits/` — Apache-2.0 (upstream vLLM)
- Checkpoints — MIT (deepseek-ai, Mia-AiLab)
- `vllm_sm80_port/` + `csrc/` — carried from Morrowmake's build; see their repo for the current license text
- SojMMLU-30 questions/runner — Sojun80's repo, per its own license
