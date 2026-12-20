"""Build the 1214 EXL3-fp8 hybrid serving dir (template: the 1017-sourced dir).

Key resolution: every tensor of the 1017 template's index is re-sourced from
the 1214 checkpoints — expert tensors (.ffn.experts.*) from the EXL3-2.9bpw
export, everything else from the official 1214 checkpoint. Engram tables stay
out (the engine's table store reads them). Shard basenames are unique across
the two sources (48-of vs 45-of totals), so links keep source names.
"""
import json, os, shutil, sys
from pathlib import Path

BASE = Path("/home/user/dsv41-1214/models")
OFFICIAL = BASE / "DeepSeek-V4.1-Flash-1214"
EXL3 = BASE / "DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"
TEMPLATE = BASE / "DeepSeek-V4.1-Flash-1214-hybrid-exl3-fp8"
OUT = BASE / "DeepSeek-V4.1-Flash-1214-hybrid-exl3-fp8-1214"

# container-side paths (the rung-B container mounts these under /models)
CONTAINER_OFFICIAL = "/models/DeepSeek-V4.1-Flash-1214"
CONTAINER_EXL3 = "/models/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"

if OUT.exists():
    sys.exit(f"refusing to overwrite existing {OUT}")

tpl_idx = json.load(open(TEMPLATE / "model.safetensors.index.json"))["weight_map"]
exl_idx = json.load(open(EXL3 / "model.safetensors.index.json"))["weight_map"]
off_idx = json.load(open(OFFICIAL / "model.safetensors.index.json"))["weight_map"]

OUT.mkdir()
weight_map = {}
missing, files_off, files_exl = [], set(), set()
for key in sorted(tpl_idx):
    if ".ffn.experts." in key:
        src_idx, src_dir, cont = exl_idx, EXL3, CONTAINER_EXL3
        tag = "exl3"
    else:
        src_idx, src_dir, cont = off_idx, OFFICIAL, CONTAINER_OFFICIAL
        tag = "official"
    if key not in src_idx:
        missing.append(key)
        continue
    shard = src_idx[key]
    weight_map[key] = shard
    (files_off if tag == "official" else files_exl).add(shard)
    link = OUT / shard
    if not os.path.lexists(link):
        os.symlink(f"{cont}/{shard}", link)

if missing:
    shutil.rmtree(OUT)
    sys.exit(f"MISSING {len(missing)} keys, e.g. {missing[:5]}")

json.dump({"metadata": {"format": "hybrid-build/1",
                        "export": str(EXL3), "sources": [str(OFFICIAL)],
                        "exl3_modules": "^(layers|mtp)\\.\\d+\\.ffn\\.experts(\\.|$)",
                        "drop": "\\.engram\\.embed\\.",
                        "method": "deepseek_v4_fp8",
                        "template": str(TEMPLATE)},
           "weight_map": weight_map},
          open(OUT / "model.safetensors.index.json", "w"))

# config.json: official 1214 + the template's hybrid quantization_config
cfg = json.load(open(OFFICIAL / "config.json"))
cfg["quantization_config"] = json.load(open(TEMPLATE / "quantization_config.json"))
json.dump(cfg, open(OUT / "config.json", "w"), indent=2)
shutil.copy2(TEMPLATE / "quantization_config.json", OUT / "quantization_config.json")
for f in ["tokenizer_config.json", "tokenizer.json", "chat_template.jinja"]:
    if (OFFICIAL / f).exists():
        shutil.copy2(OFFICIAL / f, OUT / f)

eng = sum(1 for k in weight_map if ".engram.embed" in k)
exp = sum(1 for k in weight_map if ".ffn.experts." in k)
print(f"tensors={len(weight_map)} (template {len(tpl_idx)}) "
      f"experts={exp} engram={eng} links: {len(files_off)} official + {len(files_exl)} exl3")
print("OK" if len(weight_map) == len(tpl_idx) and eng == 0 else "MISMATCH")
