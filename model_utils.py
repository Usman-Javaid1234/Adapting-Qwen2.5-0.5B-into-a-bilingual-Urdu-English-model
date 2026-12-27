"""
Loading any model of the project the same way:
  - a Hub ID                     Qwen/Qwen2.5-0.5B, Qwen/Qwen2.5-0.5B-Instruct
  - a merged model folder        runs/sft_cpt/merged, runs/cpt_u75_20M/merged
  - a run folder                 runs/cpt_u75_5M   (uses merged/ if present, else adapter/)
  - a LoRA adapter folder        runs/cpt_u75_5M/adapter  (base + adapter, merged in memory)
"""
import json
import os

import torch

BASE_ID = "Qwen/Qwen2.5-0.5B"


def resolve(path):
    """Run folder -> its merged/ or adapter/ subfolder; anything else unchanged."""
    if os.path.isdir(path) and not os.path.exists(os.path.join(path, "config.json")) \
            and not os.path.exists(os.path.join(path, "adapter_config.json")):
        for sub in ("merged", "adapter"):
            if os.path.isdir(os.path.join(path, sub)):
                return os.path.join(path, sub)
    return path


def device_and_dtype():
    if torch.cuda.is_available():
        return "cuda", (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    return "cpu", torch.float32


def load_model(path, device=None, dtype=None):
    """Return (model, tokenizer) ready for inference (eval mode, KV cache on)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev, dt = device_and_dtype()
    device, dtype = device or dev, dtype or dt
    path = resolve(path)
    adapter_cfg = os.path.join(path, "adapter_config.json") if os.path.isdir(path) else ""
    if adapter_cfg and os.path.exists(adapter_cfg):
        from peft import PeftModel
        with open(adapter_cfg, encoding="utf-8") as f:
            base = json.load(f).get("base_model_name_or_path") or BASE_ID
        model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, attn_implementation="sdpa")
        model = PeftModel.from_pretrained(model, path).merge_and_unload()
        tok_src = base
    else:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation="sdpa")
        tok_src = path
    try:
        tok = AutoTokenizer.from_pretrained(tok_src)
    except Exception:                       # e.g. a merged folder saved without tokenizer files
        tok = AutoTokenizer.from_pretrained(BASE_ID)
    model.config.use_cache = True
    return model.to(device).eval(), tok


def parse_models(items):
    """['name=path', 'path', ...] -> [(name, path)]. A bare path is named after its folder."""
    out = []
    for it in items:
        if "=" in it:
            name, path = it.split("=", 1)
        else:
            path = it
            name = os.path.basename(os.path.normpath(it)).replace("/", "_")
        out.append((name, path))
    return out


def finished_runs(prefix, runs_dir="runs"):
    """Run folders under runs/ whose name starts with prefix and that finished (not pilots)."""
    found = []
    if not os.path.isdir(runs_dir):
        return found
    for d in sorted(os.listdir(runs_dir)):
        p = os.path.join(runs_dir, d)
        cfg = os.path.join(p, "run_config.json")
        if not d.startswith(prefix) or "quick" in d or not os.path.exists(cfg):
            continue
        with open(cfg, encoding="utf-8") as f:
            if "finished" in json.load(f):
                found.append((d, p))
    return found
