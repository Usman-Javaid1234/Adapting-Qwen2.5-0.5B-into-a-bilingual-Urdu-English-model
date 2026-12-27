#!/usr/bin/env python3
"""
Stage 4c: generate answers to the evaluation prompts with every model, in the same chat
format and with the same system prompt (chat_format.py), greedy decoding.

Default models (missing ones are skipped with a warning):
  base      Qwen/Qwen2.5-0.5B            untouched base model
  instruct  Qwen/Qwen2.5-0.5B-Instruct   official instruction-tuned baseline
  sft_base  runs/sft_base                SFT directly on the base model   (Q2)
  sft_cpt   runs/sft_cpt                 CPT, then SFT: the final model    (Q2)

  python generate.py                                   # judged prompts + FLORES chrF set
  python generate.py --models sft_cpt=runs/sft_cpt     # just one model
  python generate.py --quick                           # 8 prompts per model, to test

Output: results/generations/<model>.jsonl, one line per prompt:
  id, set, task, lang, expected_lang, output, stopped (ended by itself or hit the length
  limit), new_tokens. Prompts already answered are skipped, so it can be rerun.
"""
import argparse
import json
import os
import time

import torch

from chat_format import render_prompt, stop_token_ids
from model_utils import load_model, parse_models

DEFAULT_MODELS = ["base=Qwen/Qwen2.5-0.5B", "instruct=Qwen/Qwen2.5-0.5B-Instruct",
                  "sft_base=runs/sft_base", "sft_cpt=runs/sft_cpt"]
MAX_NEW = {"qa": 256, "summarization": 160, "translation": 160}


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


@torch.no_grad()
def generate_batch(model, tok, prompts, max_new_tokens, stops, rep_penalty):
    texts = [render_prompt([{"role": "user", "content": p}]) for p in prompts]
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         repetition_penalty=rep_penalty, eos_token_id=stops, pad_token_id=stops[1])
    res = []
    for row in out[:, enc["input_ids"].shape[1]:]:
        ids = row.tolist()
        cut = next((i for i, t in enumerate(ids) if t in stops), None)
        stopped = cut is not None
        ids = ids[:cut] if stopped else ids
        res.append((tok.decode(ids, skip_special_tokens=True).strip(), stopped, len(ids)))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS, help="name=path ...")
    ap.add_argument("--eval-dir", default=os.path.join("data", "eval"))
    ap.add_argument("--sets", nargs="*", default=["judged", "chrf"], choices=["judged", "chrf"])
    ap.add_argument("--out", default=os.path.join("results", "generations"))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--quick", action="store_true", help="8 prompts per model")
    a = ap.parse_args()

    work = []
    if "judged" in a.sets:
        for it in load_jsonl(os.path.join(a.eval_dir, "eval_prompts.jsonl")):
            work.append(dict(it, set="judged"))
    if "chrf" in a.sets:
        for it in load_jsonl(os.path.join(a.eval_dir, "flores_chrf.jsonl")):
            work.append(dict(it, set="chrf", task="translation", lang="en" if it["direction"] == "en2ur" else "ur"))
    if not work:
        raise SystemExit(f"no prompts found in {a.eval_dir}: run make_eval_set.py first")
    if a.quick:
        work = work[:8]
        a.out = a.out + "_quick"
    os.makedirs(a.out, exist_ok=True)

    for name, path in parse_models(a.models):
        if not path.startswith("Qwen/") and not os.path.exists(path):
            print(f"{name}: {path} not found, skipping")
            continue
        out_path = os.path.join(a.out, f"{name}.jsonl")
        done = {r["id"] for r in load_jsonl(out_path)}
        todo = [w for w in work if w["id"] not in done]
        if not todo:
            print(f"{name}: all {len(work)} prompts already answered")
            continue
        print(f"{name}: loading {path} ...", flush=True)
        model, tok = load_model(path)
        stops = stop_token_ids(tok)
        t0 = time.time()
        # batches never mix tasks (different length limits); longest prompts first per task
        groups = {}
        for w in todo:
            groups.setdefault(w["task"], []).append(w)
        n_done = 0
        with open(out_path, "a", encoding="utf-8", newline="\n") as f:
            for task, items in groups.items():
                items.sort(key=lambda w: -len(w["prompt"]))
                for i in range(0, len(items), a.batch_size):
                    batch = items[i:i + a.batch_size]
                    res = generate_batch(model, tok, [w["prompt"] for w in batch], MAX_NEW[task],
                                         stops, a.repetition_penalty)
                    for w, (text, stopped, n) in zip(batch, res):
                        f.write(json.dumps({"id": w["id"], "set": w["set"], "task": task,
                                            "lang": w["lang"], "expected_lang": w["expected_lang"],
                                            "output": text, "stopped": stopped, "new_tokens": n},
                                           ensure_ascii=False) + "\n")
                    f.flush()
                    n_done += len(batch)
                    print(f"  {name}: {n_done}/{len(todo)}  ({time.time() - t0:.0f}s)", flush=True)
        print(f"{name}: done in {time.time() - t0:.0f}s -> {out_path}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
