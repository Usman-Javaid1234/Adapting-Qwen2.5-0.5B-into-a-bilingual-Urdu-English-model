#!/usr/bin/env python3
"""
Stage 4a: perplexity (PPL) and bits per byte (BPB) on the held-out Urdu and English
validation pools (data/cpt/urdu_val.bin = your val.txt, data/cpt/en_val.bin = FineWeb-Edu).

Answers "PPL before and after CPT" and Q1 (does more Urdu help Urdu and hurt English?).

  python eval_ppl.py                       # base + every finished CPT run in runs/
  python eval_ppl.py --with-sft            # also the SFT models and Qwen2.5-0.5B-Instruct
  python eval_ppl.py --models base=Qwen/Qwen2.5-0.5B main=runs/cpt_u75_20M
  python eval_ppl.py --quick               # 20 blocks per language, to test the setup

Models already in results/ppl.json are skipped (add --force to measure again), so the
script can be rerun after new runs finish.

PPL = exp(mean loss per token). It depends on the tokenizer, which is the same (Qwen's) for
every model here. BPB = loss / ln 2 / (bytes per token) does not depend on the tokenizer, so
it can also be compared with other work.

Output: results/ppl.json, results/ppl.md (table with the change against the base model)
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from cpt_data import load_pool
from model_utils import BASE_ID, finished_runs, load_model, parse_models


@torch.no_grad()
def pool_loss(model, pool, max_blocks, batch_size, device):
    """Mean next-token loss (nats) over the first max_blocks blocks of a pool."""
    n = min(len(pool), max_blocks) if max_blocks else len(pool)
    total, count = 0.0, 0
    for i in range(0, n, batch_size):
        x = torch.from_numpy(pool[i:i + batch_size].astype("int64")).to(device)
        logits = model(input_ids=x).logits
        for b in range(x.shape[0]):          # one row at a time keeps the float32 copy small
            lo = logits[b, :-1].float()
            total += F.cross_entropy(lo, x[b, 1:], reduction="sum").item()
            count += x.shape[1] - 1
        del logits
    return total / count, count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=None, help="name=path ... (default: discover)")
    ap.add_argument("--with-sft", action="store_true", help="also SFT runs and the Instruct model")
    ap.add_argument("--data", default=os.path.join("data", "cpt"))
    ap.add_argument("--max-blocks", type=int, default=1000, help="blocks per language (0 = all)")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--out", default="results")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.max_blocks = 20

    if a.models:
        models = parse_models(a.models)
    else:
        models = [("base", BASE_ID)] + finished_runs("cpt_")
        if a.with_sft:
            models += [("instruct", "Qwen/Qwen2.5-0.5B-Instruct")] + finished_runs("sft_")
    with open(os.path.join(a.data, "cpt_stats.json"), encoding="utf-8") as f:
        pools_meta = json.load(f)["pools"]
    bpt = {"urdu": pools_meta["urdu_val"]["bytes_per_token"], "english": pools_meta["en_val"]["bytes_per_token"]}
    pools = {"urdu": load_pool(os.path.join(a.data, "urdu_val.bin")),
             "english": load_pool(os.path.join(a.data, "en_val.bin"))}

    os.makedirs(a.out, exist_ok=True)
    out_json = os.path.join(a.out, "ppl.json")
    results = {}
    if os.path.exists(out_json) and not a.quick:
        with open(out_json, encoding="utf-8") as f:
            results = json.load(f)

    print(f"{len(models)} models; {a.max_blocks or 'all'} blocks per language")
    for name, path in models:
        if name in results and not a.force:
            print(f"  {name}: already measured, skipping")
            continue
        t0 = time.time()
        model, _ = load_model(path)
        dev = next(model.parameters()).device
        r = {"path": path}
        for lang, pool in pools.items():
            loss, n_tok = pool_loss(model, pool, a.max_blocks, a.batch_size, dev)
            r[lang] = {"loss": round(loss, 5), "ppl": round(math.exp(loss), 3),
                       "bpb": round(loss / math.log(2) / bpt[lang], 4), "tokens": n_tok}
        r["seconds"] = round(time.time() - t0, 1)
        results[name] = r
        print(f"  {name}: Urdu PPL {r['urdu']['ppl']:.2f} (BPB {r['urdu']['bpb']:.3f}), "
              f"English PPL {r['english']['ppl']:.2f} (BPB {r['english']['bpb']:.3f})  [{r['seconds']:.0f}s]",
              flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not a.quick:
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

    # ---- table ---------------------------------------------------------------------------
    base = results.get("base")
    lines = ["| model | Urdu PPL | Urdu BPB | Δ Urdu PPL vs base | English PPL | English BPB | Δ English PPL vs base |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        d = lambda lang: (f"{100 * (r[lang]['ppl'] / base[lang]['ppl'] - 1):+.1f}%" if base and name != "base" else "–")
        lines.append(f"| {name} | {r['urdu']['ppl']:.2f} | {r['urdu']['bpb']:.3f} | {d('urdu')} | "
                     f"{r['english']['ppl']:.2f} | {r['english']['bpb']:.3f} | {d('english')} |")
    table = "\n".join(lines)
    print("\n" + table)
    if not a.quick:
        with open(os.path.join(a.out, "ppl.md"), "w", encoding="utf-8") as f:
            f.write(f"# Perplexity on held-out validation text ({a.max_blocks or 'all'} blocks of "
                    f"1,024 tokens per language)\n\n{table}\n")
        print(f"\nsaved {out_json} and ppl.md")


if __name__ == "__main__":
    main()
