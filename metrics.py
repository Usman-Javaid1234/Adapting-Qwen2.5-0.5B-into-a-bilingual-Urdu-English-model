#!/usr/bin/env python3
"""
Stage 4d: automatic metrics from the generations (no API needed).

Per model:
  chrF (en->ur, ur->en)   character n-gram F-score against the FLORES+ references
                          (sacrebleu). Urdu outputs AND references go through clean_urdu()
                          first, so Arabic/Urdu letter variants are not counted as errors.
  language match          share of judged answers written in the expected language
                          (Urdu prompt -> Urdu answer, translation -> target language)
  code-switching          share of answers that SHOULD be Urdu but have fewer than 80% Urdu
                          letters (English mixed into Urdu)
  stop rate               share of answers that ended by themselves (<|im_end|>) instead of
                          hitting the length limit
  mean length             new tokens per answer

  python metrics.py

Output: results/auto_metrics.json, results/auto_metrics.md
"""
import argparse
import json
import os
from collections import defaultdict

from chat_format import detect_lang, urdu_share
from text_clean import clean_urdu


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def chrf(hyps, refs):
    import sacrebleu
    return round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2) if hyps else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen-dir", default=os.path.join("results", "generations"))
    ap.add_argument("--eval-dir", default=os.path.join("data", "eval"))
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    refs = {r["id"]: r for r in load_jsonl(os.path.join(a.eval_dir, "flores_chrf.jsonl"))}
    results = {}
    for fn in sorted(os.listdir(a.gen_dir)):
        if not fn.endswith(".jsonl"):
            continue
        name = fn[:-6]
        gens = load_jsonl(os.path.join(a.gen_dir, fn))
        r = {}
        # ---- chrF -------------------------------------------------------------------------
        for direction in ("en2ur", "ur2en"):
            hyps, rs = [], []
            for g in gens:
                if g["set"] == "chrf" and g["id"] in refs and refs[g["id"]]["direction"] == direction:
                    h = g["output"]
                    hyps.append(clean_urdu(h) if direction == "en2ur" else h)
                    rs.append(refs[g["id"]]["reference"])
            r[f"chrf_{direction}"] = chrf(hyps, rs)
            r[f"chrf_{direction}_n"] = len(hyps)
        # ---- language, code-switching, stopping, length (judged prompts) -------------------
        judged = [g for g in gens if g["set"] == "judged"]
        by = defaultdict(list)
        for g in judged:
            lang_out = detect_lang(g["output"]) if g["output"] else None
            rec = {"match": lang_out == g["expected_lang"], "stopped": g["stopped"],
                   "tokens": g["new_tokens"]}
            for key in ("all", f"task:{g['task']}", f"lang:{g['lang']}"):
                by[key].append(rec)
        for key, recs in by.items():
            r[key] = {"n": len(recs),
                      "language_match": round(sum(x["match"] for x in recs) / len(recs), 3),
                      "stop_rate": round(sum(x["stopped"] for x in recs) / len(recs), 3),
                      "mean_tokens": round(sum(x["tokens"] for x in recs) / len(recs), 1)}
        ur_expected = [g for g in judged if g["expected_lang"] == "ur"]
        if ur_expected:
            sw = sum(1 for g in ur_expected
                     if not g["output"] or (urdu_share(g["output"]) or 0) < 0.8)
            r["code_switching_rate"] = round(sw / len(ur_expected), 3)
        results[name] = r

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "auto_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    lines = ["| model | chrF en→ur | chrF ur→en | language match | code-switching (Urdu answers) | stop rate | mean tokens |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda v, pct=False: "–" if v is None else (f"{100 * v:.0f}%" if pct else f"{v}")
    for name, r in results.items():
        al = r.get("all", {})
        lines.append(f"| {name} | {fmt(r['chrf_en2ur'])} | {fmt(r['chrf_ur2en'])} | "
                     f"{fmt(al.get('language_match'), True)} | {fmt(r.get('code_switching_rate'), True)} | "
                     f"{fmt(al.get('stop_rate'), True)} | {fmt(al.get('mean_tokens'))} |")
    lines += ["", "Language match by task and prompt language:", "",
              "| model | QA | summarization | translation | Urdu prompts | English prompts |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        g = lambda k: fmt(r.get(k, {}).get("language_match"), True)
        lines.append(f"| {name} | {g('task:qa')} | {g('task:summarization')} | {g('task:translation')} | "
                     f"{g('lang:ur')} | {g('lang:en')} |")
    table = "\n".join(lines)
    with open(os.path.join(a.out, "auto_metrics.md"), "w", encoding="utf-8") as f:
        f.write("# Automatic metrics\n\n" + table + "\n")
    print(table)


if __name__ == "__main__":
    main()
