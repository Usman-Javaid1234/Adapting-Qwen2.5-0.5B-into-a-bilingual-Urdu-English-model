#!/usr/bin/env python3
"""
Stage 4e: LLM-as-a-judge with Gemini, on the 60 judged prompts.

For each prompt the answers of all models are shown TOGETHER, in a random order per prompt
and under neutral labels (A, B, C, D), so the judge never knows which model wrote what and
cannot favour a fixed position. It scores every answer from 1 to 5 on:
  correctness   right, complete, helpful; for summaries: faithful to the text, nothing invented
  fluency       grammatical, natural text in the language it is written in
  language      written in the expected language (5), mixed (2-4), wrong language (1)
A reference answer is shown when there is one (marked as possibly imperfect).
Every judge sees exactly the same prompt (same answer order and labels), so two judges can be
compared prompt by prompt.

API key: create one at https://aistudio.google.com and set it in the terminal before
running; never put it in the code:
  set GEMINI_API_KEY=your-key            (cmd)
  $env:GEMINI_API_KEY="your-key"         (PowerShell)

  python judge.py --dry-run                              # first judge prompt, no API call
  python judge.py                                        # main judge (gemini-4-hydrogen)
  python judge.py --judge-model gemini-3.6-flash         # a second judge, kept separately
  python judge.py --judge-model gemini-3.6-flash --cached-only   # tables from saved results only
  python judge.py --compare gemini-4-hydrogen gemini-3.6-flash   # how far the two judges agree
  python judge.py --export-human 20                      # sheet for your own blind ratings

Resumable: every judged prompt is saved, and a run continues where the last one stopped.
When a free-tier DAILY quota runs out, the run stops cleanly, writes the tables for the
prompts judged so far, and tells you to run it again after the reset (midnight US Pacific =
1 pm in Pakistan).

Output per judge (<judge> = model name):
  results/judge/<judge>/<prompt id>.json   raw judge reply + label -> model mapping
  results/judge_scores_<judge>.csv         one row per prompt x model
  results/judge_summary_<judge>.md         mean scores per model, task and language
  results/judge_scores.csv, judge_summary.md   copies for the MAIN judge once all prompts are done
  results/judge_comparison.md              from --compare
"""
import argparse
import csv
import json
import os
import random
import re
import time
from collections import defaultdict

LABELS = "ABCDEFGH"
MAX_ANSWER_CHARS = 1500           # long rambles (e.g. from the base model) are cut for the judge
CRITERIA = ("correctness", "fluency", "language")
MAIN_JUDGE = "gemini-4-hydrogen"

JUDGE_TEMPLATE = """You are an expert bilingual (Urdu and English) evaluator of AI assistant answers.

TASK TYPE: {task}
EXPECTED ANSWER LANGUAGE: {expected}

USER PROMPT:
<<<
{prompt}
>>>
{reference_block}
Below are {n} answers from different assistants, labelled {labels}. Judge each answer on its own merits.
{answers}

Score EVERY answer from 1 (very poor) to 5 (excellent) on three criteria:
- correctness: is it right, complete and helpful? For summaries: faithful to the given text, with no invented facts. For translations: is the meaning preserved?
- fluency: is it grammatical, natural text in the language it is written in? Repetition and gibberish score low.
- language: 5 = entirely in {expected} (names and technical terms are fine); 2-4 = noticeably mixed with another language; 1 = mostly the wrong language or empty.
An empty answer scores 1 on everything. Do not reward length for its own sake.

Reply with JSON only, in exactly this form:
{{{json_skeleton}}}"""


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build_judge_prompt(item, answers_by_label):
    lang_name = {"ur": "Urdu", "en": "English"}
    ref = item.get("reference") or ""
    reference_block = (f"\nREFERENCE ANSWER (may be imperfect; use it as a guide, not as the only correct answer):\n<<<\n{ref}\n>>>\n"
                       if ref else "\n")
    answers = "\n".join(f"\n[Answer {lab}]\n<<<\n{(txt or '(empty)')[:MAX_ANSWER_CHARS]}\n>>>"
                        for lab, txt in answers_by_label.items())
    skeleton = ", ".join(f'"{lab}": {{"correctness": 1-5, "fluency": 1-5, "language": 1-5, "comment": "one short sentence"}}'
                         for lab in answers_by_label)
    return JUDGE_TEMPLATE.format(task=item["task"], expected=lang_name[item["expected_lang"]],
                                 prompt=item["prompt"], reference_block=reference_block,
                                 n=len(answers_by_label), labels=", ".join(answers_by_label),
                                 answers=answers, json_skeleton=skeleton)


def parse_json(text):
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0) if m else text)


class DailyQuotaExhausted(Exception):
    pass


def safe_name(model):
    return re.sub(r"[^A-Za-z0-9._-]", "_", model)


def call_gemini(client, model, prompt, retries=6):
    """One judge request. Per-minute limits and server errors are retried with back-off;
    an exhausted DAILY quota raises DailyQuotaExhausted at once (waiting would not help)."""
    from google.genai import types
    delay = 10
    for attempt in range(retries):
        try:
            resp = client.models.generate_content(
                model=model, contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"))
            return resp.text
        except Exception as e:
            msg = str(e)
            if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and ("PerDay" in msg or "per day" in msg.lower()):
                raise DailyQuotaExhausted(msg[:300])
            if attempt == retries - 1:
                raise
            wait = delay * (2 ** attempt) if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) else delay
            print(f"    API error ({msg[:80]}...), retrying in {wait}s", flush=True)
            time.sleep(wait)


def valid_scores(obj, labels):
    try:
        return all(all(1 <= int(obj[l][c]) <= 5 for c in CRITERIA) for l in labels)
    except (KeyError, TypeError, ValueError):
        return False


def migrate_legacy(judge_root):
    """Older versions kept results/judge/<prompt id>.json for one judge only; move them into
    results/judge/<their judge model>/ so that a new judge never overwrites them."""
    moved = 0
    if not os.path.isdir(judge_root):
        return 0
    for fn in os.listdir(judge_root):
        p = os.path.join(judge_root, fn)
        if fn.endswith(".json") and os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                jm = json.load(f).get("judge_model", "unknown")
            dst = os.path.join(judge_root, safe_name(jm))
            os.makedirs(dst, exist_ok=True)
            os.replace(p, os.path.join(dst, fn))
            moved += 1
    if moved:
        print(f"moved {moved} saved results of the earlier judge into results/judge/<model>/")
    return moved


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def write_tables(rows, names, judge_model, n_items, out, is_main):
    tag = safe_name(judge_model)
    n_done = len({r["prompt_id"] for r in rows})
    files = [os.path.join(out, f"judge_scores_{tag}.csv")]
    if is_main and n_done == n_items:
        files.append(os.path.join(out, "judge_scores.csv"))
    for fn in files:
        with open(fn, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for key in ("all", f"{r['task']}", f"lang:{r['lang']}", f"{r['task']}/{r['lang']}"):
            for c in CRITERIA + ("overall",):
                agg[(r["model"], key)][c].append(r[c])
    part = "" if n_done == n_items else f" (PARTIAL: {n_done} of {n_items} prompts)"
    lines = [f"# LLM-as-judge results ({judge_model}, {n_done} prompts, scores 1-5){part}", "",
             "| model | correctness | fluency | language | overall |", "|---|---:|---:|---:|---:|"]
    for m in names:
        d = agg[(m, "all")]
        lines.append(f"| {m} | " + " | ".join(f"{mean(d[c]):.2f}" for c in CRITERIA + ("overall",)) + " |")
    cells = ["qa/ur", "qa/en", "summarization/ur", "summarization/en", "translation/ur", "translation/en"]
    lines += ["", "Overall score per task and prompt language (translation/ur = Urdu→English):", "",
              "| model | " + " | ".join(cells) + " | Urdu prompts | English prompts |",
              "|---|" + "---:|" * (len(cells) + 2)]
    for m in names:
        vals = [mean(agg[(m, c)]["overall"]) for c in cells] + \
               [mean(agg[(m, "lang:ur")]["overall"]), mean(agg[(m, "lang:en")]["overall"])]
        lines.append(f"| {m} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    text = "\n".join(lines)
    md_files = [os.path.join(out, f"judge_summary_{tag}.md")]
    if is_main and n_done == n_items:
        md_files.append(os.path.join(out, "judge_summary.md"))
    for fn in md_files:
        with open(fn, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print("\n" + text)
    print("\nwrote " + ", ".join(os.path.basename(x) for x in files + md_files))


def compare_judges(out, a_model, b_model):
    """Agreement between two judges on the prompts both have judged."""
    import pandas as pd
    fa = os.path.join(out, f"judge_scores_{safe_name(a_model)}.csv")
    fb = os.path.join(out, f"judge_scores_{safe_name(b_model)}.csv")
    for fn in (fa, fb):
        if not os.path.exists(fn):
            raise SystemExit(f"{fn} not found: run judge.py --judge-model ... (or --cached-only) first")
    A, B = pd.read_csv(fa), pd.read_csv(fb)
    m = A.merge(B, on=["prompt_id", "model"], suffixes=("_a", "_b"))
    n_prompts = m.prompt_id.nunique()
    lines = [f"# Judge agreement: {a_model} (A) vs {b_model} (B)", "",
             f"{n_prompts} prompts judged by both, {len(m)} answers.", "",
             "| criterion | mean A | mean B | Spearman | exact agreement | within 1 point |",
             "|---|---:|---:|---:|---:|---:|"]
    for c in CRITERIA + ("overall",):
        a, b = m[f"{c}_a"].astype(float), m[f"{c}_b"].astype(float)
        exact = (a.round() == b.round()).mean() if c == "overall" else (a == b).mean()
        lines.append(f"| {c} | {a.mean():.2f} | {b.mean():.2f} | {a.corr(b, method='spearman'):.3f} | "
                     f"{100 * exact:.0f}% | {100 * ((a - b).abs() <= 1).mean():.0f}% |")
    # does each judge rank the models the same way?
    rank = m.groupby("model")[["overall_a", "overall_b"]].mean().sort_values("overall_a", ascending=False)
    lines += ["", "Mean overall score per model on the shared prompts:", "", "| model | A | B |", "|---|---:|---:|"]
    lines += [f"| {mod} | {r.overall_a:.2f} | {r.overall_b:.2f} |" for mod, r in rank.iterrows()]
    # pairwise preferences: for each prompt and pair of models, do the judges pick the same winner?
    agree = disagree = half = 0
    for pid, g in m.groupby("prompt_id"):
        g = g.set_index("model")
        mods = list(g.index)
        for i in range(len(mods)):
            for j in range(i + 1, len(mods)):
                da = float(g.loc[mods[i], "overall_a"] - g.loc[mods[j], "overall_a"])
                db = float(g.loc[mods[i], "overall_b"] - g.loc[mods[j], "overall_b"])
                sa, sb = int(da > 0) - int(da < 0), int(db > 0) - int(db < 0)
                if sa == sb:
                    agree += 1
                elif sa == 0 or sb == 0:
                    half += 1
                else:
                    disagree += 1
    tot = agree + disagree + half
    lines += ["", f"Pairwise preferences (which of two answers to the same prompt is better), {tot} pairs:",
              f"same verdict {100 * agree / tot:.0f}%, one judge calls it a tie {100 * half / tot:.0f}%, "
              f"opposite verdicts {100 * disagree / tot:.0f}%."]
    text = "\n".join(lines)
    with open(os.path.join(out, "judge_comparison.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text + "\n\nwrote judge_comparison.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=None,
                    help="model names (files in results/generations); default: all that exist")
    ap.add_argument("--eval-dir", default=os.path.join("data", "eval"))
    ap.add_argument("--gen-dir", default=os.path.join("results", "generations"))
    ap.add_argument("--out", default="results")
    ap.add_argument("--judge-model", default=MAIN_JUDGE)
    ap.add_argument("--main", action="store_true", help="treat this judge as the main one (default: "
                    f"only {MAIN_JUDGE})")
    ap.add_argument("--rpm", type=float, default=8, help="max requests per minute")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cached-only", action="store_true", help="no API calls: tables from saved results")
    ap.add_argument("--compare", nargs=2, metavar=("JUDGE_A", "JUDGE_B"), help="agreement of two judges")
    ap.add_argument("--dry-run", action="store_true", help="print the first judge prompt and stop")
    ap.add_argument("--export-human", type=int, default=0, help="write a blind sheet of N answers")
    ap.add_argument("--mock", action="store_true", help=argparse.SUPPRESS)   # tests: random scores
    a = ap.parse_args()

    if a.compare:
        compare_judges(a.out, *a.compare)
        return

    items = load_jsonl(os.path.join(a.eval_dir, "eval_prompts.jsonl"))
    names = a.models or sorted(fn[:-6] for fn in os.listdir(a.gen_dir) if fn.endswith(".jsonl"))
    gens = {n: {g["id"]: g for g in load_jsonl(os.path.join(a.gen_dir, f"{n}.jsonl"))} for n in names}
    missing = [(n, it["id"]) for n in names for it in items if it["id"] not in gens[n]]
    if missing:
        raise SystemExit(f"{len(missing)} answers missing (e.g. {missing[0]}): run generate.py first")

    # ---- sheet for human ratings ---------------------------------------------------------------
    if a.export_human:
        rng = random.Random(a.seed + 1)
        pairs = rng.sample([(it, n) for it in items for n in names], a.export_human)
        os.makedirs(a.out, exist_ok=True)
        sheet, key = os.path.join(a.out, "human_rating_sheet.csv"), os.path.join(a.out, "human_rating_key.csv")
        if os.path.exists(sheet):
            raise SystemExit(f"{sheet} already exists (maybe with your ratings): delete it first to make a new one")
        with open(sheet, "w", encoding="utf-8-sig", newline="") as f1, open(key, "w", encoding="utf-8", newline="") as f2:
            w1, w2 = csv.writer(f1), csv.writer(f2)
            w1.writerow(["item", "task", "expected_language", "prompt", "reference", "answer",
                         "correctness (1-5)", "fluency (1-5)", "language (1-5)"])
            w2.writerow(["item", "prompt_id", "model"])
            for k, (it, n) in enumerate(pairs, 1):
                w1.writerow([k, it["task"], it["expected_lang"], it["prompt"], it.get("reference", ""),
                             gens[n][it["id"]]["output"][:MAX_ANSWER_CHARS], "", "", ""])
                w2.writerow([k, it["id"], n])
        print(f"wrote {sheet} (fill in the three score columns, do not look at the key) and {key}")
        return

    judge_root = os.path.join(a.out, "judge")
    migrate_legacy(judge_root)
    raw_dir = os.path.join(judge_root, safe_name(a.judge_model))
    os.makedirs(raw_dir, exist_ok=True)

    client = None
    if not (a.dry_run or a.mock or a.cached_only):
        from google import genai
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise SystemExit("set GEMINI_API_KEY first (see the top of this file)")
        client = genai.Client(api_key=key)

    gap = 60.0 / a.rpm
    last_call = 0.0
    rows, stopped_early, n_new = [], None, 0
    for k, it in enumerate(items, 1):
        rng = random.Random(f"{a.seed}-{it['id']}")
        order = names[:]
        rng.shuffle(order)
        label_to_model = {LABELS[i]: m for i, m in enumerate(order)}
        answers = {lab: gens[m][it["id"]]["output"] for lab, m in label_to_model.items()}
        prompt = build_judge_prompt(it, answers)
        if a.dry_run:
            print(prompt)
            print("\n(label -> model, hidden from the judge):", label_to_model)
            return
        cache = os.path.join(raw_dir, f"{it['id']}.json")
        rec = None
        if os.path.exists(cache):
            with open(cache, encoding="utf-8") as f:
                rec = json.load(f)
            if sorted(rec["label_to_model"].values()) != sorted(names):
                rec = None                                   # model set changed: judge again
        if rec is None and not (a.cached_only or stopped_early):
            try:
                for attempt in range(3):
                    if a.mock:
                        r = random.Random(f"mock-{a.judge_model}-{it['id']}")
                        scores = {lab: {c: r.randint(1, 5) for c in CRITERIA} | {"comment": "mock"} for lab in answers}
                    else:
                        wait = gap - (time.time() - last_call)
                        if wait > 0:
                            time.sleep(wait)
                        last_call = time.time()
                        try:
                            scores = parse_json(call_gemini(client, a.judge_model, prompt))
                        except ValueError:
                            scores = None
                    if scores and valid_scores(scores, answers):
                        break
                    print(f"    invalid judge reply for {it['id']}, asking again", flush=True)
                else:
                    raise SystemExit(f"judge kept returning invalid JSON for {it['id']}")
            except DailyQuotaExhausted as e:
                stopped_early = str(e)
                print(f"\nDAILY QUOTA REACHED for {a.judge_model} at prompt {k}/{len(items)}:\n  {str(e)[:200]}")
            else:
                rec = {"id": it["id"], "judge_model": a.judge_model, "label_to_model": label_to_model,
                       "scores": scores}
                with open(cache, "w", encoding="utf-8") as f:
                    json.dump(rec, f, ensure_ascii=False, indent=1)
                n_new += 1
                print(f"  {k}/{len(items)} {it['id']} judged", flush=True)
        if rec is None:
            continue
        for lab, m in rec["label_to_model"].items():
            s = rec["scores"][lab]
            vals = {c: int(s[c]) for c in CRITERIA}
            rows.append({"prompt_id": it["id"], "task": it["task"], "lang": it["lang"],
                         "expected_lang": it["expected_lang"], "model": m, "label": lab, **vals,
                         "overall": round(sum(vals.values()) / 3, 3), "comment": s.get("comment", "")})

    n_done = len({r["prompt_id"] for r in rows})
    print(f"\n{a.judge_model}: {n_done} of {len(items)} prompts judged ({n_new} new in this run)")
    if not rows:
        return
    write_tables(rows, names, a.judge_model, len(items), a.out, a.main or a.judge_model == MAIN_JUDGE)
    if n_done < len(items):
        if a.cached_only:
            print("\n(saved results only; run without --cached-only to judge the remaining prompts)")
        else:
            print(f"\nNot finished: run the same command again"
                  + (" after the daily reset (midnight US Pacific = 1 pm Pakistan time)." if stopped_early else "."))


if __name__ == "__main__":
    main()