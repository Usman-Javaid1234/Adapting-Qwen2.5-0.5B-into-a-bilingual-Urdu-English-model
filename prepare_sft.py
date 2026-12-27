#!/usr/bin/env python3
"""
Stage 1 (SFT data): build the bilingual instruction dataset.

Sources (Hugging Face Hub, loaded on the fly) and default sample sizes, about 12k in total:
  urdu_instruct  large-traversaal/urdu-instruct  (TRAIN split only; its test split is a
                 benchmark)  4,000 spread evenly over its categories (QA, reasoning,
                 translation both ways, generation, ...)
  aya_ur         CohereLabs/aya_dataset, Urdu rows only     up to 1,000  human-written
  xlsum_ur       csebuetnlp/xlsum (urdu, train)              1,000  Urdu summarization
  alpaca_en      yahma/alpaca-cleaned                        4,000  English instructions
  dolly_en       databricks/databricks-dolly-15k             2,000  English QA, summaries, ...

Filters (every drop is counted in sft_stats.json):
  - empty prompt or answer
  - language: Urdu sources need an Urdu prompt AND an Urdu answer (translation tasks are
    exempt, they cross languages on purpose); English sources need English on both sides.
    Answers must also be "pure": >= 80% Urdu letters for Urdu, <= 5% for English, which
    removes answers that mix an English paragraph into Urdu (code-switching).
  - longer than --max-len tokens (1024) in the final chat format: dropped, never truncated
  - XL-Sum articles longer than --xlsum-max-words (pre-filter before tokenizing)
  - XL-Sum summaries the article does not support: XL-Sum's "summary" is the article's
    opening sentence, which was removed from the body, so it can state facts missing from
    the text. Training on those teaches the model to invent details (hallucination). An
    example is kept only if >= --xlsum-min-support of the summary's content words (Urdu
    function words excluded) occur in the article.
  - duplicate prompts across all sources
Cleaning: Urdu sources go through clean_urdu() (Assignment 1 normalisation + entity/tag fix);
English sources through clean_english(keep_spaces=True) so code indentation survives.

Output (data/sft):
  train.jsonl, val.jsonl   {"id", "source", "task", "lang", "messages": [user, assistant]}
                           val = 2% of each source, used for the SFT validation loss
  sft_stats.json           counts, drops by reason, languages, tasks, token statistics
  sft_samples.md           a few examples per source, to read before training

Usage:
  python prepare_sft.py --inspect        # show the columns and first row of every source
  python prepare_sft.py --quick          # 10% of the sizes, writes data/sft_quick
  python prepare_sft.py                  # full build
"""
import argparse
import json
import os
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict

from chat_format import detect_lang, encode_for_training, urdu_share
from text_clean import clean_english, clean_urdu

SOURCES = {
    #  name           (lang, default n)
    "urdu_instruct": ("ur", 4000),
    "aya_ur":        ("ur", 1000),
    "xlsum_ur":      ("ur", 1000),
    "alpaca_en":     ("en", 4000),
    "dolly_en":      ("en", 2000),
}

URDU_STOPWORDS = set("""
کے کی کا کو میں نے سے ہے ہیں تھا تھی تھے اور یہ وہ پر بھی کہ جو ایک کر کیا گیا گئی گئے
ہو ہوا ہوئے ہوئی اس ان نہیں لیے لئے دیا دی دیے رہا رہی رہے تک بعد ساتھ والے والی والا
جس جن کسی کوئی سکتا سکتی سکتے ہوں ہی تو مگر لیکن یا اب جب کیے کرنے کرتے کرتی دو
""".split())
WORD = re.compile(r"\w+")


def summary_support(summary, text):
    """Share of the summary's content words that also occur in the article text."""
    art = set(WORD.findall(text))
    content = [w for w in WORD.findall(summary) if w not in URDU_STOPWORDS and not w.isdigit()]
    return 1.0 if not content else sum(w in art for w in content) / len(content)


XLSUM_TEMPLATES = [
    "درج ذیل خبر کا مختصر خلاصہ لکھیں۔\n\n{text}",
    "اس متن کا ایک یا دو جملوں میں خلاصہ کریں:\n\n{text}",
    "{text}\n\nاوپر دی گئی خبر کا خلاصہ بیان کریں۔",
]


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def load_rows(name, fixtures=None):
    """List of dict rows for a source. --fixtures DIR reads DIR/<name>.jsonl instead (tests)."""
    if fixtures:
        with open(os.path.join(fixtures, f"{name}.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
    else:
        rows = _download(name)
    if name == "aya_ur":                                   # Aya covers 65 languages
        rows = [r for r in rows if (r.get("language") or "").lower() == "urdu"]
    return rows


def _download(name):
    from datasets import load_dataset
    if name == "urdu_instruct":
        return list(load_dataset("large-traversaal/urdu-instruct", split="train"))
    if name == "aya_ur":
        return list(load_dataset("CohereLabs/aya_dataset", split="train"))
    if name == "alpaca_en":
        return list(load_dataset("yahma/alpaca-cleaned", split="train"))
    if name == "dolly_en":
        return list(load_dataset("databricks/databricks-dolly-15k", split="train"))
    if name == "xlsum_ur":
        return load_xlsum("urdu", "train")
    raise ValueError(name)


def load_xlsum(language, split):
    """XL-Sum ships a loading script, which recent `datasets` versions refuse to run, so read
    the Hub's automatic parquet conversion (branch refs/convert/parquet) directly."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    repo, rev = "csebuetnlp/xlsum", "refs/convert/parquet"
    files = [f for f in list_repo_files(repo, repo_type="dataset", revision=rev)
             if f.startswith(f"{language}/") and f.endswith(".parquet")
             and (f"/{split}/" in f or f.endswith(f"-{split}.parquet"))]
    if not files:
        sys.exit(f"no parquet files for xlsum {language}/{split} on {rev}")
    rows = []
    for fn in sorted(files):
        path = hf_hub_download(repo, fn, repo_type="dataset", revision=rev)
        rows.extend(pq.read_table(path, columns=["id", "title", "summary", "text"]).to_pylist())
    return rows


# --------------------------------------------------------------------------------------
# Turning rows into (prompt, answer, task)
# --------------------------------------------------------------------------------------
def _first(row, *keys):
    for k in keys:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def generic_pair(row):
    """Handles the usual instruction formats: chat lists (messages / conversations with
    role/content or from/value), instruction + input/context + output/response,
    prompt/response, question/answer."""
    for key in ("messages", "conversations", "conversation"):
        conv = row.get(key)
        if isinstance(conv, str):
            try:
                conv = json.loads(conv)
            except ValueError:
                conv = None
        if isinstance(conv, list) and conv:
            user = asst = ""
            for m in conv:
                role = (m.get("role") or m.get("from") or "").lower()
                text = m.get("content") or m.get("value") or ""
                if not user and role in ("user", "human"):
                    user = text.strip()
                elif user and role in ("assistant", "gpt", "bot"):
                    asst = text.strip()
                    break
            return user, asst
    instr = _first(row, "instruction", "prompt", "question", "query", "inputs")
    extra = _first(row, "input", "context")
    answer = _first(row, "output", "response", "answer", "completion", "targets")
    if instr and extra:
        instr = f"{instr}\n\n{extra}"
    return instr, answer


# Urdu-Instruct reasoning answers label their parts in English ("Reasoning: ... Answer: ...").
# Left alone, the model would learn to start Urdu answers with English words (code-switching).
EN_LABELS = [(re.compile(r"(?mi)^\s*(reasoning|explanation|solution|steps?)\s*:\s*"), "وضاحت: "),
             (re.compile(r"(?mi)^\s*(final answer|answer)\s*:\s*"), "جواب: ")]


def urdu_labels(text):
    for pat, rep in EN_LABELS:
        text = pat.sub(rep, text)
    return text


def to_example(name, row, rng):
    """(prompt, answer, task) for one raw row of source `name`."""
    if name == "xlsum_ur":
        prompt = rng.choice(XLSUM_TEMPLATES).format(text=row["text"].strip())
        return prompt, (row.get("summary") or "").strip(), "summarization"
    prompt, answer = generic_pair(row)
    task = (row.get("category") or "").strip().lower().replace(" ", "_") or "general"
    if name == "urdu_instruct" and "translat" not in task:
        answer = urdu_labels(answer)
    return prompt, answer, task


def answer_is_pure(answer, lang):
    """Stricter than detect_lang: an Urdu answer needs >= 80% Urdu letters (a few English
    names or terms are fine, an English paragraph is not); an English answer <= 5%."""
    s = urdu_share(answer)
    if s is None:
        return True                     # digits/symbols only, e.g. "42"
    return s >= 0.8 if lang == "ur" else s <= 0.05


# --------------------------------------------------------------------------------------
def build_source(name, rows, n, lang, tok, max_len, xlsum_max_words, seen, rng, drops,
                 xlsum_min_support=0.65):
    """Shuffle, then take rows that pass every filter until n are kept.
    urdu_instruct is sampled evenly over its categories."""
    order = list(range(len(rows)))
    rng.shuffle(order)
    if name == "urdu_instruct":                               # round-robin over categories
        by_cat = defaultdict(list)
        for i in order:
            by_cat[(rows[i].get("category") or "").lower()].append(i)
        queues = [by_cat[c] for c in sorted(by_cat)]
        order = [q[k] for k in range(max(map(len, queues))) for q in queues if k < len(q)]
    clean = clean_urdu if lang == "ur" else (lambda t: clean_english(t, keep_spaces=True))
    kept = []
    for i in order:
        if len(kept) >= n:
            break
        row = rows[i]
        if name == "xlsum_ur":
            if len((row.get("text") or "").split()) > xlsum_max_words:
                drops["xlsum_article_too_long"] += 1
                continue
            if summary_support(clean_urdu(row.get("summary") or ""),
                               clean_urdu(row.get("text") or "")) < xlsum_min_support:
                drops["xlsum_summary_not_in_article"] += 1
                continue
        prompt, answer, task = to_example(name, row, rng)
        prompt, answer = clean(prompt), clean(answer)
        if not prompt or not answer:
            drops["empty"] += 1
            continue
        lp, la = detect_lang(prompt), detect_lang(answer)
        if "translat" in task:
            if "ur" not in (lp, la):
                drops["translation_without_urdu"] += 1
                continue
        elif lp != lang or la != lang:
            drops["wrong_language"] += 1
            continue
        elif not answer_is_pure(answer, lang):
            drops["mixed_language_answer"] += 1
            continue
        key = " ".join(prompt.split()).lower()
        if key in seen:
            drops["duplicate_prompt"] += 1
            continue
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
        ids, labels = encode_for_training(tok, messages)
        if len(ids) > max_len:
            drops["too_long"] += 1
            continue
        seen.add(key)
        kept.append({"id": f"{name}-{i}", "source": name, "task": task, "lang": lang,
                     "messages": messages, "n_tokens": len(ids),
                     "n_answer_tokens": sum(1 for x in labels if x != -100)})
    return kept


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join("data", "sft"))
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--xlsum-max-words", type=int, default=300)
    ap.add_argument("--xlsum-min-support", type=float, default=0.65,
                    help="share of summary content words that must occur in the article")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every source size")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inspect", action="store_true", help="print columns + first row, then exit")
    ap.add_argument("--quick", action="store_true", help="scale 0.1, output data/sft_quick")
    ap.add_argument("--fixtures", default=None, help=argparse.SUPPRESS)   # tests only
    a = ap.parse_args()
    if a.quick:
        a.scale = 0.1
        if a.out == os.path.join("data", "sft"):
            a.out = os.path.join("data", "sft_quick")

    if a.inspect:
        for name in SOURCES:
            try:
                rows = load_rows(name, a.fixtures)
            except Exception as e:                          # keep going: show every source
                print(f"\n=== {name}: FAILED TO LOAD: {type(e).__name__}: {e}")
                continue
            if not rows:
                print(f"\n=== {name}: 0 rows")
                continue
            print(f"\n=== {name}: {len(rows):,} rows; columns {list(rows[0].keys())}")
            for k, v in rows[0].items():
                print(f"  {k}: {str(v)[:200]!r}")
            p, ans, task = to_example(name, rows[0], random.Random(0))
            print(f"  -> task {task!r}; prompt {p[:120]!r}; answer {ans[:120]!r}")
        return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    tok.model_max_length = 10**9
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rng = random.Random(a.seed)
    seen = set()
    train, val, stats = [], [], {}
    for name, (lang, n0) in SOURCES.items():
        n = max(1, round(n0 * a.scale))
        print(f"{name}: loading ...", flush=True)
        try:
            rows = load_rows(name, a.fixtures)
        except Exception as e:
            print(f"  WARNING: could not load {name} ({type(e).__name__}: {e}); skipping it", flush=True)
            stats[name] = dict(error=f"{type(e).__name__}: {e}", kept=0)
            continue
        drops = Counter()
        kept = build_source(name, rows, n, lang, tok, a.max_len, a.xlsum_max_words, seen, rng,
                            drops, a.xlsum_min_support)
        n_val = max(1, round(len(kept) * a.val_frac)) if len(kept) > 10 else 0
        val.extend(kept[:n_val])
        train.extend(kept[n_val:])
        stats[name] = dict(rows_available=len(rows), wanted=n, kept=len(kept), val=n_val,
                           drops=dict(drops), tasks=dict(Counter(e["task"] for e in kept)),
                           mean_tokens=round(statistics.mean(e["n_tokens"] for e in kept), 1) if kept else 0)
        flag = "" if len(kept) == n else f"  (only {len(kept)} of {n} passed the filters)"
        print(f"  kept {len(kept):,} (val {n_val}); dropped {dict(drops)}{flag}", flush=True)

    rng.shuffle(train)
    for split, data in (("train", train), ("val", val)):
        with open(os.path.join(a.out, f"{split}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for e in data:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

    def summary(data):
        return dict(examples=len(data), langs=dict(Counter(e["lang"] for e in data)),
                    total_tokens=sum(e["n_tokens"] for e in data),
                    answer_tokens=sum(e["n_answer_tokens"] for e in data),
                    max_tokens=max((e["n_tokens"] for e in data), default=0))
    out = dict(meta=dict(tokenizer=a.tokenizer, max_len=a.max_len, scale=a.scale, seed=a.seed,
                         xlsum_max_words=a.xlsum_max_words,
                         xlsum_min_support=a.xlsum_min_support, created=time.strftime("%Y-%m-%d %H:%M:%S")),
               sources=stats, train=summary(train), val=summary(val))
    with open(os.path.join(a.out, "sft_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    with open(os.path.join(a.out, "sft_samples.md"), "w", encoding="utf-8") as f:
        f.write("# SFT samples (3 per source)\n")
        for name in SOURCES:
            for e in [e for e in train if e["source"] == name][:3]:
                f.write(f"\n## {name} / {e['task']}\n\n**User:**\n\n{e['messages'][0]['content'][:800]}\n\n"
                        f"**Assistant:**\n\n{e['messages'][1]['content'][:800]}\n")

    s = out["train"]
    print(f"\ntrain: {s['examples']:,} examples {s['langs']}, {s['total_tokens']:,} tokens "
          f"({s['answer_tokens']:,} in answers); val: {out['val']['examples']} examples")
    print(f"Done in {time.time() - t0:.0f}s. Files are in {a.out} (read sft_samples.md before training)")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)          # same clean exit as prepare_cpt.py (no stray download threads)
