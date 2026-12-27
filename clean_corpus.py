#!/usr/bin/env python3
"""
Cleaning pipeline for the Urdu corpus (CS 417 Assignment 1, Part A).

Input : JSONL files, one document per line ({"text": ...}); give each a source name:
          python clean_corpus.py wikipedia=data\\wiki.jsonl express=data\\own\\express.jsonl \\
                                 cc100=data\\cc100_slice.jsonl --out data\\corpus
Output: train.txt / val.txt / test.txt  (98% / 1% / 1% BY DOCUMENT, fixed seed),
        each document followed by "<|endoftext|>", plus cleaning_report.md and
        cleaning_stats.json with every number the DATA_CARD needs.

Steps (each one is counted):
  1. normalize(text)  (normalize.py)  + remove the literal string "<|endoftext|>" from text
  2. remove empty brackets left by deleted wiki templates:  "()", "( )", "(،)"
  3. line filter: drop lines whose Urdu-script share of letters is below --min-urdu
     (English words INSIDE Urdu lines are kept; so is Roman Urdu mixed into Urdu text)
  4. boilerplate: drop lines that occur in >= --boilerplate-docs different documents
  5. drop documents shorter than --min-doc-chars after cleaning
  6. drop exact duplicate documents
  7. shuffle (seeded) and split by document
"""
import argparse
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time

from normalize import normalize

EOT = "<|endoftext|>"
URDU_LETTER = re.compile(r"[ؠ-يٮ-ۓەۺ-ۿݐ-ݿ]")
ANY_LETTER = re.compile(r"[^\W\d_]")
EMPTY_PAREN = re.compile(r"\s?[(（]\s*[،,;:\-–]*\s*[)）]")
MULTI_SPACE = re.compile(r" {2,}")
MIN_URDU = 0.5


def process(item):
    """Worker: raw doc text -> cleaned lines plus per-step counts (no shared state)."""
    source, text, min_urdu = item
    st = {"raw_chars": len(text), "raw_bytes": len(text.encode("utf-8"))}
    t = normalize(text.replace(EOT, ""))
    st["norm_chars"] = len(t)
    t = MULTI_SPACE.sub(" ", EMPTY_PAREN.sub("", t))
    st["paren_chars"] = len(t)
    kept, lines_in, lang_lines, lang_chars = [], 0, 0, 0
    for line in t.split("\n"):
        line = line.strip()
        if not line:
            continue
        lines_in += 1
        total = len(ANY_LETTER.findall(line))
        urdu = len(URDU_LETTER.findall(line))
        if total == 0 or urdu / total < min_urdu:
            lang_lines += 1
            lang_chars += len(line)
        else:
            kept.append(line)
    st.update(lines_in=lines_in, lang_lines=lang_lines, lang_chars=lang_chars)
    return source, kept, st


def read_docs(sources, min_urdu, max_docs):
    for name, path in sources:
        n = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    text = json.loads(line)["text"]
                except (ValueError, KeyError):
                    continue
                yield name, text, min_urdu
                n += 1
                if max_docs and n >= max_docs:
                    break


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", help="name=path/to/file.jsonl")
    ap.add_argument("--out", default="data/corpus")
    ap.add_argument("--min-urdu", type=float, default=MIN_URDU)
    ap.add_argument("--boilerplate-docs", type=int, default=8)
    ap.add_argument("--min-doc-chars", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max-docs", type=int, default=0, help="per source (for quick tests)")
    a = ap.parse_args()

    sources = []
    for s in a.sources:
        name, _, path = s.partition("=")
        sources.append((name, path))
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    # ---- pass A: normalise + line language filter (parallel); count line frequencies -----
    per = {n: dict(docs_in=0, raw_bytes=0, raw_chars=0, norm_chars=0, paren_chars=0, lines_in=0,
                   lang_lines=0, lang_chars=0, bp_lines=0, bp_chars=0, short_docs=0, short_chars=0,
                   dup_docs=0, dup_chars=0, docs_out=0, bytes_out=0) for n, _ in sources}
    docs = []                         # (source, joined cleaned text)
    line_docs = {}                    # hash(line) -> number of documents containing it
    with mp.Pool(a.workers) as pool:
        for i, (src, kept, st) in enumerate(pool.imap(process, read_docs(sources, a.min_urdu, a.max_docs), chunksize=64), 1):
            p = per[src]
            p["docs_in"] += 1
            for k in ("raw_bytes", "raw_chars", "norm_chars", "paren_chars", "lines_in", "lang_lines", "lang_chars"):
                p[k] += st[k]
            for l in set(kept):
                h = hash(l)
                line_docs[h] = line_docs.get(h, 0) + 1
            docs.append((src, "\n".join(kept)))
            if i % 20000 == 0:
                print(f"  pass A: {i:,} docs, {time.time()-t0:.0f}s", flush=True)
    print(f"pass A done: {len(docs):,} docs, {len(line_docs):,} distinct lines, {time.time()-t0:.0f}s", flush=True)

    # ---- pass B: boilerplate lines, short docs, exact duplicates ---------------------------
    seen, final = set(), []
    for src, text in docs:
        p = per[src]
        lines = text.split("\n") if text else []
        keep = []
        for l in lines:
            if line_docs[hash(l)] >= a.boilerplate_docs:
                p["bp_lines"] += 1
                p["bp_chars"] += len(l)
            else:
                keep.append(l)
        t = "\n".join(keep)
        if len(t) < a.min_doc_chars:
            p["short_docs"] += 1
            p["short_chars"] += len(t)
            continue
        h = hash(t)
        if h in seen:
            p["dup_docs"] += 1
            p["dup_chars"] += len(t)
            continue
        seen.add(h)
        final.append((src, t))
    del docs, line_docs
    print(f"pass B done: {len(final):,} documents survive, {time.time()-t0:.0f}s", flush=True)

    # ---- split by document: 98 / 1 / 1, seeded ------------------------------------------------
    rng = random.Random(a.seed)
    rng.shuffle(final)
    n = len(final)
    n_test = n_val = max(1, round(0.01 * n))
    splits = {"test": final[:n_test], "val": final[n_test:n_test + n_val], "train": final[n_test + n_val:]}

    words_total, vocab = 0, set()
    split_stats = {}
    for name, items in splits.items():
        nbytes = nwords = 0
        with open(os.path.join(a.out, f"{name}.txt"), "w", encoding="utf-8", newline="\n") as f:
            for src, t in items:
                f.write(t + "\n" + EOT + "\n")
                b = len(t.encode("utf-8"))
                nbytes += b
                w = t.split()
                nwords += len(w)
                vocab.update(w)
                per[src]["docs_out"] += 1
                per[src]["bytes_out"] += b
        words_total += nwords
        split_stats[name] = dict(docs=len(items), mb=round(nbytes / 1e6, 2), words=nwords)

    stats = dict(per_source=per, splits=split_stats, total_docs=n, total_words=words_total,
                 unique_words=len(vocab), seed=a.seed,
                 params=dict(min_urdu=a.min_urdu, boilerplate_docs=a.boilerplate_docs,
                             min_doc_chars=a.min_doc_chars))
    with open(os.path.join(a.out, "cleaning_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # ---- human-readable report for the data card ------------------------------------------------
    mb = lambda x: f"{x/1e6:,.1f}"
    out = ["# Cleaning report\n", "## Per source\n",
           "| source | docs in | raw MB | cleaned MB | docs out |", "|---|---:|---:|---:|---:|"]
    for s, p in per.items():
        out.append(f"| {s} | {p['docs_in']:,} | {mb(p['raw_bytes'])} | {mb(p['bytes_out'])} | {p['docs_out']:,} |")
    out += ["", "## What each step removed (characters)\n", "| source | normalise (net) | empty brackets | non-Urdu lines | boilerplate lines | short docs | duplicate docs |", "|---|---:|---:|---:|---:|---:|---:|"]
    for s, p in per.items():
        out.append(f"| {s} | {p['raw_chars']-p['norm_chars']:,} | {p['norm_chars']-p['paren_chars']:,} | "
                   f"{p['lang_chars']:,} ({p['lang_lines']:,} lines) | {p['bp_chars']:,} ({p['bp_lines']:,} lines) | "
                   f"{p['short_chars']:,} ({p['short_docs']:,} docs) | {p['dup_chars']:,} ({p['dup_docs']:,} docs) |")
    out += ["", "## Totals\n", f"- documents: {n:,}", f"- words (whitespace tokens): {words_total:,}",
            f"- unique words: {len(vocab):,}", ""]
    out += ["| split | docs | MB | words |", "|---|---:|---:|---:|"]
    for name, s in split_stats.items():
        out.append(f"| {name} | {s['docs']:,} | {s['mb']} | {s['words']:,} |")
    with open(os.path.join(a.out, "cleaning_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\nTotal time {time.time()-t0:.0f}s. Files written to {a.out}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
