#!/usr/bin/env python3
"""
Stage 1 (CPT data): tokenize the Urdu corpus and an English replay set with Qwen2.5's
tokenizer and write four token pools:

  data/cpt/urdu_val.bin    all of val.txt          (held-out Urdu, for perplexity)
  data/cpt/urdu_train.bin  first --urdu-tokens of train.txt
  data/cpt/en_val.bin      first --english-val-tokens of the English source (held out)
  data/cpt/en_train.bin    the next --english-tokens of the English source
  data/cpt/en_val.txt      the English validation documents as text (for the record)
  data/cpt/cpt_stats.json  documents, words, bytes, tokens, tokens/word, bytes/token per pool

The Urdu/English RATIO is not fixed here: train_cpt.py picks blocks from these pools for each
run (see cpt_data.mix_plan), so all ablation runs share one tokenization.

train.txt was shuffled by document when it was built (clean_corpus.py, seed 1337), so its
first N documents are a random sample of all three sources.

Usage (Windows PowerShell, from the project folder):
  python prepare_cpt.py --quick                     # 1-minute test, writes data/cpt_quick
  python prepare_cpt.py                             # real run, writes data/cpt
  python prepare_cpt.py --english path\\to\\file.parquet   # use a downloaded English file
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

from cpt_data import BLOCK, DTYPE, EOS_TOKEN, load_pool
from text_clean import clean_english, clean_urdu

DOC_SEP = "<|endoftext|>"     # the separator line used in train.txt / val.txt


# --------------------------------------------------------------------------------------
# Document sources
# --------------------------------------------------------------------------------------
def iter_corpus_docs(path):
    """Documents of a train.txt-style file: text, then a line '<|endoftext|>'."""
    buf = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.rstrip("\n") == DOC_SEP:
                if buf:
                    yield "".join(buf).rstrip("\n")
                buf = []
            else:
                buf.append(line)
    if buf and "".join(buf).strip():
        yield "".join(buf).rstrip("\n")


def iter_english_docs(source):
    """'fineweb' streams FineWeb-Edu (sample-10BT) from the Hugging Face Hub; otherwise a
    local .parquet / .jsonl / .txt file with a 'text' field (or <|endoftext|> separators)."""
    if source == "fineweb":
        from datasets import load_dataset
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT",
                          split="train", streaming=True)
        for ex in ds:
            yield ex["text"]
    elif source.endswith(".parquet"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(source)
        for batch in pf.iter_batches(columns=["text"], batch_size=1000):
            for t in batch.column(0).to_pylist():
                yield t
    elif source.endswith(".jsonl"):
        with open(source, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)["text"]
    elif source.endswith(".txt"):
        yield from iter_corpus_docs(source)
    else:
        sys.exit(f"unknown English source: {source}")


def unique(docs, counter):
    """Skip exact duplicate documents (so en_val and en_train never share a document)."""
    seen = set()
    for d in docs:
        h = hash(d)
        if h in seen:
            counter["duplicates_skipped"] += 1
            continue
        seen.add(h)
        yield d


# --------------------------------------------------------------------------------------
# Writing one pool
# --------------------------------------------------------------------------------------
def write_pool(name, docs, cleaner, tok, eos_id, out_dir, budget, block, batch_docs,
               keep_text_path=None, log_every=5_000_000):
    """Clean, tokenize and append documents (each + EOS) to <name>.bin until `budget` tokens
    (0 = no limit). The file is then cut to a whole number of blocks.
    Returns (statistics, leftover raw documents of the last batch that were not used)."""
    path = os.path.join(out_dir, f"{name}.bin")
    st = dict(docs=0, empty_after_cleaning=0, words=0, utf8_bytes=0, stream_tokens=0)
    t0, next_log = time.time(), log_every
    text_out = open(keep_text_path, "w", encoding="utf-8", newline="\n") if keep_text_path else None
    done, leftover = False, []
    with open(path, "wb") as f:
        while not done:
            raw = list(itertools.islice(docs, batch_docs))
            if not raw:
                break
            texts = [cleaner(t) for t in raw]
            pos = [j for j, t in enumerate(texts) if t]
            st["empty_after_cleaning"] += len(texts) - len(pos)
            if not pos:
                continue
            ids_list = tok([texts[j] for j in pos], add_special_tokens=False,
                           return_attention_mask=False)["input_ids"]
            chunk = []
            for j, ids in zip(pos, ids_list):
                text = texts[j]
                chunk.extend(ids)
                chunk.append(eos_id)
                st["docs"] += 1
                st["words"] += len(text.split())
                st["utf8_bytes"] += len(text.encode("utf-8"))
                st["stream_tokens"] += len(ids) + 1
                if text_out:
                    text_out.write(text + "\n" + DOC_SEP + "\n")
                if budget and st["stream_tokens"] >= budget:
                    done = True
                    leftover = raw[j + 1:]
                    break
            np.asarray(chunk, dtype=DTYPE).tofile(f)
            if st["stream_tokens"] >= next_log:
                print(f"  {name}: {st['stream_tokens']:,} tokens, {st['docs']:,} docs, "
                      f"{time.time() - t0:.0f}s", flush=True)
                next_log += log_every
        n_keep = (min(st["stream_tokens"], budget) if budget else st["stream_tokens"]) // block * block
        f.truncate(n_keep * np.dtype(DTYPE).itemsize)
    if text_out:
        text_out.close()
    st["blocks"] = n_keep // block
    st["tokens_kept"] = n_keep
    st["tokens_per_word"] = round(st["stream_tokens"] / max(1, st["words"]), 3)
    st["bytes_per_token"] = round(st["utf8_bytes"] / max(1, st["stream_tokens"]), 3)
    st["seconds"] = round(time.time() - t0, 1)
    print(f"  {name}: {st['blocks']:,} blocks ({n_keep:,} tokens) from {st['docs']:,} docs; "
          f"{st['tokens_per_word']} tokens/word, {st['bytes_per_token']} bytes/token, "
          f"{st['seconds']}s", flush=True)
    return st, leftover


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urdu-train", default=os.path.join("data", "corpus", "train.txt"))
    ap.add_argument("--urdu-val", default=os.path.join("data", "corpus", "val.txt"))
    ap.add_argument("--english", default="fineweb",
                    help="'fineweb' (stream from the Hub) or a local .parquet/.jsonl/.txt file")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--out", default=os.path.join("data", "cpt"))
    ap.add_argument("--urdu-tokens", type=int, default=36_000_000)
    ap.add_argument("--urdu-val-tokens", type=int, default=0, help="0 = all of val.txt")
    ap.add_argument("--english-tokens", type=int, default=12_000_000)
    ap.add_argument("--english-val-tokens", type=int, default=1_000_000)
    ap.add_argument("--block", type=int, default=BLOCK)
    ap.add_argument("--batch-docs", type=int, default=256)
    ap.add_argument("--quick", action="store_true", help="tiny budgets, output to data/cpt_quick")
    a = ap.parse_args()
    if a.quick:
        a.urdu_tokens, a.urdu_val_tokens = 300_000, 100_000
        a.english_tokens, a.english_val_tokens = 150_000, 50_000
        if a.out == os.path.join("data", "cpt"):
            a.out = os.path.join("data", "cpt_quick")
    os.makedirs(a.out, exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    tok.model_max_length = 10**9            # silence "sequence longer than max length" warnings
    eos_id = tok.convert_tokens_to_ids(EOS_TOKEN)
    if eos_id is None or eos_id == tok.unk_token_id:
        sys.exit(f"{EOS_TOKEN} is not a token of {a.tokenizer}")
    vocab = len(tok)
    print(f"tokenizer {a.tokenizer}: {vocab:,} tokens, {EOS_TOKEN} = {eos_id}")

    t0 = time.time()
    stats = {}
    common = dict(tok=tok, eos_id=eos_id, out_dir=a.out, block=a.block, batch_docs=a.batch_docs)
    print("Urdu validation ...")
    stats["urdu_val"], _ = write_pool("urdu_val", iter_corpus_docs(a.urdu_val), clean_urdu,
                                      budget=a.urdu_val_tokens, **common)
    print("Urdu train ...")
    stats["urdu_train"], _ = write_pool("urdu_train", iter_corpus_docs(a.urdu_train), clean_urdu,
                                        budget=a.urdu_tokens, **common)
    print(f"English ({a.english}) ...")
    dup = {"duplicates_skipped": 0}
    en_docs = unique(iter_english_docs(a.english), dup)   # ONE iterator: val documents first,
    stats["en_val"], rest = write_pool(                   # train continues right after them
        "en_val", en_docs, clean_english, budget=a.english_val_tokens,
        keep_text_path=os.path.join(a.out, "en_val.txt"), **common)
    stats["en_train"], _ = write_pool("en_train", itertools.chain(rest, en_docs), clean_english,
                                      budget=a.english_tokens, **common)
    stats["en_train"]["english_duplicates_skipped"] = dup["duplicates_skipped"]
    en_docs.close()          # stop the FineWeb stream (its background download) right away

    # ---- sanity checks ----------------------------------------------------------------
    for name in stats:
        pool = load_pool(os.path.join(a.out, f"{name}.bin"), a.block)
        if len(pool) == 0:
            sys.exit(f"{name} is empty: check the input file / budget")
        mx = int(pool.max())
        assert mx < vocab, f"{name}: token id {mx} >= vocab {vocab}"
        stats[name]["max_token_id"] = mx
    sample = load_pool(os.path.join(a.out, "urdu_train.bin"), a.block)[0][:60]
    print("first Urdu training tokens decode to:", repr(tok.decode(sample.tolist())[:200]))

    meta = dict(tokenizer=a.tokenizer, vocab=vocab, eos_token=EOS_TOKEN, eos_id=eos_id,
                block=a.block, dtype="uint32", english_source=a.english,
                urdu_train=a.urdu_train, urdu_val=a.urdu_val,
                budgets=dict(urdu=a.urdu_tokens, urdu_val=a.urdu_val_tokens,
                             english=a.english_tokens, english_val=a.english_val_tokens),
                created=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=round(time.time() - t0, 1))
    with open(os.path.join(a.out, "cpt_stats.json"), "w", encoding="utf-8") as f:
        json.dump(dict(meta=meta, pools=stats), f, indent=2)

    print("\n| pool | docs | words | tokens kept | tokens/word | bytes/token |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, s in stats.items():
        print(f"| {name} | {s['docs']:,} | {s['words']:,} | {s['tokens_kept']:,} | "
              f"{s['tokens_per_word']} | {s['bytes_per_token']} |")
    print(f"\nDone in {time.time() - t0:.0f}s. Pools and cpt_stats.json are in {a.out}")


if __name__ == "__main__":
    main()
    # Every file is closed by now. Exit at once so that leftover background threads of the
    # streaming download cannot raise errors or retry while Python shuts down (seen on Windows).
    sys.stdout.flush()
    os._exit(0)
