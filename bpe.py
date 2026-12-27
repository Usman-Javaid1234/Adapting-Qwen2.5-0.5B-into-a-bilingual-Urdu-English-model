"""
Byte-level BPE tokenizer, written from scratch (standard library + `regex` + numpy only).

IDs
  0..255   the 256 raw bytes (the base vocabulary)
  256      <|endoftext|>  (special: never split, never merged, never counted in training)
  257..    one ID per learned merge, in the order the merges were learned
           (49,743 merges  ->  IDs 257..49,999  ->  vocabulary size 50,000)

Pieces
  PRETOKEN_PATTERN   Urdu-aware pre-tokenizer (words never merge across its boundaries)
  count_words_*      count pre-tokens in a corpus (the only part of training that touches the text)
  train_reference    slow, obviously-correct trainer: recounts every pair after every merge
  train_fast         fast trainer: unique words weighted by frequency, pair -> words index,
                     incremental count updates, lazy max-heap
  BPETokenizer       encode / decode / save / load

Tie-break (both trainers, and the rule the assignment fixes): if several pairs have the same
count, merge the GREATER pair, comparing pairs as tuples of bytes: (bytes_of_left, bytes_of_right).

Normalisation is NOT done here. The tokenizer is lossless: decode(encode(s)) == s for every
Python string, including lone surrogates, emoji, English, newlines and the empty string.
"""
import heapq
import json
import multiprocessing as mp
import os
import time
from collections import Counter

import regex

EOT = "<|endoftext|>"
EOT_BYTES = EOT.encode("utf-8")
EOT_ID = 256
FIRST_MERGE_ID = 257

# --------------------------------------------------------------------------------------
# Pre-tokenizer.  Alternatives are tried left to right at each position:
#   1. English contractions            's 't 're 've 'm 'll 'd
#   2. optional single space + a run of letters / combining marks / ZWNJ / ZWJ  -> a WORD
#      (\p{M} keeps Urdu diacritics - zabar, zer, pesh, shadda... - and hamza/madda marks
#       inside the word; U+200C/U+200D keep joiners from splitting a word)
#   3. optional single space + a run of digits (any script)
#   4. optional single space + a run of anything else (punctuation, symbols, emoji, ۔ ،)
#   5. whitespace not followed by a non-space (so that ONE final space is left for the next word)
#   6. any remaining whitespace
# The leading space therefore belongs to the FOLLOWING word (" کتاب"), as the assignment asks.
# Every character matches some alternative, so "".join(PRETOKEN.findall(s)) == s always.
# --------------------------------------------------------------------------------------
PRETOKEN_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d"
    r"| ?[\p{L}\p{M}‌‍]+"
    r"| ?\p{N}+"
    r"| ?[^\s\p{L}\p{M}\p{N}‌‍]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
PRETOKEN = regex.compile(PRETOKEN_PATTERN)


def pretokenize(text):
    return PRETOKEN.findall(text)


def _to_bytes(s):
    # surrogatepass: a lone surrogate (not valid UTF-8) is still encoded, so nothing is ever lost
    return s.encode("utf-8", "surrogatepass")


# --------------------------------------------------------------------------------------
# Counting words (parallel, over a big file)
# --------------------------------------------------------------------------------------
def count_words_text(text):
    """Counter {pre-token string: count}. <|endoftext|> is cut out first, so it is never a word."""
    c = Counter()
    for piece in text.split(EOT):
        c.update(PRETOKEN.findall(piece))
    return c


def split_points(path, n_chunks):
    """Byte ranges [(start, end), ...] covering the file; every range ends right after a
    <|endoftext|>, so chunks never cut a document or the marker in half."""
    size = os.path.getsize(path)
    L = len(EOT_BYTES)
    ends = []
    with open(path, "rb") as f:
        for i in range(1, n_chunks):
            target = size * i // n_chunks
            f.seek(target)
            carry, block_start, end = b"", target, size
            while True:
                block = f.read(1 << 20)
                if not block:
                    end = size
                    break
                data = carry + block
                j = data.find(EOT_BYTES)
                if j >= 0:
                    end = block_start - len(carry) + j + L
                    break
                carry = data[-(L - 1):]
                block_start += len(block)
            if end > (ends[-1] if ends else 0):
                ends.append(end)
    if not ends or ends[-1] != size:
        ends.append(size)
    starts = [0] + ends[:-1]
    return list(zip(starts, ends))


def read_chunk(path, start, end):
    with open(path, "rb") as f:
        f.seek(start)
        return f.read(end - start).decode("utf-8")


def _count_chunk(args):
    path, start, end = args
    return count_words_text(read_chunk(path, start, end))


def count_words_file(path, workers=None, chunk_mb=16, log=print):
    """Counter {word string: count} for a whole file, using several processes."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    n_chunks = max(workers * 2, os.path.getsize(path) // (chunk_mb << 20))
    ranges = split_points(path, n_chunks)
    total = Counter()
    t0 = time.time()
    with mp.Pool(workers) as pool:
        for k, c in enumerate(pool.imap_unordered(_count_chunk, [(path, s, e) for s, e in ranges]), 1):
            total.update(c)
            if log:
                log(f"  counted chunk {k}/{len(ranges)}  unique words so far {len(total):,}  ({time.time()-t0:.0f}s)")
    return total


def words_to_bytes(word_counts):
    """{str: n} -> {bytes: n}.  Distinct strings give distinct bytes, so nothing collides."""
    return {_to_bytes(w): n for w, n in word_counts.items()}


# --------------------------------------------------------------------------------------
# Training helpers
# --------------------------------------------------------------------------------------
def _merge_word(w, a, b, new):
    """Replace non-overlapping occurrences of (a, b) in list w by `new`, scanning left to
    right. Returns the new list, or None if (a, b) does not occur."""
    n = len(w)
    out = []
    i = 0
    changed = False
    while i < n:
        if i < n - 1 and w[i] == a and w[i + 1] == b:
            out.append(new)
            i += 2
            changed = True
        else:
            out.append(w[i])
            i += 1
    return out if changed else None


def _inverted(bs):
    """Sort key that ORDERS BYTES IN REVERSE, so Python's min-heap pops the greatest bytes
    first. Each byte x becomes 255-x; the terminator 256 is larger than any of those, which
    makes a shorter string (a prefix) rank *smaller* in the original order, as bytes do."""
    return tuple(255 - x for x in bs) + (256,)


def _base_vocab():
    return [bytes([i]) for i in range(256)] + [EOT_BYTES]


# --------------------------------------------------------------------------------------
# Reference trainer: simple and slow. After EVERY merge it recounts every adjacent pair over
# every word occurrence in the corpus.
# --------------------------------------------------------------------------------------
def train_reference(word_occurrences, num_merges, log=None):
    """word_occurrences: list of bytes, one entry per word OCCURRENCE (repeats included).
    Returns the list of merges [(left_id, right_id), ...]."""
    words = [list(w) for w in word_occurrences]
    vocab = _base_vocab()
    merges = []
    for m in range(num_merges):
        counts = Counter()
        for w in words:
            for p in zip(w, w[1:]):
                counts[p] += 1
        if not counts:
            break
        best = max(counts, key=lambda p: (counts[p], (vocab[p[0]], vocab[p[1]])))
        new_id = len(vocab)
        vocab.append(vocab[best[0]] + vocab[best[1]])
        merges.append(best)
        for i, w in enumerate(words):
            nw = _merge_word(w, best[0], best[1], new_id)
            if nw is not None:
                words[i] = nw
        if log and (m + 1) % 100 == 0:
            log(f"  [reference] merge {m+1}/{num_merges}")
    return merges


# --------------------------------------------------------------------------------------
# Fast trainer.
#   words[i]   token list of unique word i        freqs[i]  how often it occurs
#   counts     pair -> total count (sum of freq over all its adjacent occurrences)
#   where      pair -> list of word indices that (may) contain the pair; entries can be stale
#              (the word changed since) - that is checked when the merge is applied
#   heap       lazy max-heap of (-count, inverted left bytes, inverted right bytes, pair)
# Per merge only the words that contain the chosen pair are touched: their old pairs are
# subtracted and their new pairs added (so the counts are exactly what a full recount gives).
# Counts of existing pairs only ever go DOWN, so a heap entry is either exact or too high;
# a too-high one is noticed when it reaches the top and is re-pushed with the true count.
# --------------------------------------------------------------------------------------
def train_fast(word_counts, num_merges, log=print, log_every=500):
    """word_counts: {bytes: count} (unique words). Returns merges [(left_id, right_id), ...]."""
    items = list(word_counts.items())
    words = [list(w) for w, _ in items]
    freqs = [n for _, n in items]
    del items

    token_bytes = _base_vocab()
    inv = [_inverted(b) for b in token_bytes]

    counts, where = {}, {}
    for i, w in enumerate(words):
        if len(w) < 2:
            continue
        f = freqs[i]
        seen = set()
        for p in zip(w, w[1:]):
            counts[p] = counts.get(p, 0) + f
            if p not in seen:
                seen.add(p)
                lst = where.get(p)
                if lst is None:
                    where[p] = [i]
                else:
                    lst.append(i)
    heap = [(-c, inv[p[0]], inv[p[1]], p) for p, c in counts.items()]
    heapq.heapify(heap)
    if log:
        log(f"  [fast] {len(words):,} unique words, {len(counts):,} distinct pairs at start")

    merges = []
    t0 = time.time()
    for m in range(num_merges):
        best = None
        while heap:
            negc, _, _, p = heap[0]
            c = counts.get(p, 0)
            if c <= 0:                                   # pair vanished
                heapq.heappop(heap)
            elif -negc != c:                             # stale: count has dropped since pushed
                heapq.heapreplace(heap, (-c, inv[p[0]], inv[p[1]], p))
            else:
                best = p
                heapq.heappop(heap)
                break
        if best is None:
            break
        a, b = best
        new_id = len(token_bytes)
        nb = token_bytes[a] + token_bytes[b]
        token_bytes.append(nb)
        inv.append(_inverted(nb))
        merges.append(best)

        touched = set()
        for i in where.pop(best, ()):
            w = words[i]
            nw = _merge_word(w, a, b, new_id)
            if nw is None:                               # stale index entry
                continue
            f = freqs[i]
            for p in zip(w, w[1:]):
                counts[p] -= f
            added = set()
            for p in zip(nw, nw[1:]):
                counts[p] = counts.get(p, 0) + f
                if (p[0] == new_id or p[1] == new_id) and p not in added:
                    added.add(p)
                    lst = where.get(p)
                    if lst is None:
                        where[p] = [i]
                    else:
                        lst.append(i)
            touched |= added
            words[i] = nw
        counts.pop(best, None)                           # fully merged away
        for p in touched:
            c = counts[p]
            if c > 0:
                heapq.heappush(heap, (-c, inv[p[0]], inv[p[1]], p))

        if log and ((m + 1) % log_every == 0 or m == 0):
            el = time.time() - t0
            log(f"  [fast] merge {m+1:,}/{num_merges:,}  count={-negc:,}  "
                f"{token_bytes[new_id]!r}  elapsed {el:.0f}s  eta {el/(m+1)*(num_merges-m-1):.0f}s")
    return merges


# --------------------------------------------------------------------------------------
# The tokenizer
# --------------------------------------------------------------------------------------
class BPETokenizer:
    def __init__(self, merges=None):
        self.merges = [tuple(m) for m in (merges or [])]
        self.vocab = _base_vocab()                       # id -> bytes
        self.ranks = {}                                  # (left_id, right_id) -> rank
        for r, (a, b) in enumerate(self.merges):
            self.ranks[(a, b)] = r
            self.vocab.append(self.vocab[a] + self.vocab[b])
        self._cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab)

    # ---- training -------------------------------------------------------------------
    @classmethod
    def train(cls, word_counts, vocab_size=50000, fast=True, log=print):
        """word_counts: {bytes: count}.  (For the reference trainer pass word occurrences
        through train_reference directly.)"""
        n = vocab_size - FIRST_MERGE_ID
        merges = train_fast(word_counts, n, log=log)
        return cls(merges)

    # ---- encoding ---------------------------------------------------------------------
    def _encode_word(self, s):
        out = self._cache.get(s)
        if out is not None:
            return out
        ids = list(_to_bytes(s))
        ranks = self.ranks
        while len(ids) >= 2:
            best, best_rank = None, None
            for p in zip(ids, ids[1:]):
                r = ranks.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = p, r
            if best is None:
                break
            ids = _merge_word(ids, best[0], best[1], FIRST_MERGE_ID + best_rank)
        out = tuple(ids)
        if len(self._cache) > 2_000_000:
            self._cache.clear()
        self._cache[s] = out
        return out

    def encode(self, text):
        out = []
        for k, piece in enumerate(text.split(EOT)):
            if k:
                out.append(EOT_ID)
            for w in PRETOKEN.findall(piece):
                out.extend(self._encode_word(w))
        return out

    # ---- decoding ---------------------------------------------------------------------
    def decode_bytes(self, ids):
        return b"".join(self.vocab[i] for i in ids)

    def decode(self, ids):
        b = self.decode_bytes(ids)
        try:
            return b.decode("utf-8", "surrogatepass")
        except UnicodeDecodeError:                       # an arbitrary ID list can cut a character
            return b.decode("utf-8", "replace")

    # ---- save / load ------------------------------------------------------------------
    def save(self, path):
        data = {
            "format": "urdu-bpe-v1",
            "vocab_size": self.vocab_size,
            "special_tokens": {EOT: EOT_ID},
            "pretoken_pattern": PRETOKEN_PATTERN,
            "num_merges": len(self.merges),
            "merges": [list(m) for m in self.merges],     # in learned order; merge r has ID 257+r
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["pretoken_pattern"] == PRETOKEN_PATTERN, "pre-tokenizer pattern changed since training"
        return cls(data["merges"])
