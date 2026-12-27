"""
Shared helpers for continual pre-training (CPT) data.

Pools (written by prepare_cpt.py, read by train_cpt.py and eval_ppl.py)
  A pool is a flat file of uint32 token IDs: documents tokenized with Qwen's tokenizer, each
  followed by <|endoftext|>, concatenated, and cut to a whole number of BLOCK-token blocks.
  Block i = tokens[i*BLOCK:(i+1)*BLOCK]. uint32 because Qwen's vocabulary (151,665 IDs)
  does not fit in uint16.

Mixes (built on the fly, nothing extra on disk)
  mix_plan(total_tokens, urdu_frac, ...) chooses which blocks a run trains on:
  - the Urdu blocks are always a PREFIX of the Urdu pool (blocks 0..n_u-1), and the same holds
    for English, so a run with less Urdu sees a subset of the Urdu that a run with more Urdu
    sees. Only the ratio changes between ablation runs, never the data itself.
  - the chosen blocks are shuffled together with a fixed seed.
"""
import os

import numpy as np

try:
    import torch
    _DatasetBase = torch.utils.data.Dataset
except ImportError:                     # lets the numpy parts run (and be tested) without torch
    torch = None
    _DatasetBase = object

BLOCK = 1024
DTYPE = np.uint32
EOS_TOKEN = "<|endoftext|>"


def load_pool(path, block=BLOCK):
    """Read-only memory map of a pool, shaped (n_blocks, block)."""
    arr = np.memmap(path, dtype=DTYPE, mode="r")
    n = len(arr) // block
    return arr[: n * block].reshape(n, block)


def pool_blocks(path, block=BLOCK):
    return os.path.getsize(path) // (np.dtype(DTYPE).itemsize * block)


def mix_plan(total_tokens, urdu_frac, n_urdu_avail, n_en_avail, block=BLOCK, seed=0):
    """Return (source, index) arrays, one entry per training block, shuffled.
    source 0 = Urdu pool, 1 = English pool; index = block number inside that pool."""
    if not 0.0 <= urdu_frac <= 1.0:
        raise ValueError("urdu_frac must be between 0 and 1")
    n = total_tokens // block
    n_u = int(round(n * urdu_frac))
    n_e = n - n_u
    if n_u > n_urdu_avail:
        raise ValueError(f"need {n_u:,} Urdu blocks but the pool has {n_urdu_avail:,}; "
                         f"rerun prepare_cpt.py with a larger --urdu-tokens")
    if n_e > n_en_avail:
        raise ValueError(f"need {n_e:,} English blocks but the pool has {n_en_avail:,}; "
                         f"rerun prepare_cpt.py with a larger --english-tokens")
    src = np.concatenate([np.zeros(n_u, np.uint8), np.ones(n_e, np.uint8)])
    idx = np.concatenate([np.arange(n_u), np.arange(n_e)]).astype(np.int64)
    perm = np.random.default_rng(seed).permutation(n)
    return src[perm], idx[perm]


class PackedMix(_DatasetBase):
    """Map-style dataset of packed blocks for causal LM training (labels = input_ids; the
    model shifts them by one internally).

    The memory maps are opened lazily in each process, so DataLoader workers on Windows
    (which pickle the dataset) do not copy the whole pool."""

    def __init__(self, urdu_path, en_path, total_tokens, urdu_frac, seed=0, block=BLOCK):
        self.paths = (urdu_path, en_path)
        self.block = block
        n_u = pool_blocks(urdu_path, block)
        n_e = pool_blocks(en_path, block) if en_path else 0
        self.src, self.idx = mix_plan(total_tokens, urdu_frac, n_u, n_e, block, seed)
        self._pools = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_pools"] = None
        return state

    def _open(self):
        if self._pools is None:
            self._pools = [load_pool(p, self.block) if p else None for p in self.paths]
        return self._pools

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        pool = self._open()[self.src[i]]
        row = np.array(pool[self.idx[i]], dtype=np.int64)
        if torch is None:
            return {"input_ids": row, "labels": row.copy()}
        t = torch.from_numpy(row)
        return {"input_ids": t, "labels": t.clone()}

    def describe(self):
        n_u = int((self.src == 0).sum())
        n_e = int((self.src == 1).sum())
        return (f"{len(self):,} blocks x {self.block} = {len(self) * self.block:,} tokens "
                f"(Urdu {n_u:,} blocks, English {n_e:,} blocks)")


class PackedPool(_DatasetBase):
    """All blocks of one pool, in order (for validation loss / perplexity)."""

    def __init__(self, path, max_blocks=0, block=BLOCK):
        self.path, self.block = path, block
        n = pool_blocks(path, block)
        self.n = min(n, max_blocks) if max_blocks else n
        self._pool = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_pool"] = None
        return state

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self._pool is None:
            self._pool = load_pool(self.path, self.block)
        row = np.array(self._pool[i], dtype=np.int64)
        if torch is None:
            return {"input_ids": row, "labels": row.copy()}
        t = torch.from_numpy(row)
        return {"input_ids": t, "labels": t.clone()}
