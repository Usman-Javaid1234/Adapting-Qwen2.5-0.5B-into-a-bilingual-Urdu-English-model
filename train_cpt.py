#!/usr/bin/env python3
"""
Stage 2: continual pre-training (CPT) of Qwen2.5-0.5B with LoRA, next-token prediction on a
mix of the Urdu and English pools written by prepare_cpt.py.

One run = one Urdu/English ratio and one token budget. The same script serves the Q1
ablations and the main run, e.g.

  python train_cpt.py --quick                                  # ~2 min pilot: speed + memory
  python train_cpt.py --urdu-frac 1.00 --tokens 10000000       # Q1 ablation runs
  python train_cpt.py --urdu-frac 0.75 --tokens 10000000
  python train_cpt.py --urdu-frac 0.50 --tokens 10000000
  python train_cpt.py --urdu-frac 0.75 --tokens 40000000       # main CPT run
  python train_cpt.py ... --resume                             # continue after a crash
  python train_cpt.py --full --quick                           # full fine-tuning pilot

--full: full fine-tuning instead of LoRA. All weights train, with 8-bit AdamW (bitsandbytes)
so it fits in 8 GB: fp32 master weights + bf16 autocast, micro-batch 1 x 32 by default,
learning rate 2e-5 by default. Slower than LoRA and uses about 6.5-7 GB. Output: merged/ only.

Output folder (default runs/cpt_u75_10M):
  metrics.jsonl      one line per log/eval: step, tokens seen, train loss, Urdu and English
                     validation loss, perplexity and bits per byte (for the loss curves)
  run_config.json    every setting of the run
  checkpoint-*/      Trainer checkpoints (the last two are kept; used by --resume)
  adapter/           the final LoRA adapter (small; this goes to the Hub)
  merged/            base + adapter merged into one model (start point for SFT)

The validation loss is measured before the first step too, so step 0 is the untouched base
model. That gives the "before CPT" perplexity for free.
"""
import argparse
import json
import math
import os
import shutil
import time

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback,
                          TrainingArguments)
from peft import LoraConfig, get_peft_model

from cpt_data import BLOCK, PackedMix, PackedPool

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class MetricsLogger(TrainerCallback):
    """Appends every log entry to metrics.jsonl, adds tokens seen, perplexity and bits per
    byte, and prints throughput and an ETA."""

    def __init__(self, path, tokens_per_step, bytes_per_token, total_steps):
        self.path, self.tps, self.bpt, self.total = path, tokens_per_step, bytes_per_token, total_steps
        self.t0 = None
        self.step0 = 0

    def on_train_begin(self, args, state, control, **kw):
        self.t0, self.step0 = time.time(), state.global_step

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs:
            return
        rec = {"step": state.global_step, "tokens_seen": state.global_step * self.tps}
        rec.update({k: v for k, v in logs.items() if isinstance(v, (int, float))})
        for name in ("urdu", "english"):
            loss = logs.get(f"eval_{name}_loss")
            if loss is not None:
                rec[f"{name}_ppl"] = round(math.exp(loss), 4)
                rec[f"{name}_bpb"] = round(loss / math.log(2) / self.bpt[name], 4)
        if "loss" in logs and self.t0 and state.global_step > self.step0:
            el = time.time() - self.t0
            done = state.global_step - self.step0
            tok_s = done * self.tps / el
            rec["tokens_per_sec"] = round(tok_s)
            eta = (self.total - state.global_step) * el / done
            print(f"  step {state.global_step}/{self.total}  loss {logs['loss']:.4f}  "
                  f"{tok_s:,.0f} tok/s  ETA {eta / 60:.0f} min  "
                  f"GPU peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
                  if torch.cuda.is_available() else
                  f"  step {state.global_step}/{self.total}  loss {logs['loss']:.4f}  {tok_s:,.0f} tok/s",
                  flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join("data", "cpt"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--urdu-frac", type=float, default=0.75)
    ap.add_argument("--tokens", type=int, default=10_000_000, help="training tokens for this run")
    ap.add_argument("--out", default=None, help="default runs/cpt_u<pct>_<tokens>M")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=None, help="default 2e-4 (LoRA) or 2e-5 (--full)")
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--micro-batch", type=int, default=None, help="sequences per forward pass (2; --full: 1)")
    ap.add_argument("--grad-accum", type=int, default=None, help="micro-batches per step (16; --full: 32)")
    ap.add_argument("--full", action="store_true", help="full fine-tuning with 8-bit AdamW instead of LoRA")
    ap.add_argument("--eval-blocks", type=int, default=200, help="validation blocks per language")
    ap.add_argument("--evals", type=int, default=10, help="validation passes during the run")
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--mix-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-grad-ckpt", action="store_true", help="faster but needs more memory")
    ap.add_argument("--no-merge", action="store_true", help="skip saving the merged model")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    ap.add_argument("--quick", action="store_true", help="20-step pilot to measure speed and memory")
    a = ap.parse_args()
    a.lr = a.lr if a.lr is not None else (2e-5 if a.full else 2e-4)
    a.micro_batch = a.micro_batch or (1 if a.full else 2)
    a.grad_accum = a.grad_accum or (32 if a.full else 16)

    if a.quick:
        a.tokens = 20 * a.micro_batch * a.grad_accum * BLOCK
        a.eval_blocks, a.evals, a.save_steps = 20, 2, 10**9
        a.out = a.out or os.path.join("runs", "cpt_quick" + ("_full" if a.full else ""))
    a.out = a.out or os.path.join("runs", f"cpt_u{round(a.urdu_frac * 100)}_{a.tokens / 1e6:g}M"
                                  + ("_full" if a.full else ""))
    if a.quick and os.path.isdir(a.out):
        shutil.rmtree(a.out)                  # a pilot always starts clean
    os.makedirs(a.out, exist_ok=True)
    done_cfg = os.path.join(a.out, "run_config.json")
    if not a.quick and (os.path.isdir(os.path.join(a.out, "adapter")) or os.path.isdir(os.path.join(a.out, "merged"))) \
            and os.path.exists(done_cfg):
        with open(done_cfg, encoding="utf-8") as f:
            if "finished" in json.load(f):
                print(f"{a.out} already finished; skipping (delete the folder to run it again)")
                return

    with open(os.path.join(a.data, "cpt_stats.json"), encoding="utf-8") as f:
        stats = json.load(f)
    if stats["meta"]["block"] != BLOCK:
        raise SystemExit(f"pools were built with block {stats['meta']['block']}, expected {BLOCK}")
    bpt = {"urdu": stats["pools"]["urdu_val"]["bytes_per_token"],
           "english": stats["pools"]["en_val"]["bytes_per_token"]}

    # ---- data ------------------------------------------------------------------------------
    p = lambda name: os.path.join(a.data, f"{name}.bin")
    train_ds = PackedMix(p("urdu_train"), p("en_train"), a.tokens, a.urdu_frac, seed=a.mix_seed)
    eval_ds = {"urdu": PackedPool(p("urdu_val"), a.eval_blocks),
               "english": PackedPool(p("en_val"), a.eval_blocks)}
    tokens_per_step = a.micro_batch * a.grad_accum * BLOCK
    total_steps = math.ceil(len(train_ds) / (a.micro_batch * a.grad_accum))
    eval_steps = max(1, total_steps // a.evals)
    print(f"train: {train_ds.describe()}")
    print(f"{total_steps} optimizer steps of {tokens_per_step:,} tokens; validation every "
          f"{eval_steps} steps on {a.eval_blocks} blocks per language")

    # ---- model + LoRA ----------------------------------------------------------------------
    torch.backends.cuda.matmul.allow_tf32 = True
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    # full fine-tuning keeps fp32 master weights (bf16 weights would round small updates away)
    load_dtype = torch.float32 if (a.full or not use_bf16) else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=load_dtype, attn_implementation="sdpa")
    model.config.use_cache = False
    if not a.full:
        lora = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                          target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, lora)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"{'full fine-tuning' if a.full else f'LoRA r={a.lora_r}'}: {n_train:,} trainable of "
          f"{n_all:,} parameters ({100 * n_train / n_all:.2f}%)")
    optim = "adamw_torch"
    if a.full:
        if torch.cuda.is_available():
            try:
                import bitsandbytes  # noqa: F401
            except ImportError:
                raise SystemExit("--full needs bitsandbytes:  pip install bitsandbytes")
            optim = "adamw_bnb_8bit"
        else:
            print("no GPU: using plain AdamW instead of 8-bit AdamW")

    args = TrainingArguments(
        output_dir=a.out,
        per_device_train_batch_size=a.micro_batch,
        per_device_eval_batch_size=a.micro_batch,
        gradient_accumulation_steps=a.grad_accum,
        max_steps=total_steps,
        learning_rate=a.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(a.warmup_frac * total_steps)),
        weight_decay=0.0,
        max_grad_norm=1.0,
        bf16=use_bf16,
        gradient_checkpointing=not a.no_grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=max(1, min(10, total_steps // 50)),
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="no" if a.quick else "steps",
        save_steps=a.save_steps,
        save_total_limit=1 if a.full else 2,  # a full checkpoint is ~3 GB
        optim=optim,
        dataloader_num_workers=0,             # Windows-safe; reading the memory map is fast
        remove_unused_columns=False,
        report_to="none",
        seed=a.seed,
        disable_tqdm=False,
    )
    logger = MetricsLogger(os.path.join(a.out, "metrics.jsonl"), tokens_per_step, bpt, total_steps)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
                      callbacks=[logger])

    cfg = dict(vars(a), total_steps=total_steps, tokens_per_step=tokens_per_step,
               eval_steps=eval_steps, trainable_params=n_train, total_params=n_all,
               bf16=use_bf16, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               train_mix=train_ds.describe(), data_meta=stats["meta"],
               started=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(os.path.join(a.out, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    has_ckpt = any(d.startswith("checkpoint-") for d in os.listdir(a.out))
    if a.resume and has_ckpt:
        print("resuming from the last checkpoint ...")
        trainer.train(resume_from_checkpoint=True)
    else:
        if has_ckpt:
            raise SystemExit(f"{a.out} already has checkpoints: add --resume, or pick another --out")
        if os.path.exists(os.path.join(a.out, "metrics.jsonl")):
            os.remove(os.path.join(a.out, "metrics.jsonl"))
        print("validation of the untouched base model (step 0) ...")
        trainer.evaluate()                     # LoRA starts as a no-op, so this IS the base model
        t0 = time.time()
        trainer.train()
        print(f"training took {(time.time() - t0) / 60:.1f} min")
    final = trainer.evaluate()
    print({k: round(v, 4) for k, v in final.items() if k.endswith("_loss")})

    # ---- save ------------------------------------------------------------------------------
    if a.full:
        model.config.use_cache = True
        model.to(torch.bfloat16).save_pretrained(os.path.join(a.out, "merged"))
        AutoTokenizer.from_pretrained(a.model).save_pretrained(os.path.join(a.out, "merged"))
    else:
        model.save_pretrained(os.path.join(a.out, "adapter"))
        if not a.no_merge:
            merged = model.merge_and_unload()
            merged.config.use_cache = True
            merged.save_pretrained(os.path.join(a.out, "merged"))
            AutoTokenizer.from_pretrained(a.model).save_pretrained(os.path.join(a.out, "merged"))
    with open(os.path.join(a.out, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(cfg, finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                       final_eval={k: v for k, v in final.items() if isinstance(v, (int, float))}),
                  f, indent=2)
    print(f"saved {'full model' if a.full else 'adapter' + ('' if a.no_merge else ' and merged model')} to {a.out}")


if __name__ == "__main__":
    main()
