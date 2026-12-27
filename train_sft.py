#!/usr/bin/env python3
"""
Stage 3: supervised fine-tuning (SFT) with LoRA in the ChatML format (chat_format.py).

The same script makes both models that Q2 compares; only the starting model differs:
  python train_sft.py --quick --model Qwen/Qwen2.5-0.5B                     # ~3 min pilot
  python train_sft.py --model Qwen/Qwen2.5-0.5B          --out runs/sft_base   # direct SFT
  python train_sft.py --model runs/cpt_u75_20M/merged    --out runs/sft_cpt    # CPT -> SFT

Chat tokens: in Qwen2.5 BASE models the ChatML tokens <|im_start|> / <|im_end|> are nearly
untrained, and LoRA alone cannot fix that (the embedding table is frozen and, in the 0.5B
model, it is also the output layer). The model then cannot emit <|im_end|> and never stops
cleanly. So the two rows of the embedding table for these tokens are trained too (PEFT
trainable_token_indices), after being reset to the mean embedding if they look untrained.
The norms are printed at start-up as evidence for the report.

--full: full fine-tuning instead of LoRA (all weights, 8-bit AdamW, fp32 master weights +
bf16 autocast, micro-batch 1 x 16, learning rate 1e-5 by default). The chat-token rows are
then trained as part of the whole embedding table. Output: merged/ only.

Packing: short examples are packed together into rows of up to --max-len tokens, so the
GPU is not mostly computing padding. Each example can only see itself: the collator passes
a block-diagonal causal attention mask and restarts position IDs at every example, so the
result matches training each example alone. Loss is on answer tokens only.

Output folder:
  metrics.jsonl, run_config.json, checkpoint-*/  (as in train_cpt.py; --resume works)
  adapter/     LoRA adapter (Hub)
  merged/      starting model + adapter merged: the finished chat model (eval, demo, Hub)
  samples.txt  answers to four fixed test prompts after training (quick sanity check)
"""
import argparse
import json
import math
import os
import random
import shutil
import time

import torch
import peft
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
from peft import LoraConfig, get_peft_model

from chat_format import IM_END, IM_START, encode_for_training, render_prompt, stop_token_ids

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SAMPLE_PROMPTS = [
    "پاکستان کا دارالحکومت کون سا شہر ہے؟ مختصر جواب دیں۔",
    "What are three benefits of drinking water? Answer briefly.",
    "Translate into Urdu: The weather is very pleasant today.",
    "اس جملے کا انگریزی میں ترجمہ کریں: مجھے کتابیں پڑھنا پسند ہے۔",
]


@torch.no_grad()
def prepare_chat_tokens(model, chat_ids, n_real, mode):
    """Report how trained the <|im_start|>/<|im_end|> rows look (norm compared with the
    median row) and, if they look untrained (or mode == 'yes'), reset them to the mean of
    all real token embeddings plus a little noise, so they start as 'average' tokens."""
    emb = model.get_input_embeddings().weight
    norms = emb[:n_real].float().norm(dim=1)
    med = norms.median().item()
    ratios = [round(norms[i].item() / med, 3) for i in chat_ids]
    a, b = emb[chat_ids[0]].float(), emb[chat_ids[1]].float()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    # untrained rows: unusual size, or the two rows are (nearly) the same vector
    looks_untrained = any(r < 0.5 or r > 2.0 for r in ratios) or cos > 0.95
    do_reset = mode == "yes" or (mode == "auto" and looks_untrained)
    print(f"chat token embedding norms / median norm: <|im_start|> {ratios[0]}, "
          f"<|im_end|> {ratios[1]}; cosine between them {cos:.3f} -> "
          f"{'look untrained' if looks_untrained else 'look trained'}; "
          f"{'resetting them to the mean embedding' if do_reset else 'keeping them'}")
    if do_reset:
        mean = emb[:n_real].float().mean(dim=0)
        g = torch.Generator().manual_seed(0)
        for i in chat_ids:
            noise = torch.randn(mean.shape, generator=g) * mean.norm() * 0.01
            emb[i] = (mean + noise).to(emb.dtype)
    return {"norm_ratios": ratios, "cosine": round(cos, 4), "looked_untrained": looks_untrained,
            "reset": do_reset}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def pack(examples, max_len, seed):
    """Greedy packing of shuffled (ids, labels) pairs into rows of at most max_len tokens.
    A row is a list of examples; returns rows and the fill ratio."""
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    rows, cur, cur_len = [], [], 0
    for i in order:
        n = len(examples[i][0])
        if cur and cur_len + n > max_len:
            rows.append(cur)
            cur, cur_len = [], 0
        cur.append(examples[i])
        cur_len += n
    if cur:
        rows.append(cur)
    fill = sum(len(e[0]) for e in examples) / (len(rows) * max_len)
    return rows, fill


class PackedCollator:
    """Rows of examples -> input_ids, labels, position_ids and a 4D boolean attention mask
    (True = may attend): causal inside each example, nothing across examples. Padding tokens
    only attend to themselves (keeps the softmax finite) and carry label -100."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, rows):
        L = max(sum(len(e[0]) for e in row) for row in rows)
        B = len(rows)
        ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        labels = torch.full((B, L), -100, dtype=torch.long)
        pos = torch.zeros((B, L), dtype=torch.long)
        seg = torch.full((B, L), -1, dtype=torch.long)
        for b, row in enumerate(rows):
            p = 0
            for k, (e_ids, e_lab) in enumerate(row):
                n = len(e_ids)
                ids[b, p:p + n] = torch.tensor(e_ids)
                labels[b, p:p + n] = torch.tensor(e_lab)
                pos[b, p:p + n] = torch.arange(n)
                seg[b, p:p + n] = k
                p += n
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool))
        same = (seg[:, :, None] == seg[:, None, :]) & (seg[:, :, None] >= 0)
        mask = (same & causal) | torch.eye(L, dtype=torch.bool)
        return {"input_ids": ids, "labels": labels, "position_ids": pos,
                "attention_mask": mask[:, None, :, :]}


class MetricsLogger(TrainerCallback):
    def __init__(self, path, total_steps):
        self.path, self.total, self.t0, self.step0 = path, total_steps, None, 0

    def on_train_begin(self, args, state, control, **kw):
        self.t0, self.step0 = time.time(), state.global_step

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs:
            return
        rec = {"step": state.global_step, "epoch": state.epoch}
        rec.update({k: v for k, v in logs.items() if isinstance(v, (int, float))})
        if "eval_loss" in logs:
            rec["eval_ppl"] = round(math.exp(logs["eval_loss"]), 4)
        if "loss" in logs and self.t0 and state.global_step > self.step0:
            el = time.time() - self.t0
            eta = (self.total - state.global_step) * el / (state.global_step - self.step0)
            mem = f"  GPU peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if torch.cuda.is_available() else ""
            print(f"  step {state.global_step}/{self.total}  loss {logs['loss']:.4f}  "
                  f"ETA {eta / 60:.0f} min{mem}", flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


@torch.no_grad()
def write_samples(model, tok, path, max_new_tokens=160):
    model.eval()
    dev = next(model.parameters()).device
    stops = stop_token_ids(tok)
    out = []
    for p in SAMPLE_PROMPTS:
        text = render_prompt([{"role": "user", "content": p}])
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(dev)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             eos_token_id=stops, pad_token_id=stops[1], repetition_penalty=1.1)
        new = gen[0, enc["input_ids"].shape[1]:]
        stopped = len(new) > 0 and int(new[-1]) in stops
        ans = tok.decode(new, skip_special_tokens=True).strip()
        out.append(f"### {p}\n{ans}\n[{'stopped by itself' if stopped else 'hit the length limit'}]\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n".join(out))


def main():
    if tuple(int(x) for x in peft.__version__.split(".")[:2]) < (0, 15):
        raise SystemExit(f"peft {peft.__version__} is too old: run  pip install -U peft  (need >= 0.15)")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join("data", "sft"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B", help="Hub ID or a merged CPT folder")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--out", default=None, help="default runs/sft_<model name>")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=None, help="default 2e-4 (LoRA) or 1e-5 (--full)")
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--micro-batch", type=int, default=None, help="packed rows per forward pass (2; --full: 1)")
    ap.add_argument("--grad-accum", type=int, default=None, help="(8; --full: 16)")
    ap.add_argument("--full", action="store_true", help="full fine-tuning with 8-bit AdamW instead of LoRA")
    ap.add_argument("--evals", type=int, default=6)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-train-chat-tokens", action="store_true",
                    help="do not train the <|im_start|>/<|im_end|> embedding rows")
    ap.add_argument("--reset-chat-tokens", choices=["auto", "yes", "no"], default="auto",
                    help="start those rows from the mean embedding (auto: if they look untrained)")
    ap.add_argument("--quick", action="store_true", help="short pilot on a slice of the data")
    ap.add_argument("--quick-steps", type=int, default=15, help="steps in a --quick pilot")
    ap.add_argument("--chat-token-lr", type=float, default=2e-3,
                    help="learning rate for the two chat-token embedding rows (they start from "
                         "scratch, so they get a higher rate than the LoRA weights)")
    a = ap.parse_args()
    a.lr = a.lr if a.lr is not None else (1e-5 if a.full else 2e-4)
    a.micro_batch = a.micro_batch or (1 if a.full else 2)
    a.grad_accum = a.grad_accum or (16 if a.full else 8)
    if a.quick:
        a.out = a.out or os.path.join("runs", "sft_quick" + ("_full" if a.full else ""))
        a.evals, a.save_steps = 1, 10**9
    a.out = a.out or os.path.join("runs", "sft_" + os.path.basename(os.path.normpath(a.model)).lower()
                                  + ("_full" if a.full else ""))
    if a.quick and os.path.isdir(a.out):
        shutil.rmtree(a.out)                  # a pilot always starts clean
    os.makedirs(a.out, exist_ok=True)
    cfg_path = os.path.join(a.out, "run_config.json")
    if not a.quick and os.path.isdir(os.path.join(a.out, "merged")) and os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            if "finished" in json.load(f):
                print(f"{a.out} already finished; skipping (delete the folder to run it again)")
                return

    # ---- data ------------------------------------------------------------------------------
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    tok.model_max_length = 10**9
    pad_id = tok.convert_tokens_to_ids("<|endoftext|>")
    raw_train = load_jsonl(os.path.join(a.data, "train.jsonl"))
    raw_val = load_jsonl(os.path.join(a.data, "val.jsonl"))
    if a.quick:
        raw_train = raw_train[: a.quick_steps * a.micro_batch * a.grad_accum * 3]
        raw_val = raw_val[:40]
    enc = lambda data: [e for e in (encode_for_training(tok, x["messages"]) for x in data)
                        if len(e[0]) <= a.max_len]
    train_ex, val_ex = enc(raw_train), enc(raw_val)
    train_rows, fill = pack(train_ex, a.max_len, a.seed)
    val_rows, _ = pack(val_ex, a.max_len, a.seed)
    rows_per_step = a.micro_batch * a.grad_accum
    total_steps = max(1, math.ceil(len(train_rows) * a.epochs / rows_per_step))
    if a.quick:
        total_steps = min(total_steps, a.quick_steps)
    n_tok = sum(len(e[0]) for e in train_ex)
    print(f"train: {len(train_ex):,} examples, {n_tok:,} tokens packed into {len(train_rows):,} rows "
          f"(fill {fill:.0%}); val: {len(val_ex)} examples in {len(val_rows)} rows")
    print(f"{total_steps} optimizer steps ({a.epochs:g} epochs, {rows_per_step} rows per step)")

    # ---- model -------------------------------------------------------------------------------
    torch.backends.cuda.matmul.allow_tf32 = True
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    load_dtype = torch.float32 if (a.full or not use_bf16) else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=load_dtype, attn_implementation="sdpa")
    model.config.use_cache = False
    chat_ids = [tok.convert_tokens_to_ids(IM_START), tok.convert_tokens_to_ids(IM_END)]
    chat_info = prepare_chat_tokens(model, chat_ids, len(tok), a.reset_chat_tokens)
    if not a.full:
        extra = {} if a.no_train_chat_tokens else {"trainable_token_indices": {"embed_tokens": chat_ids}}
        model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha,
                                                 lora_dropout=a.lora_dropout, target_modules=LORA_TARGETS,
                                                 bias="none", task_type="CAUSAL_LM", **extra))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"start model {a.model}; {'full fine-tuning' if a.full else f'LoRA r={a.lora_r}'}: "
          f"{n_train:,} trainable parameters")
    optim = "adamw_torch"
    if a.full and torch.cuda.is_available():
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            raise SystemExit("--full needs bitsandbytes:  pip install bitsandbytes")
        optim = "adamw_bnb_8bit"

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
        eval_steps=max(1, total_steps // a.evals),
        save_strategy="no" if a.quick else "steps",
        save_steps=a.save_steps,
        save_total_limit=1 if a.full else 2,
        optim=optim,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        report_to="none",
        seed=a.seed,
    )
    # two parameter groups: LoRA weights at --lr, chat-token rows at --chat-token-lr
    tok_params = [p for n, p in model.named_parameters() if p.requires_grad and "trainable_tokens" in n]
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "trainable_tokens" not in n]
    groups = [{"params": lora_params, "lr": a.lr}]
    if tok_params:
        groups.append({"params": tok_params, "lr": a.chat_token_lr})
    # (--full: the Trainer builds its own optimizer, 8-bit AdamW, over all weights)
    optimizers = (None, None) if a.full else (torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.0), None)
    trainer = Trainer(model=model, args=args, train_dataset=train_rows, eval_dataset=val_rows,
                      data_collator=PackedCollator(pad_id), optimizers=optimizers,
                      callbacks=[MetricsLogger(os.path.join(a.out, "metrics.jsonl"), total_steps)])

    cfg = dict(vars(a), total_steps=total_steps, train_examples=len(train_ex), train_tokens=n_tok,
               train_rows=len(train_rows), pack_fill=round(fill, 3), val_examples=len(val_ex),
               trainable_params=n_train, bf16=use_bf16, chat_tokens=chat_info,
               train_chat_tokens=not a.no_train_chat_tokens,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               started=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(cfg_path, "w", encoding="utf-8") as f:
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
        print("validation loss of the starting model (step 0) ...")
        trainer.evaluate()
        t0 = time.time()
        trainer.train()
        print(f"training took {(time.time() - t0) / 60:.1f} min")
    final = trainer.evaluate()
    print({k: round(v, 4) for k, v in final.items() if k == "eval_loss"})

    if a.full:
        merged = model.to(torch.bfloat16) if use_bf16 else model
    else:
        model.save_pretrained(os.path.join(a.out, "adapter"))
        merged = model.merge_and_unload()
    merged.config.use_cache = True
    write_samples(merged, tok, os.path.join(a.out, "samples.txt"))
    merged.save_pretrained(os.path.join(a.out, "merged"))
    tok.save_pretrained(os.path.join(a.out, "merged"))
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(dict(cfg, finished=time.strftime("%Y-%m-%d %H:%M:%S"),
                       final_eval_loss=final.get("eval_loss")), f, indent=2)
    print(f"saved {'full model' if a.full else 'adapter and merged model'} to {a.out}")


if __name__ == "__main__":
    main()
