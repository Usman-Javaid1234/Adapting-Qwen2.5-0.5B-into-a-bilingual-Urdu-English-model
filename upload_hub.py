#!/usr/bin/env python3
"""
Upload the trained models to the Hugging Face Hub, each with a model card (README.md) that
records the data, the training settings (from run_config.json) and the results (from
results/*.md, if they exist).

Default uploads (owner Usman-Javaid1234):
  qwen2.5-0.5b-urdu-cpt-lora     LoRA adapter of the main CPT run (runs/cpt_u75_20M/adapter)
  qwen2.5-0.5b-urdu-instruct     final model, CPT + SFT, merged (runs/sft_cpt/merged)
                                 + its LoRA adapter in the subfolder lora_adapter/
  qwen2.5-0.5b-urdu-sft-only     SFT without CPT, merged (runs/sft_base/merged), for comparison

Needs a token with WRITE access:  huggingface-cli login   (never paste the token anywhere else)

  python upload_hub.py --dry-run      # write the model cards to hub_cards/ and show the plan
  python upload_hub.py                # create the repos and upload (asks before uploading)
  python upload_hub.py --private      # private repos (you can make them public later)
"""
import argparse
import json
import os
import shutil
import tempfile

OWNER = "Usman-Javaid1234"
AUTHORS = "Usman Javaid, Moneeb ur Rahman, Muhammad Hammad Irfan (NUST SEECS, CS 417)"


def read(path):
    return open(path, encoding="utf-8").read() if os.path.exists(path) else ""


def load_cfg(run):
    p = os.path.join(run, "run_config.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}


def card(title, summary, kind, cfg_cpt, cfg_sft, results_dir, base_model):
    yaml = [
        "---",
        f"base_model: {base_model}",
        "language:\n- ur\n- en",
        "license: apache-2.0",
        "library_name: " + ("peft" if kind == "adapter" else "transformers"),
        "pipeline_tag: text-generation",
        "tags:\n- urdu\n- bilingual\n- continual-pretraining\n- lora\n- qwen2.5",
        "datasets:\n- wikimedia/wikipedia\n- statmt/cc100\n- HuggingFaceFW/fineweb-edu"
        "\n- large-traversaal/urdu-instruct\n- CohereLabs/aya_dataset\n- csebuetnlp/xlsum"
        "\n- yahma/alpaca-cleaned\n- databricks/databricks-dolly-15k",
        "---", ""]
    md = [f"# {title}", "", summary, "", f"Authors: {AUTHORS}.", ""]
    md += ["## How it was made", ""]
    if cfg_cpt:
        md += [f"- **Continual pre-training (CPT)**: next-token prediction on a mix of "
               f"{round(100 * cfg_cpt.get('urdu_frac', 0))}% Urdu / {round(100 * (1 - cfg_cpt.get('urdu_frac', 0)))}% English, "
               f"{cfg_cpt.get('tokens', 0) / 1e6:g}M tokens. Urdu: our cleaned corpus (Urdu Wikipedia, a CC-100 Urdu sample, "
               f"self-collected Express Urdu news). English replay: FineWeb-Edu. "
               + ("Full fine-tuning (8-bit AdamW)" if cfg_cpt.get("full") else
                  f"LoRA r={cfg_cpt.get('lora_r')}, alpha={cfg_cpt.get('lora_alpha')} on all attention and MLP projections")
               + f", lr {cfg_cpt.get('lr')}, cosine schedule, sequences of 1,024 tokens."]
    if cfg_sft:
        md += [f"- **Supervised fine-tuning (SFT)**: {cfg_sft.get('train_examples', 0):,} bilingual instruction examples "
               f"(Urdu-Instruct, Aya Urdu, XL-Sum Urdu filtered for faithful summaries, Alpaca-cleaned, Dolly), ChatML format, "
               f"loss on answers only, {cfg_sft.get('epochs')} epochs, "
               + ("full fine-tuning" if cfg_sft.get("full") else
                  f"LoRA r={cfg_sft.get('lora_r')}; the <|im_start|>/<|im_end|> embedding rows were also trained, because they "
                  f"are untrained in the Qwen2.5 base model")
               + "."]
    md += ["", "## Usage", "", "```python",
           "from transformers import AutoModelForCausalLM, AutoTokenizer"]
    if kind == "adapter":
        md += ["from peft import PeftModel",
               f"base = AutoModelForCausalLM.from_pretrained('{base_model}')",
               f"model = PeftModel.from_pretrained(base, '<this repo>')",
               f"tok = AutoTokenizer.from_pretrained('{base_model}')"]
    else:
        md += ["model = AutoModelForCausalLM.from_pretrained('<this repo>')",
               "tok = AutoTokenizer.from_pretrained('<this repo>')",
               "system = ('You are a helpful assistant who speaks Urdu and English. Reply in the language '",
               "          'the user writes in, unless the user asks for another language.')",
               "text = (f'<|im_start|>system\\n{system}<|im_end|>\\n'",
               "        '<|im_start|>user\\nپاکستان کا دارالحکومت کون سا شہر ہے؟<|im_end|>\\n<|im_start|>assistant\\n')",
               "ids = tok(text, return_tensors='pt')",
               "out = model.generate(**ids, max_new_tokens=128, eos_token_id=tok.convert_tokens_to_ids('<|im_end|>'))",
               "print(tok.decode(out[0, ids['input_ids'].shape[1]:], skip_special_tokens=True))"]
    md += ["```", ""]
    for fn, head in (("ppl.md", "Perplexity"), ("judge_summary.md", "LLM-as-judge"), ("auto_metrics.md", "Automatic metrics")):
        t = read(os.path.join(results_dir, fn))
        if t:
            body = "\n".join(l for l in t.splitlines() if not l.startswith("# "))
            md += [f"## {head}", "", body.strip(), ""]
    md += ["## Limitations", "",
           "- A 0.5B model: it makes factual mistakes and can hallucinate; do not rely on its answers.",
           "- Trained mostly on formal written Urdu (encyclopedia, news, web); weak on Roman Urdu, poetry and social-media text.",
           "- Part of the SFT data is machine-generated (Urdu-Instruct) or machine-translated; some style artefacts remain.",
           "- XL-Sum (used for Urdu summaries) is licensed CC BY-NC-SA 4.0: use for research and teaching only.",
           "- Coursework model; no safety tuning beyond what the training data contains.", ""]
    return "\n".join(yaml + md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--owner", default=OWNER)
    ap.add_argument("--cpt-run", default=os.path.join("runs", "cpt_u75_20M"))
    ap.add_argument("--sft-cpt-run", default=os.path.join("runs", "sft_cpt"))
    ap.add_argument("--sft-base-run", default=os.path.join("runs", "sft_base"))
    ap.add_argument("--results", default="results")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="do not ask before uploading")
    a = ap.parse_args()

    base = "Qwen/Qwen2.5-0.5B"
    cpt_cfg, sftc_cfg, sftb_cfg = load_cfg(a.cpt_run), load_cfg(a.sft_cpt_run), load_cfg(a.sft_base_run)
    plan = [
        (f"{a.owner}/qwen2.5-0.5b-urdu-cpt-lora", os.path.join(a.cpt_run, "adapter"), None,
         card("Qwen2.5-0.5B Urdu CPT (LoRA adapter)",
              "LoRA adapter from continual pre-training of Qwen2.5-0.5B on Urdu with English replay. "
              "A base (not chat) model: it continues text.", "adapter", cpt_cfg, {}, a.results, base)),
        (f"{a.owner}/qwen2.5-0.5b-urdu-instruct", os.path.join(a.sft_cpt_run, "merged"),
         os.path.join(a.sft_cpt_run, "adapter"),
         card("Qwen2.5-0.5B Urdu-English Instruct (CPT + SFT)",
              "Bilingual Urdu-English chat model: Qwen2.5-0.5B after continual pre-training on Urdu and "
              "supervised fine-tuning on bilingual instructions. The LoRA adapter of the SFT stage is in "
              "lora_adapter/ (apply it to the merged CPT model).", "merged", cpt_cfg, sftc_cfg, a.results, base)),
        (f"{a.owner}/qwen2.5-0.5b-urdu-sft-only", os.path.join(a.sft_base_run, "merged"), None,
         card("Qwen2.5-0.5B Urdu-English SFT only (no CPT)",
              "Comparison model: supervised fine-tuning applied directly to Qwen2.5-0.5B, without continual "
              "pre-training. Used to measure what CPT adds.", "merged", {}, sftb_cfg, a.results, base)),
    ]
    plan = [p for p in plan if os.path.isdir(p[1])]
    if not plan:
        raise SystemExit("nothing to upload yet (no adapter/ or merged/ folders found)")

    os.makedirs("hub_cards", exist_ok=True)
    print("plan:")
    for repo, folder, extra, text in plan:
        name = repo.split("/")[1]
        with open(os.path.join("hub_cards", f"{name}.md"), "w", encoding="utf-8") as f:
            f.write(text)
        print(f"  {repo:<52} <- {folder}" + (f"  (+ {extra} as lora_adapter/)" if extra and os.path.isdir(extra) else ""))
    print("model cards written to hub_cards/ (read them first)")
    if a.dry_run:
        return
    if not a.yes and input(f"Upload {len(plan)} repo(s){' as private' if a.private else ' publicly'}? [y/N] ").strip().lower() != "y":
        print("cancelled")
        return

    from huggingface_hub import HfApi
    api = HfApi()
    for repo, folder, extra, text in plan:
        api.create_repo(repo, private=a.private, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            dst = os.path.join(tmp, "repo")
            shutil.copytree(folder, dst)
            if extra and os.path.isdir(extra):
                shutil.copytree(extra, os.path.join(dst, "lora_adapter"))
            with open(os.path.join(dst, "README.md"), "w", encoding="utf-8") as f:
                f.write(text)
            api.upload_folder(repo_id=repo, folder_path=dst, commit_message="Upload model and model card")
        print(f"uploaded https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
