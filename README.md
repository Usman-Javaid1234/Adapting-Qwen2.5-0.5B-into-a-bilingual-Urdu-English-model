Usman Javaid (470729) · Moneeb ur Rahman (454015) · Muhammad Hammad Irfan (461864) · CS 417 Semester Project

# A bilingual (Urdu-English) compact language model: CPT + SFT of Qwen2.5-0.5B

Qwen2.5-0.5B is adapted to Urdu in two stages:

1. **Continual pre-training (CPT)** on our Assignment 1 Urdu corpus mixed with English replay
   data (FineWeb-Edu), with LoRA.
2. **Supervised fine-tuning (SFT)** on about 11k bilingual instruction examples in the ChatML
   format, with LoRA plus training of the two chat-token embedding rows.

It is then evaluated against the untouched base model and Qwen2.5-0.5B-Instruct with
perplexity, an LLM judge (Gemini), chrF and language-consistency metrics. Built with Hugging
Face `transformers`, `peft` and `datasets`.

## Setup (Windows, one folder)

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
huggingface-cli login            # read token; accept the FLORES+ terms on its page first
```

Put the Assignment 1 corpus in `data\corpus\` (`train.txt`, `val.txt`, `test.txt`).
`normalize.py` from Assignment 1 must be in the same folder as the scripts.

## Run everything, in order

| Step | Command | Time on an RTX 3070 laptop |
|---|---|---|
| CPT data | `python prepare_cpt.py` | ~2 min |
| SFT data | `python prepare_sft.py` | ~2 min |
| Pilots (optional) | `python train_cpt.py --quick` / `python train_sft.py --quick --quick-steps 60` | 7 / 12 min |
| All training | `run_all.bat` (3 CPT ablations, main CPT, SFT on base, SFT on CPT) | ~8.5 h |
| All evaluation | `set GEMINI_API_KEY=...` then `run_eval.bat` | ~1.5 h |
| Figures and tables | open `analysis.ipynb`, run all cells | ~1 min |
| Demo | `python app.py` (add `--share` for a public link) | |
| Hub upload | `python upload_hub.py --dry-run`, then `python upload_hub.py` (write token) | |

Every script has `--help`, a `--quick` test mode, and can be restarted: finished work is
skipped and interrupted training resumes from its last checkpoint.

## Files

| File | Purpose |
|---|---|
| `text_clean.py` | Assignment 1 `normalize()` plus full HTML-entity decoding and tag removal |
| `prepare_cpt.py`, `cpt_data.py` | tokenize Urdu and English with Qwen's tokenizer into packed 1,024-token pools; build Urdu/English mixes per run |
| `prepare_sft.py` | download, filter and mix the SFT data (language purity, XL-Sum faithfulness filter, Urdu answer labels) |
| `chat_format.py` | the ChatML format and system prompt used in training, evaluation and the demo |
| `train_cpt.py` | CPT with LoRA (`--full`: full fine-tuning with 8-bit AdamW) |
| `train_sft.py` | SFT with LoRA, packed sequences with block-diagonal attention masks, chat-token embedding fix (`--full` available) |
| `run_all.bat` | overnight training queue |
| `model_utils.py` | loads any model: Hub ID, merged folder, run folder or LoRA adapter |
| `eval_ppl.py` | perplexity and bits per byte on held-out Urdu and English text |
| `make_eval_set.py` | 60 judged prompts (QA, summarization, translation; Urdu and English) and the FLORES+ chrF set |
| `generate.py` | answers from every model, same chat format, greedy decoding |
| `metrics.py` | chrF, language match, code-switching rate, stop rate |
| `judge.py` | blind Gemini judge (random order, neutral labels); human rating sheet |
| `run_eval.bat` | evaluation queue |
| `analysis.ipynb` | all figures (`results\figures\`) and tables (`results\report_tables.md`) |
| `app.py` | Gradio chat demo with a model switch |
| `upload_hub.py` | uploads adapters and merged models with generated model cards |

## Experiments

* **Q1 (Urdu share vs English forgetting):** three CPT runs with 100/0, 75/25 and 50/50
  Urdu/English, identical token budget (5M) and identical Urdu data; compared on Urdu and
  English perplexity.
* **Q2 (CPT then SFT vs SFT only):** the same SFT data and settings applied to the base model
  and to the main CPT model (75/25, 20M tokens); compared with the LLM judge (paired sign test
  on the same prompts), chrF and language match.

## Data and licences

Urdu CPT text: our Assignment 1 corpus (see its data card; not redistributed). English replay:
FineWeb-Edu. SFT: Urdu-Instruct (CC BY-SA 4.0), Aya (Apache 2.0), XL-Sum (CC BY-NC-SA 4.0),
Alpaca-cleaned (CC BY 4.0), Dolly (CC BY-SA 3.0). Evaluation: FLORES+ (CC BY-SA 4.0, gated,
not redistributed), XL-Sum English test, Urdu-Instruct test split.
