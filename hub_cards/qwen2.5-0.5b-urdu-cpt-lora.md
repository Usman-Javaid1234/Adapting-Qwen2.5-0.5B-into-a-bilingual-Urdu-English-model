---
base_model: Qwen/Qwen2.5-0.5B
language:
- ur
- en
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
tags:
- urdu
- bilingual
- continual-pretraining
- lora
- qwen2.5
datasets:
- wikimedia/wikipedia
- statmt/cc100
- HuggingFaceFW/fineweb-edu
- large-traversaal/urdu-instruct
- CohereLabs/aya_dataset
- csebuetnlp/xlsum
- yahma/alpaca-cleaned
- databricks/databricks-dolly-15k
---

# Qwen2.5-0.5B Urdu CPT (LoRA adapter)

LoRA adapter from continual pre-training of Qwen2.5-0.5B on Urdu with English replay. A base (not chat) model: it continues text.

Authors: Usman Javaid, Moneeb ur Rahman, Muhammad Hammad Irfan (NUST SEECS, CS 417).

## How it was made

- **Continual pre-training (CPT)**: next-token prediction on a mix of 75% Urdu / 25% English, 20M tokens. Urdu: our cleaned corpus (Urdu Wikipedia, a CC-100 Urdu sample, self-collected Express Urdu news). English replay: FineWeb-Edu. LoRA r=64, alpha=128 on all attention and MLP projections, lr 0.0002, cosine schedule, sequences of 1,024 tokens.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B')
model = PeftModel.from_pretrained(base, '<this repo>')
tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B')
```

## Perplexity

| model | Urdu PPL | Urdu BPB | Δ Urdu PPL vs base | English PPL | English BPB | Δ English PPL vs base |
|---|---:|---:|---:|---:|---:|---:|
| base | 13.86 | 1.412 | – | 14.84 | 0.839 | – |
| cpt_u100_5M | 7.25 | 1.064 | -47.7% | 15.87 | 0.860 | +6.9% |
| cpt_u50_5M | 8.10 | 1.123 | -41.6% | 14.73 | 0.837 | -0.7% |
| cpt_u75_20M | 5.69 | 0.934 | -59.0% | 14.97 | 0.842 | +0.9% |
| cpt_u75_5M | 7.64 | 1.091 | -44.9% | 14.87 | 0.840 | +0.2% |
| instruct | 14.83 | 1.448 | +7.0% | 15.70 | 0.857 | +5.8% |
| sft_base | 10.71 | 1.273 | -22.8% | 15.54 | 0.853 | +4.7% |
| sft_cpt | 6.19 | 0.979 | -55.4% | 15.66 | 0.856 | +5.5% |

## LLM-as-judge

| model | correctness | fluency | language | overall |
|---|---:|---:|---:|---:|
| base | 1.53 | 2.07 | 3.65 | 2.42 |
| instruct | 1.72 | 3.50 | 3.78 | 3.00 |
| sft_base | 1.73 | 3.27 | 4.98 | 3.33 |
| sft_cpt | 1.83 | 3.73 | 5.00 | 3.52 |

Overall score per task and prompt language (translation/ur = Urdu→English):

| model | qa/ur | qa/en | summarization/ur | summarization/en | translation/ur | translation/en | Urdu prompts | English prompts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 2.00 | 3.27 | 2.10 | 4.07 | 1.33 | 1.73 | 1.81 | 3.02 |
| instruct | 2.17 | 4.63 | 1.97 | 4.03 | 3.47 | 1.73 | 2.53 | 3.47 |
| sft_base | 2.70 | 4.63 | 2.83 | 3.67 | 3.63 | 2.50 | 3.06 | 3.60 |
| sft_cpt | 3.10 | 4.80 | 3.23 | 3.77 | 3.50 | 2.73 | 3.28 | 3.77 |

## Automatic metrics

| model | chrF en→ur | chrF ur→en | language match | code-switching (Urdu answers) | stop rate | mean tokens |
|---|---:|---:|---:|---:|---:|---:|
| base | 8.79 | 1.83 | 75% | 27% | 62% | 103.5 |
| instruct | 14.73 | 24.35 | 78% | 43% | 92% | 64.2 |
| sft_base | 16.82 | 20.31 | 100% | 0% | 93% | 55.9 |
| sft_cpt | 19.27 | 24.56 | 100% | 0% | 95% | 56.2 |

Language match by task and prompt language:

| model | QA | summarization | translation | Urdu prompts | English prompts |
|---|---:|---:|---:|---:|---:|
| base | 90% | 90% | 45% | 60% | 90% |
| instruct | 90% | 50% | 95% | 60% | 97% |
| sft_base | 100% | 100% | 100% | 100% | 100% |
| sft_cpt | 100% | 100% | 100% | 100% | 100% |

## Limitations

- A 0.5B model: it makes factual mistakes and can hallucinate; do not rely on its answers.
- Trained mostly on formal written Urdu (encyclopedia, news, web); weak on Roman Urdu, poetry and social-media text.
- Part of the SFT data is machine-generated (Urdu-Instruct) or machine-translated; some style artefacts remain.
- XL-Sum (used for Urdu summaries) is licensed CC BY-NC-SA 4.0: use for research and teaching only.
- Coursework model; no safety tuning beyond what the training data contains.
