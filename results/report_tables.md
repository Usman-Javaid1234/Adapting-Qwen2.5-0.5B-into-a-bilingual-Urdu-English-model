# Tables for the report

## Perplexity (Q1, before/after CPT)

| model | stage | Urdu share | tokens (M) | Urdu PPL | Urdu BPB | English PPL | English BPB | Δ Urdu PPL % | Δ English PPL % |
|---|---|---|---|---|---|---|---|---|---|
| base | – | – | – | 13.86 | 1.41 | 14.84 | 0.84 | – | – |
| cpt_u100_5M | CPT | 100 | 5 | 7.25 | 1.06 | 15.87 | 0.86 | -47.67 | 6.93 |
| cpt_u75_5M | CPT | 75 | 5 | 7.64 | 1.09 | 14.87 | 0.84 | -44.91 | 0.19 |
| cpt_u50_5M | CPT | 50 | 5 | 8.10 | 1.12 | 14.73 | 0.84 | -41.55 | -0.74 |
| cpt_u75_20M | CPT | 75 | 20 | 5.69 | 0.93 | 14.97 | 0.84 | -58.95 | 0.89 |
| sft_base | SFT | – | – | 10.71 | 1.27 | 15.54 | 0.85 | -22.76 | 4.71 |
| sft_cpt | SFT | – | – | 6.19 | 0.98 | 15.66 | 0.86 | -55.36 | 5.51 |
| instruct | – | – | – | 14.83 | 1.45 | 15.70 | 0.86 | 7.00 | 5.79 |

## LLM-as-judge: mean scores (1-5)

| model | correctness | fluency | language | overall |
|---|---|---|---|---|
| CPT → SFT (ours) | 1.83 | 3.73 | 5 | 3.52 |
| SFT only | 1.73 | 3.27 | 4.98 | 3.33 |
| Qwen2.5-0.5B-Instruct | 1.72 | 3.50 | 3.78 | 3.00 |
| Qwen2.5-0.5B (base) | 1.53 | 2.07 | 3.65 | 2.42 |

## LLM-as-judge: overall score per task and prompt language

| model | qa / English prompt | qa / Urdu prompt | summarization / English prompt | summarization / Urdu prompt | translation / English prompt | translation / Urdu prompt |
|---|---|---|---|---|---|---|
| CPT → SFT (ours) | 4.80 | 3.10 | 3.77 | 3.23 | 2.73 | 3.50 |
| SFT only | 4.63 | 2.70 | 3.67 | 2.83 | 2.50 | 3.63 |
| Qwen2.5-0.5B-Instruct | 4.63 | 2.17 | 4.03 | 1.97 | 1.73 | 3.47 |
| Qwen2.5-0.5B (base) | 3.27 | 2.00 | 4.07 | 2.10 | 1.73 | 1.33 |

## Paired comparison on the same prompts (overall judge score)

| comparison | prompts | wins | ties | losses | mean difference | sign test p |
|---|---|---|---|---|---|---|
| CPT → SFT (ours) vs SFT only | all | 23 | 30 | 7 | 0.194 | 0.005 |
| CPT → SFT (ours) vs SFT only | Urdu prompts | 13 | 13 | 4 | 0.222 | 0.049 |
| CPT → SFT (ours) vs SFT only | English prompts | 10 | 17 | 3 | 0.167 | 0.092 |
| CPT → SFT (ours) vs Qwen2.5-0.5B-Instruct | all | 35 | 16 | 9 | 0.522 | 0.000 |
| CPT → SFT (ours) vs Qwen2.5-0.5B-Instruct | Urdu prompts | 21 | 7 | 2 | 0.745 | 0.000 |
| CPT → SFT (ours) vs Qwen2.5-0.5B-Instruct | English prompts | 14 | 9 | 7 | 0.300 | 0.189 |
| SFT only vs Qwen2.5-0.5B (base) | all | 46 | 8 | 6 | 0.911 | 0.000 |
| SFT only vs Qwen2.5-0.5B (base) | Urdu prompts | 27 | 3 | 0 | 1.245 | 0.000 |
| SFT only vs Qwen2.5-0.5B (base) | English prompts | 19 | 5 | 6 | 0.578 | 0.015 |

## Judge agreement: gemini-4-hydrogen vs gemini-3.5-flash (60 shared prompts)

| criterion | mean gemini-4-hydrogen | mean gemini-3.5-flash | Spearman | exact agreement % | within 1 point % |
|---|---|---|---|---|---|
| correctness | 1.704 | 1.854 | 0.922 | 84.583 | 97.083 |
| fluency | 3.142 | 3.150 | 0.932 | 79.167 | 97.083 |
| language | 4.354 | 4.346 | 0.930 | 93.750 | 98.750 |
| overall | 3.067 | 3.117 | 0.966 | 83.333 | 99.167 |

Pairwise verdicts: same 85%, one judge says tie 14%, opposite 1%.

## Automatic metrics

| model | chrF en→ur | chrF ur→en | language match % | code-switching % (Urdu answers) | stopped by itself % | mean answer tokens |
|---|---|---|---|---|---|---|
| CPT → SFT (ours) | 19.3 | 24.6 | 100 | 0.0 | 95 | 56.2 |
| SFT only | 16.8 | 20.3 | 100 | 0.0 | 93.3 | 55.9 |
| Qwen2.5-0.5B-Instruct | 14.7 | 24.4 | 78.3 | 43.3 | 91.7 | 64.2 |
| Qwen2.5-0.5B (base) | 8.8 | 1.8 | 75 | 26.7 | 61.7 | 103.5 |

## Agreement between the LLM judge and our own ratings

| criterion | n | Spearman | exact agreement % | within 1 point % |
|---|---|---|---|---|
| correctness | 20 | 0.691 | 80 | 100 |
| fluency | 20 | 0.900 | 60 | 95 |
| language | 20 | 0.550 | 50 | 95 |
