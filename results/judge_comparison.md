# Judge agreement: gemini-4-hydrogen (A) vs gemini-3.5-flash (B)

60 prompts judged by both, 240 answers.

| criterion | mean A | mean B | Spearman | exact agreement | within 1 point |
|---|---:|---:|---:|---:|---:|
| correctness | 1.70 | 1.85 | 0.922 | 85% | 97% |
| fluency | 3.14 | 3.15 | 0.932 | 79% | 97% |
| language | 4.35 | 4.35 | 0.930 | 94% | 99% |
| overall | 3.07 | 3.12 | 0.966 | 83% | 99% |

Mean overall score per model on the shared prompts:

| model | A | B |
|---|---:|---:|
| sft_cpt | 3.52 | 3.62 |
| sft_base | 3.33 | 3.37 |
| instruct | 3.00 | 3.03 |
| base | 2.42 | 2.45 |

Pairwise preferences (which of two answers to the same prompt is better), 360 pairs:
same verdict 85%, one judge calls it a tie 14%, opposite verdicts 1%.
