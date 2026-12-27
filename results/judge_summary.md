# LLM-as-judge results (gemini-4-hydrogen, 60 prompts, scores 1-5)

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
