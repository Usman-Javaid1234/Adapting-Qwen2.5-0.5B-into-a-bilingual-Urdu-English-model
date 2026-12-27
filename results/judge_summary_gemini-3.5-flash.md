# LLM-as-judge results (gemini-3.5-flash, 60 prompts, scores 1-5)

| model | correctness | fluency | language | overall |
|---|---:|---:|---:|---:|
| base | 1.62 | 2.17 | 3.57 | 2.45 |
| instruct | 1.83 | 3.40 | 3.85 | 3.03 |
| sft_base | 1.83 | 3.30 | 4.97 | 3.37 |
| sft_cpt | 2.13 | 3.73 | 5.00 | 3.62 |

Overall score per task and prompt language (translation/ur = Urdu→English):

| model | qa/ur | qa/en | summarization/ur | summarization/en | translation/ur | translation/en | Urdu prompts | English prompts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 1.83 | 3.27 | 2.13 | 4.37 | 1.33 | 1.77 | 1.77 | 3.13 |
| instruct | 2.03 | 4.63 | 1.97 | 4.33 | 3.47 | 1.73 | 2.49 | 3.57 |
| sft_base | 2.63 | 4.67 | 2.97 | 3.83 | 3.67 | 2.43 | 3.09 | 3.64 |
| sft_cpt | 3.13 | 4.83 | 3.37 | 4.17 | 3.53 | 2.70 | 3.34 | 3.90 |
