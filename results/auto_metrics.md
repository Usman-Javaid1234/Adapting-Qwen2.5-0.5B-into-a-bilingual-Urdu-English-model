# Automatic metrics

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
