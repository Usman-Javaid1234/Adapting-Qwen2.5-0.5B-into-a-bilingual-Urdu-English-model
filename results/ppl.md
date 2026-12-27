# Perplexity on held-out validation text (1000 blocks of 1,024 tokens per language)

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
