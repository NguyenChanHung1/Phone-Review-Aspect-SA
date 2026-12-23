# Slide 1 · PhoBERT led on aspect sentiment by 0.028 macro-F1

PhoBERT used segmented text. ViSoBERT used raw text. Both predicted a sentiment or absence for each of ten aspects.

| Model or sample | T1 | T2a | T2b |
|---|---:|---:|---:|
| PhoBERT | 0.851 | 0.877 | 0.711 |
| ViSoBERT | 0.853 | 0.887 | 0.683 |
| M7 (Qwen3-14B-AWQ, 10-shot) | 0.778 | 0.840 | 0.620 |

T1 measures review polarity, T2a measures aspect detection and T2b requires the correct aspect and sentiment.
All scores are test macro-F1.

The comparison with M3 is pending WP4’s test results.

**Speaker notes** — ViSoBERT led on T1 and T2a. For neutral aspect labels, PhoBERT averaged 0.515 F1 versus 0.467 for ViSoBERT. We selected PhoBERT for the curve using dev T2b. Each model used seed 0.

---

# Slide 2 · PhoBERT gained 0.027 on T2b when the training set doubled from 50% to 100%

![Macro-F1 on the same test reviews at five training sizes](learning_curve.png)

With half the labels, PhoBERT scored 0.684 on T2b, compared with 0.711 on the full set.

First sampled share where PhoBERT beat M7 by task — T1 10%, T2a 25%, T2b 25%. 25% was the first share that beat M7 on all three tasks.

**Speaker notes** — Each larger subset contains the smaller ones. A crossover means a strictly higher score at a measured training size.
