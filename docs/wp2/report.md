# M5 and sample efficiency

## Two Vietnamese encoders

We fine-tuned PhoBERT on normalized reviews segmented with PyVi and ViSoBERT on the original text.
Neither model used star ratings. Each encoder learned ten attention distributions over the tokens,
one for each aspect. A four-class classifier per aspect predicted absence, positive, neutral or negative.
For T2a, any sentiment counted as a mention. T2b also required the matching sentiment.
For T1, we chose the highest-scoring sentiment for GENERAL even if absence ranked first.
The evaluator scored T1 only on reviews with a gold GENERAL label.

We used AdamW with learning rates of 0.00003 for the encoder and 0.001 for the new layers,
batches of 32, at most 128 tokens and dropout of 0.15 on the pooled features.
Cross-entropy weights were 0.23 for absence, 1 for positive and negative, and 2 for neutral.
We selected among epochs 1, 3 and 5 by dev T2b macro-F1. Each run used seed 0.

| Encoder | First epoch (s) | Peak allocated GPU memory (MiB) | Epoch selected | Dev T2b |
|---|---:|---:|---:|---:|
| PhoBERT | 31.98 | 3,370 | 3 | 0.6519 |
| ViSoBERT | 33.34 | 2,955 | 5 | 0.6274 |

First-epoch measurements cover training on 7,786 reviews on an RTX 3060. They exclude tokenization and dev scoring.

## RQ3 · Full training set

Test macro-F1 on UIT-ViSFD, with 2,224 reviews for T2 and 1,381 for T1.

| Model or sample | T1 | T2a | T2b |
|---|---:|---:|---:|
| PhoBERT | 0.851 | 0.877 | 0.711 |
| ViSoBERT | 0.853 | 0.887 | 0.683 |
| M7 (Qwen3-14B-AWQ, 10-shot) | 0.778 | 0.840 | 0.620 |

ViSoBERT scored higher on review polarity and aspect detection. PhoBERT led by 0.028
on aspect and polarity. The largest gap was on neutral pairs. Averaging F1 across
the ten aspects separately for each polarity gave the following breakdown of T2b.

| Encoder | Positive | Neutral | Negative |
|---|---:|---:|---:|
| PhoBERT | 0.861 | 0.515 | 0.756 |
| ViSoBERT | 0.850 | 0.467 | 0.731 |

The encoder and input preprocessing changed together, so these scores cannot isolate
the effect of word segmentation.

The comparison with M3 is pending WP4’s test results.

## RQ4 · Sample efficiency

We selected PhoBERT using full-data dev T2b and trained it from the same pretrained weights
on each nested subset. WP1 stratified these subsets by GENERAL polarity, with a separate
group for reviews without GENERAL. All points use the same test split.

| Model or sample | T1 | T2a | T2b |
|---|---:|---:|---:|
| 1% (77) | 0.295 | 0.413 | 0.136 |
| 10% (779) | 0.806 | 0.750 | 0.513 |
| 25% (1,946) | 0.841 | 0.855 | 0.639 |
| 50% (3,893) | 0.847 | 0.867 | 0.684 |
| 100% (7,786) | 0.851 | 0.877 | 0.711 |

![Test macro-F1 by share of labeled training reviews](learning_curve.png)

With half the labels, PhoBERT scored 0.684 on T2b, compared with 0.711 on the full set. Doubling the labeled set from 50% to 100% changed T2b by +0.027
macro-F1 and T1 by +0.004. Review polarity was already
within 0.011 of its full-data score at 25%.
First sampled share where PhoBERT beat M7 by task — T1 10%, T2a 25%, T2b 25%. 25% was the first share that beat M7 on all three tasks.

The five sampled shares give a discrete comparison. A single seed cannot establish
how much the scores vary with initialization or the choice of training examples.
