# Slide 1 · Every method runs through one pipeline

UIT-ViSFD → normalize → fit or prompt → predict → one scoring script

| Rule | Why |
|---|---|
| Official split: 7,786 train, 1,112 dev, 2,224 test | Same reviews for everyone |
| The runner hides labels, and hides stars from all but the star-rating rule | No leakage |
| Settings chosen on dev, each final model scored on test once | Fair test scores |
| Paired bootstrap on the same test reviews | Tells a real difference from chance |

**Speaker notes** — T1 is review polarity, read from the GENERAL label. T2a is aspect detection. T2b needs the right aspect and the right sentiment. The main metric is macro-F1, because only 12% of the pairs are neutral.

---

# Slide 2 · Ten examples in the prompt helped both models on T1, and the smaller one on aspects

| Test macro-F1 | T1 | T2a | T2b |
|---|---:|---:|---:|
| Qwen3-8B, zero-shot | 0.673 | 0.734 | 0.529 |
| Qwen3-8B, few-shot | 0.717 | 0.806 | 0.595 |
| Qwen3-14B, zero-shot | 0.726 | 0.830 | 0.609 |
| Qwen3-14B, few-shot | **0.778** | **0.840** | **0.620** |

**Speaker notes** — Both models run locally on one 16 GB GPU with 4-bit weights. All three gains on the 8B model are significant. On the 14B model only T1 is, among these three scores. Neutral opinions stay hard, with a mean F1 of 0.344 for the best prompted model.

---

# Slide 3 · RQ5: three-hop reasoning did not help the larger model

![Change in test macro-F1 from zero-shot to three-hop, with 95% intervals](three_hop_effect.png)

It took about seven times as long as few-shot, and scored lower on T2a on both models.

**Speaker notes** — We expected reasoning to help only the larger model, and saw the opposite on aspects. T1 fell on the 14B model because it left out the GENERAL label on 371 reviews, up from 209. Those reviews fall back to positive. Two model sizes are too few to claim a trend.

---

# Slide 4 · Extra: fine-tuning the 8B model beat prompting the 14B model on aspects

![Test macro-F1 of the prompted, encoder and fine-tuned models](fine_tuning.png)

One hour of LoRA training on all 7,786 training reviews raised T2b from 0.595 to 0.745.

**Speaker notes** — We ran this after the planned end of the experiments, so it is a supplementary result. The lead over PhoBERT on T2b is 0.034 and we have not tested it for significance. The encoders are still better on T1, partly because the fine-tuned model sometimes leaves out GENERAL.
