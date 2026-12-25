# Shared pipeline, LLM prompting and LLM fine-tuning

## Shared pipeline

Every method runs through one pipeline, so a difference in score comes from the method
and not from its data or its scoring.

1. **Load.** We keep the official split of UIT-ViSFD, with 7,786 reviews for training, 1,112 for dev and 2,224 for test.
   A manifest with checksums confirms that everyone uses the same files.
2. **Preprocess.** The shared normalization applies Unicode NFC, lowercases the text, separates emoji and expands
   common chat abbreviations such as "ko" and "đc". It keeps negation words. A method whose model
   has its own tokenizer can read the raw text instead, as ViSoBERT and the LLMs do.
3. **Fit and predict.** Each method is a class with the same two functions. The runner hides the labels of the reviews
   to predict, and hides the star rating from every method except the star-rating rule.
4. **Score.** One script computes all scores. T1 is review polarity, read from the GENERAL label and scored on the
   1,381 test reviews that have one. T2a is aspect detection over 10 aspects.
   T2b needs the right aspect and the right sentiment, over 30 pairs. The main metric is macro-F1.

We chose settings on dev. The runner scores test only on explicit request and logs each time it does.
The log holds one test scoring for each final model.
For learning curves, the training subsets are fixed, stratified by GENERAL polarity and nested, so every method sees the same
reviews at each size. To compare two methods, we use a paired bootstrap with 1,000 samples of the test reviews.

## LLM prompting (M7)

### Setup

We ran two open models, Qwen3-8B and Qwen3-14B, on one 16 GB GPU with vLLM. Both use 4-bit AWQ weights.
Decoding is greedy, Qwen3's thinking mode is off, and a JSON schema forces each answer to give every aspect one of
none, positive, neutral or negative. No final answer was unreadable.
The instructions are in English and describe the ten aspects. The review stays in Vietnamese, without preprocessing.

| Prompt | What the model sees |
|---|---|
| Zero-shot | The instructions and the review |
| Few-shot | The same, after ten labelled training reviews |
| Three-hop | The same as zero-shot, in three questions: which aspects, what opinion on each, then the labels |

The few-shot examples come from a seeded shuffle of the training reviews with at most 250 characters.
We pick reviews that show the rarest aspect and sentiment pairs first.
T1 is the sentiment the model gives GENERAL. If it gives none, T1 falls back to positive,
the most common polarity in the training set.

### Results

Test scores, macro-F1 unless stated.

| Model | Prompt | T1 | T2a | T2b | T2b micro-F1 |
|---|---|---:|---:|---:|---:|
| Qwen3-8B | Zero-shot | 0.673 | 0.734 | 0.529 | 0.663 |
| Qwen3-8B | Few-shot | 0.717 | 0.806 | 0.595 | 0.714 |
| Qwen3-8B | Three-hop | 0.694 | 0.772 | 0.551 | 0.688 |
| Qwen3-14B | Zero-shot | 0.726 | 0.830 | 0.609 | 0.725 |
| Qwen3-14B | Few-shot | **0.778** | **0.840** | **0.620** | **0.752** |
| Qwen3-14B | Three-hop | 0.689 | 0.828 | 0.615 | 0.732 |

**Examples helped both models on T1, and the smaller one on aspects.** On Qwen3-8B, ten examples raised T2a by 0.072 and T2b by 0.066
(both p < 0.001), and T1 by 0.044 (p = 0.004). On Qwen3-14B they raised T1 by 0.052 (p < 0.001) and T2b micro-F1 by 0.027 (p < 0.001).
The 14B gains in macro-F1 on T2a (+0.009, p = 0.078) and T2b (+0.011, p = 0.218) could be chance.

**Neutral opinions stayed hard.** Averaged over the ten aspects, the best prompted model reached a T2b F1 of 0.793
on positive, 0.721 on negative and 0.344 on neutral.

**More examples did not keep helping.** On dev, Qwen3-14B's T2b rose from 0.583 with no examples to 0.622 with five,
then scored 0.592 with ten and 0.608 with twenty.
Our plan had fixed ten examples for the test run, and we kept that number after seeing these scores.
Five examples would have been the better choice on dev T2b (+0.030, p = 0.024).

![Dev macro-F1 of Qwen3-14B by number of labelled examples in the prompt](shots_curve.png)

## RQ5 · Chain of thought

**Question.** Does the three-hop prompt beat a direct prompt, and only on the larger model?

**Answer.** No. It helped the smaller model on aspects and did not help the larger one.
The direct prompt here is zero-shot, which gives the same information without the reasoning steps.

| Three-hop minus zero-shot | Qwen3-8B | p | Qwen3-14B | p |
|---|---:|---:|---:|---:|
| T1 | +0.021 | 0.194 | −0.037 | 0.030 |
| T2a | +0.038 | <0.001 | −0.002 | 0.682 |
| T2b | +0.022 | 0.002 | +0.006 | 0.530 |

![Change in test macro-F1 from zero-shot to three-hop, with 95% intervals](three_hop_effect.png)

**Why T1 fell on the larger model.** With three hops, Qwen3-14B left out GENERAL on 371 of the 1,381 reviews that have it,
against 209 with zero-shot. Those reviews fall back to positive, and the number of negative reviews scored as
positive rose from 47 to 99. Qwen3-8B also left out GENERAL more often (301 against 129). Its T1 did not fall,
because it also called fewer positive reviews neutral.

**Ten examples were the better use of effort.** Few-shot beat three-hop on T2a on both models
(p < 0.001 on 8B, p = 0.012 on 14B). Three-hop asks the model three times and took about seven times as long,
38 minutes against 6 for the 14B model on the test set.

Two sizes of one model family cannot show a trend with model size.
We also tried only one wording of each prompt.

## Supplementary experiment · Fine-tuning Qwen3-8B

This experiment came after the planned end of our test runs. We report it apart from the prompting results and do not use it to answer
RQ4 or RQ5. It asks how much the smaller model gains from all the training labels.

### Setup

We trained LoRA matrices of rank 16 on the attention layers of the same 4-bit model, whose own weights stayed frozen.
This adds 15.3 million trainable parameters. The model learns to write the JSON labels from a short instruction and the review.
Training used all 7,786 training reviews for one epoch, a peak learning rate of 0.0001 and
16 reviews per update. It took one hour on an RTX 4060 Ti with 16 GB, including the dev loss.

Our first two settings, with LoRA on the feed-forward layers as well, diverged during the first epoch.
Halving the learning rate from 0.0002 only delayed it. Repeating the first setting with smaller batches and added measurements showed
the outputs of the last feed-forward layer growing more than a hundredfold, so we kept LoRA to the attention layers.
We made these changes from the training loss and dev scores, before scoring test.

### Results

Test macro-F1 unless stated. The few-shot models saw ten labelled reviews. The other three were trained on the full training set.

| Model | T1 | T2a | T2b | T2b micro-F1 |
|---|---:|---:|---:|---:|
| Qwen3-8B, few-shot | 0.717 | 0.806 | 0.595 | 0.714 |
| Qwen3-14B, few-shot | 0.778 | 0.840 | 0.620 | 0.752 |
| ViSoBERT | **0.853** | 0.887 | 0.683 | 0.824 |
| PhoBERT | 0.851 | 0.877 | 0.711 | 0.828 |
| Qwen3-8B, fine-tuned | 0.815 | **0.893** | **0.745** | **0.849** |

![Test macro-F1 of the prompted, encoder and fine-tuned models](fine_tuning.png)

**Labels were worth more than a larger model.** Fine-tuning raised Qwen3-8B's T2b by 0.150 over few-shot (p < 0.001).
It also beat the few-shot 14B model by 0.053 on T2a and 0.125 on T2b (both p < 0.001).
The T1 lead over the 14B model, 0.037, could be chance (p = 0.054).

**It had the highest T2a and T2b scores, by a small margin over the encoders.** The T2b lead over PhoBERT is 0.034, or 0.020 on dev.
We have not tested whether it exceeds chance. About 0.010 of the test lead comes from one label, neutral STORAGE, with three test examples.
As between the two encoders, the widest gap is on neutral pairs (0.583 against 0.515).

**The encoders remained better on T1.** The fine-tuned model left out GENERAL on 175 of 1,381 reviews, which then fell back to positive.
It scored 71 of the 294 negative reviews as positive. The encoders avoid this fallback, since they always pick the most likely
sentiment for GENERAL. Part of the T1 gap may therefore come from how we read the answer.

## Limits

- Each setting ran once. The intervals cover the choice of test reviews. They do not cover the seed, the few-shot examples or the prompt wording.
- We trained the fine-tuned model for one epoch and did not tune its settings beyond making training stable.
- Both LLMs use 4-bit weights, so the scores may differ from those of the full-precision models.
- The LLMs' training data is not public. We cannot rule out that it includes some of these reviews.
