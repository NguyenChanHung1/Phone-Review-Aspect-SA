# WP3: ViT5 prompting and ViT5 ABSA classifier evaluation

## Summary

We tested two ViT5-based checkpoints on Vietnamese smartphone reviews from UIT-ViSFD:

1. **Pretrained ViT5-Base** (`VietAI/vit5-base`) was tested with three prompt templates and structured text generation. On 100 sampled dev reviews, none of the outputs passed the strict format parser for any template. The outputs inspected included repetitions, symbols and copied prompt fragments; the run does not demonstrate reliable ABSA generation.
2. **ViSoLex ViT5 ABSA** (`visolex/vit5-absa-smartphone`) is a fine-tuned multi-aspect classifier. On the complete dev split it achieved aspect macro-F1 0.402 and aspect–sentiment micro-F1 0.171 under the notebook's current assumptions. These numbers are **preliminary**: the sentiment class order, aspect-head order, checkpoint loading, and independence of the evaluation split still need verification.

These are different architectures and evaluation paths. The results do not establish a controlled comparison of prompting versus fine-tuning. In particular, the classifier is not an instruction-following generator and was evaluated using review text only.

## Data and metrics

UIT-ViSFD contains Vietnamese smartphone reviews annotated with ten aspect categories: SCREEN, CAMERA, FEATURES, BATTERY, PERFORMANCE, STORAGE, DESIGN, PRICE, GENERAL and SER&ACC. An aspect has positive, neutral or negative sentiment when annotated; otherwise it is absent. The separate OTHERS marker is not one of the ten scored aspects.

The official dev split contains **1,112 reviews**. Review-level polarity is the sentiment of GENERAL; only reviews with a gold GENERAL label are included in review polarity metrics. Aspect detection is evaluated over all ten aspect categories; aspect–sentiment metrics cover the 30 aspect–sentiment combinations. Macro PR-AUC is computed as one-vs-rest average precision, averaged across classes with at least one positive example. Probability scores are not necessarily calibrated.

The seven project metrics are polarity macro-F1, polarity accuracy, aspect detection macro-F1, aspect–sentiment macro-F1 and micro-F1, polarity macro PR-AUC and aspect detection macro PR-AUC. Small dev samples may omit rare classes; comparisons should identify the evaluated sample and class support.

## Experiment 1: pretrained ViT5-Base

### Method

The first experiment used `VietAI/vit5-base`, a pretrained Vietnamese text-to-text encoder–decoder model, without ABSA fine-tuning. The same sample of 100 dev reviews was evaluated using seed 42 in three separately prompted inference runs:

- **A — review only:** the model receives the review text.
- **B — instruction:** the review is accompanied by a task description and requested output format.
- **C — few-shot:** the instruction and review are accompanied by two fixed example answers.

The requested output was one `ASPECT=state` line per aspect, with state `absent`, `positive`, `neutral` or `negative`. A strict parser extracted generated labels. Missing or invalid aspect lines were treated as absent. If GENERAL had no valid sentiment, the notebook chose the highest-scoring non-absent GENERAL candidate for review polarity.

For PR-AUC, the notebook used teacher forcing to score four candidate continuations per aspect, conditional on canonicalized preceding generated lines. Softmax normalized candidate sequence scores; aspect presence was calculated as one minus the absent score. The three non-absent GENERAL scores were renormalized for review polarity. These are conditional candidate scores, not calibrated marginal probabilities. Generation and candidate scoring can therefore disagree.

### Results: 100 sampled dev reviews

| Metric | A: review only | B: instruction | C: few-shot |
|---|---:|---:|---:|
| Polarity macro-F1 | 0.235897 | 0.155039 | 0.160000 |
| Polarity accuracy | 0.333333 | 0.175439 | 0.315789 |
| Aspect detection macro-F1 | 0.000000 | 0.000000 | 0.000000 |
| Aspect–sentiment macro-F1 | 0.000000 | 0.000000 | 0.000000 |
| Aspect–sentiment micro-F1 | 0.000000 | 0.000000 | 0.000000 |
| Polarity macro PR-AUC | 0.305233 | 0.403360 | 0.334971 |
| Aspect detection macro PR-AUC | 0.341636 | 0.383725 | 0.380664 |
| Parse failure rate | 1.000000 | 1.000000 | 1.000000 |
| Inference time (seconds) | 479.70 | 478.60 | 562.84 |

The values above are the results reported from the Kaggle run. Timing covers the notebook's measured inference and scoring phase, not all setup and model download time.

### Interpretation

All generated outputs failed the complete-format check. Inspection of the 100 case-C records in `generation.jsonl` found repetitions, symbols and copied example fragments. A separate single-review check showed similarly unstructured output for all three variants. The nonzero review-polarity metrics include the candidate-score fallback; they are not evidence of successful structured generation. PR-AUC can be nonzero even when generation fails, because candidate scoring uses a separate path.

The outcome is consistent with a pretrained model that has not been fine-tuned to follow ABSA instructions. Tokenizer and checkpoint compatibility should also be checked before attributing all output problems to the model's training. These results should not be interpreted as proof that few-shot prompting is generally ineffective.

## Experiment 2: ViSoLex ViT5 ABSA classifier

### Method and assumptions

The second experiment used the already fine-tuned `visolex/vit5-absa-smartphone` checkpoint. Its model card describes an aspect sentiment classifier trained on ViSFD. The Kaggle notebook loaded the model and applied it to review text without further training. This checkpoint uses classification logits, not structured text generation; it has no generation parser or parse failure rate.

The notebook assumed the model-card aspect order `BATTERY, CAMERA, DESIGN, FEATURES, GENERAL, PERFORMANCE, PRICE, SCREEN, SER&ACC, STORAGE`, and four states per aspect. It assumed sentiment columns `negative, neutral, positive` followed by `absent`. **This class order is not verified:** the model card's prose and usage example give conflicting sentiment orders. The absent-column and aspect-head mappings also need confirmation against training code or checkpoint configuration.

Aspect predictions used argmax over the four states. Review polarity was the most probable non-absent GENERAL sentiment. Aspect presence scores were `1 − P(absent)`; the three GENERAL sentiment scores were renormalized for polarity PR-AUC. The classifier results below are conditional on these assumptions.

### Results: complete dev split

| Project metric | Result |
|---|---:|
| Polarity macro-F1 | 0.365364 |
| Polarity accuracy | 0.541364 |
| Aspect detection macro-F1 | 0.401999 |
| Aspect–sentiment macro-F1 | 0.093765 |
| Aspect–sentiment micro-F1 | 0.171060 |
| Polarity macro PR-AUC | 0.414691 |
| Aspect detection macro PR-AUC | 0.331241 |

The run evaluated 1,112 reviews. The following separate diagnostic flattened the ten aspect states per review into 11,120 review–aspect pairs. It uses a four-class metric definition and is **not a confirmed reproduction** of the model card's reported metrics.

| Diagnostic metric | All pairs | Gold-present aspects only |
|---|---:|---:|
| Accuracy | 0.301259 | 0.291616 |
| Macro-F1 | 0.223322 | 0.216748 |
| Weighted-F1 | 0.363831 | 0.325634 |
| Macro-precision | 0.278910 | 0.257697 |
| Macro-recall | 0.319147 | 0.242808 |
| Number of pairs | 11,120 | 3,316 |

For the all-pairs diagnostic, the gold support was 1,011 negative, 381 neutral, 1,924 positive and 7,804 absent. Under the assumed mapping, absent recall was 0.31. An always-absent predictor would achieve approximately 70.2% four-state accuracy on this split but would identify no aspect opinions; this illustrates why accuracy alone is misleading for imbalanced data.

On the earlier 100-review sample, applying the model card example's additional 0.5 threshold to the winning non-absent class reduced aspect macro-F1 from 0.393 to 0.220 and pair micro-F1 from 0.154 to 0.097. This was an exploratory dev-sample comparison, not evidence that all thresholding is ineffective. PR-AUC did not change because the underlying scores were unchanged.

### Why the model-card numbers differ

The model card reports test accuracy 0.9533, macro-F1 0.6676, weighted-F1 0.7663, macro-precision 0.7513 and macro-recall 0.6013. Our numbers do not reproduce them. The card does not clearly establish enough detail about the test split, metric aggregation, treatment of absent states or sentiment mapping to determine the cause. The model was trained on ViSFD, but the precise training and evaluation split provenance must be checked before treating this dev evaluation as independent.

The low observed results could reflect incorrect or mismatched label/head mappings, loading or preprocessing problems, different metrics, or model performance; the available evidence does not establish which explanation is correct. Changing the sentiment order would change sentiment metrics, but not absent detection if the absent column and aspect-head order are correct.

## Recommended next steps

1. Inspect Kaggle's model-loading diagnostics for missing, unexpected, mismatched or newly initialized weights. Verify that the trained classifier heads were loaded.
2. Obtain the exact sentiment class IDs, absent ID, aspect-head order and preprocessing from the authors' training implementation or confirmation. Compare the notebook to those definitions without selecting a mapping solely to maximize dev scores.
3. Confirm which ViSFD splits were used for model training and model selection. Preserve an independent held-out test set for the final evaluation.
4. Re-run the full dev split with the verified interface; inspect per-class support, precision–recall curves and example errors. If useful, choose an aspect-presence threshold on dev, then evaluate that fixed choice on independent test data.
5. For the A/B/C prompting research question, use a suitable instruction-following or task-fine-tuned generative model and report it separately from this classifier. Include raw outputs, parse failures, candidate-scoring definitions and runtime.

## Reproducibility and artifacts

- Original data source: [UIT-ViSFD repository](https://github.com/LuongPhan/UIT-ViSFD); project manifest: `data/manifest.json`.
- Pretrained checkpoint and project: [VietAI ViT5](https://github.com/vietai/ViT5).
- Fine-tuned classifier and model card: [visolex/vit5-absa-smartphone](https://huggingface.co/visolex/vit5-absa-smartphone).
- Dataset card: [visolex/ViSFD](https://huggingface.co/datasets/visolex/ViSFD).
- Kaggle notebooks: `notebooks/vit5_wp3_kaggle.ipynb` and `notebooks/visolex_vit5_absa_kaggle.ipynb`.

The tables above transcribe results shared from Kaggle during this investigation. Full raw outputs, model-loading logs, library versions and GPU configuration should be archived with any final submission. The notebooks were not independently rerun for this report.
