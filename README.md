# phone-rv-aspect-sa

Aspect-based sentiment analysis of Vietnamese smartphone reviews.

Given the text of one review, the system predicts:

- **Review polarity:** positive, neutral or negative for the review as a whole.
- **Aspect sentiment:** the aspects the review mentions, each with its polarity. There are 10 aspects: SCREEN, CAMERA, FEATURES, BATTERY, PERFORMANCE, STORAGE, DESIGN, PRICE, GENERAL and SER&ACC (service and accessories).

```
Input:   "Máy đẹp, pin trâu dùng 2 ngày, nhưng camera chụp đêm hơi mờ. Giá hơi cao."

Review polarity:   positive
Aspect sentiment:  DESIGN#Positive, BATTERY#Positive, CAMERA#Negative, PRICE#Negative
```

**Status:** work in progress. The data scripts work; the methods and the scoring script are not implemented yet.

## Methods

All methods share the same data, preprocessing and scoring, so differences in score come from the method alone.

| Method | Labelled data it uses | Predicts |
| --- | --- | --- |
| Majority class; star-rating rule | None | Review polarity, aspect sentiment |
| Sentiment lexicon (positive minus negative word count) | None | Review polarity |
| PMI semantic orientation with seed words "tốt" and "kém" (Turney, 2002) | None, unlabelled text only | Review polarity |
| TF-IDF with logistic regression | Full train split | Review polarity, aspect sentiment |
| CNN for sentence classification (Kim, 2014) | Full train split | Review polarity, aspect sentiment |
| Fine-tuned PhoBERT and ViSoBERT | Full train split | Review polarity, aspect sentiment |
| ViT5 text-to-text with instructions, in the style of InstructABSA | Full train split | Review polarity, aspect sentiment |
| LLM prompting: zero-shot, few-shot and three-hop chain of thought | 0 to 20 examples | Review polarity, aspect sentiment |

## Evaluation

Every method is scored on the official test split of [UIT-ViSFD](data/README.md):

- **Review polarity:** macro-F1 and accuracy, over the reviews that have a `GENERAL` label.
- **Aspect detection:** macro-F1 over the 10 aspects.
- **Aspect and polarity:** macro-F1 and micro-F1 over the 30 aspect and polarity labels.

Macro-F1 is the main metric because the classes are imbalanced: only 12% of aspect and polarity pairs are neutral.

## Repository layout

```
src/phone_aspect_sa/      the Python package
scripts/
  download_data.py        download UIT-ViSFD into data/raw/ and check it
  build_manifest.py       write or check data/manifest.json
  evaluate.py             score a prediction file (not implemented yet)
data/
  raw/                    the dataset files, not tracked by git
  manifest.json           checksums and statistics of the dataset files
  README.md               dataset description
tests/
```

## Getting started

Requires Python 3.10 or later and [uv](https://docs.astral.sh/uv/).

```
git clone git@github.com:NguyenChanHung1/Phone-Review-Aspect-SA.git
cd Phone-Review-Aspect-SA
uv sync
uv run python scripts/download_data.py
uv run pytest
```

`download_data.py` ends with `data/raw/ matches data/manifest.json.` when your copy of the dataset is the expected one.

To add a dependency, run `uv add <package>` and commit the updated `uv.lock` with your change.

## Conventions

- **Tune on dev, score on test once.** Hyperparameters, models and prompts are chosen on the dev split. Each final model is scored on the test split once.
- **The input is the review text only.** No method reads the star rating, except the star-rating baseline.
- **Do not edit `data/raw/`.** All preprocessing happens in code.

## Contributing

- Work on a branch named after the change, for example `phobert-visobert`.
- Merge into `main` through a pull request reviewed by someone else, with the tests passing.
- Do not commit data, model checkpoints, API keys or `.env` files. `.gitignore` already excludes the usual ones.
