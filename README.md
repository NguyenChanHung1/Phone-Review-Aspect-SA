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

**Status:** the runner supports the majority-class baseline, LLM prompting, [ViT5](#vit5) and [WP2's PhoBERT and ViSoBERT experiments](docs/wp2/README.md).

## Methods

All methods share the same data and scoring. Encoders can override the shared text normalization.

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
| LLM fine-tuning: LoRA on a 4-bit chat model | Full train split | Review polarity, aspect sentiment |

## Evaluation

Every method is scored on the official test split of [UIT-ViSFD](data/README.md):

- **Review polarity:** macro-F1 and accuracy, over the reviews that have a `GENERAL` label.
- **Aspect detection:** macro-F1 over the 10 aspects.
- **Aspect and polarity:** macro-F1 and micro-F1 over the 30 aspect and polarity labels.

Macro-F1 is the main metric because the classes are imbalanced: only 12% of aspect and polarity pairs are neutral.

Methods that output probabilities are also scored with macro PR-AUC for review polarity and aspect detection, automatically (see [Adding a method](#adding-a-method)). PR-AUC needs no threshold, so it separates how well a method ranks reviews from how well it picks a threshold. To compute it by hand, call `phone_aspect_sa.metrics.pr_auc(gold, polarity_proba=..., aspect_proba=...)`.

## Repository layout

```
src/phone_aspect_sa/      the Python package
scripts/
  download_data.py        download UIT-ViSFD into data/raw/ and check it
  build_manifest.py       write or check data/manifest.json
  run.py                  fit a method, predict a split, score and save it
  serve_llm.sh            serve a model with vLLM for LLM prompting and fine-tuning
  sft_train.py            fine-tune a 4-bit chat model with LoRA
  evaluate.py             score a prediction file
  compare.py              compare two runs by paired bootstrap
data/
  raw/                    the dataset files, not tracked by git
  manifest.json           checksums and statistics of the dataset files
  README.md               dataset description
results/                  scores of every run, tracked by git
outputs/                  prediction files, not tracked by git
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
- **Tune on aspect and polarity macro-F1.** Methods that predict review polarity only tune on review polarity macro-F1.
- **The input is the review text only.** No method reads the star rating, except the star-rating baseline.
- **Do not edit `data/raw/`.** All preprocessing happens in code.

## Adding a method

1. Add a module to `src/phone_aspect_sa/methods/` with a subclass of `BaseMethod`. [`methods/majority.py`](src/phone_aspect_sa/methods/majority.py) is the smallest example.
2. Give it a unique `name`, take hyperparameters as keyword arguments of `__init__` and store each under the same attribute name, as in scikit-learn.
3. Implement `predict`, and `fit` if the method learns anything. `predict` returns its output for the reviews, in order, in one of two forms (below).
4. `preprocess` applies the shared normalization in [`preprocess.py`](src/phone_aspect_sa/preprocess.py) by default (NFC, lowercase, emoji as tokens, common abbreviations expanded). Override it to return the raw text if the model has its own tokenizer, or to segment words.

**Labels.** A list with one `Prediction` per review, always with a polarity; `aspects` is set for every review or for none. For methods without probabilities, such as the majority class or LLM prompting.

**Probabilities.** A dict of arrays. The runner turns it into predictions (most probable polarity; an aspect is predicted when its most probable state is not "none") and adds PR-AUC to the scores:

```python
from phone_aspect_sa.labels import encode_aspects, encode_polarity

def fit(self, train, dev=None):
    y_pol = encode_polarity(train)    # (n,) 0 positive, 1 neutral, 2 negative, -1 no GENERAL label
    y_asp = encode_aspects(train)     # (n, 10) per aspect: 0 none, 1 positive, 2 neutral, 3 negative
    ...

def predict(self, reviews):
    return {
        "polarity": P_pol,                            # (n, 3) probabilities
        "polarity_labels": self.polarity_clf_.classes_,   # the polarity of each column
        "aspects": P_asp,                             # (n, 10, 4), optional
        "aspect_threshold": 0.4,                      # optional, on 1 - P(none), e.g. tuned on dev
    }
```

- `polarity_labels` is required because scikit-learn orders `classes_` alphabetically (negative, neutral, positive). Pass `clf.classes_`, or `POLARITIES` for a PyTorch model trained on `encode_polarity` codes.
- `aspects` follows the order of `encode_aspects`: aspects as in `ASPECTS`, states as in `ASPECT_STATES`.
- Pass probabilities, not logits, and keep the rows in the order of `reviews` (no shuffling at prediction time). Wrong shapes, values outside [0, 1] and rows that do not sum to 1 stop the run with a message saying how to fix them.
- To score dev inside `fit`, for example for early stopping, call `metrics.score(dev, self.predictions(dev))`: `predictions` turns either form into `Prediction` objects.

To keep facts about a run with its scores, such as the epoch early stopping chose, override `run_info` to return them as a dict; the runner saves it under `method_info` in the result file.

`tests/test_methods_contract.py` checks every method automatically: class attributes, a default for every hyperparameter, a JSON-serializable config, and an end-to-end run on a 4-review copy of the dataset. Set a class attribute `smoke_config` to a dict of small hyperparameters for that run, or to `None` to skip it (for example when the method needs a GPU).

The runner finds the method by name; no registration step is needed:

```
uv run python scripts/run.py --list
uv run python scripts/run.py --method majority                       # score on dev
uv run python scripts/run.py --method my-method --set lr=2e-5 --seed 0 1 2
uv run python scripts/run.py --method my-method --fraction 0.1      # fit on 10% of train
uv run python scripts/run.py --method my-method --config best.json --split test --final
```

Each run writes its predictions to `outputs/<method>/<run_id>/<split>.jsonl` and its scores to `results/<method>/<run_id>/<split>.json`. The run id is a hash of the hyperparameters plus the seed, so rerunning the same config overwrites the earlier files. Scoring the test split needs `--final` and is logged in `results/test_log.jsonl`.

For learning curves, `--fraction` fits on a stratified share of the training split. The subsets are fixed and nested (1% ⊂ 10% ⊂ 25% ⊂ 50%), so every method trains on the same reviews at each size.

To tell whether one run beats another by more than chance, compare them by paired bootstrap. The output gives, for each F1 score, the difference, its 95% confidence interval and a p-value:

```
uv run python scripts/compare.py --split dev --a results/<method>/<run_id>/dev.json --b results/<other>/<run_id>/dev.json
```

## LLM prompting

The `llm-prompting` method sends each review to a chat model and reads the aspect labels from its JSON answer. It does not run the model itself: it calls any server with an OpenAI-compatible API.

1. Say where the server is, in a `.env` file at the repository root (ignored by git):

   ```
   LLM_BASE_URL=http://127.0.0.1:8000/v1
   LLM_API_KEY=sk-...     # only if the server needs a key, e.g. https://api.openai.com/v1
   VLLM=/path/to/venv/bin/vllm   # for scripts/serve_llm.sh, if vllm is not on PATH
   ```

   A variable set in the environment wins over `.env`.

2. Serve a model. [vLLM](https://docs.vllm.ai) is not a dependency of this repository: install it in its own environment. Then, in a second terminal:

   ```
   scripts/serve_llm.sh                      # Qwen/Qwen3-14B-AWQ on port 8000, fits a 16 GB GPU
   scripts/serve_llm.sh Qwen/Qwen3-8B-AWQ    # another model; stop the first one before
   ```

   The script listens on 127.0.0.1 only, with no API key, and keeps vLLM from applying the model's default sampling settings, so only the method's own (greedy) apply. Its other settings are listed at the top of the script. Any other OpenAI-compatible server works too.

3. Install the client and run:

   ```
   uv sync --extra llm
   uv run python scripts/run.py --method llm-prompting                                 # zero-shot
   uv run python scripts/run.py --method llm-prompting --set prompt=few-shot --set k=10
   uv run python scripts/run.py --method llm-prompting --set prompt=three-hop
   uv run python scripts/run.py --method llm-prompting --set model=Qwen/Qwen3-8B-AWQ    # the model being served
   ```

The prompt styles are in [`prompts.py`](src/phone_aspect_sa/methods/llm_prompting/prompts.py):

- **zero-shot:** a description of the 10 aspects, then the review.
- **few-shot:** the same, with `k` labelled train reviews shown as earlier chat turns. The examples are chosen by the seed, rare aspect and polarity pairs first; with `--fraction` they come from the smaller training set.
- **three-hop:** three turns: which aspects the review evaluates, what opinion it holds on each, then the labels.

Every answer is cached in `cache/llm/<model>.jsonl` under its request, so a repeated run gives the same predictions without a server, and an interrupted run resumes where it stopped. Delete the file to ask the model again. After changing any prompt text, increase `PROMPT_VERSION` in `prompts.py` so the new results get a new run id.

## LLM fine-tuning

The `llm-sft` method uses the same chat model after supervised fine-tuning on the train split. The 4-bit AWQ weights stay frozen; only LoRA matrices beside the attention layers are trained, so the base model is exactly the one prompted above. The prompt is short, since the model learns the annotation rules from the labels.

Training and scoring are separate steps, and each needs the whole GPU:

1. Train. [uv](https://docs.astral.sh/uv/) installs the training packages (PyTorch, PEFT, GPTQModel) in an environment of their own on the first run. Stop `serve_llm.sh` first.

   ```
   uv run --script scripts/sft_train.py --max-steps 50     # speed test: time per epoch and peak memory, saves nothing
   uv run --script scripts/sft_train.py --until-epoch 1    # train one epoch, then stop
   ```

2. Serve the model with the adapter of that epoch, and score it on dev in a second terminal:

   ```
   scripts/serve_llm.sh Qwen/Qwen3-8B-AWQ checkpoints/llm-sft/qwen3-8b-awq-r16/epoch-1
   uv run python scripts/run.py --method llm-sft --set epoch=1
   ```

3. If another epoch looks worthwhile, stop the server and continue where training stopped:

   ```
   uv run --script scripts/sft_train.py --until-epoch 2 --resume
   ```

The learning-rate schedule covers `--epochs` (3) from the start, so stopping after an epoch and resuming follows the same schedule as training without a break. `--help` lists the hyperparameters; give each setting its own `--name`, and score it with `--set run=<name>`. Settings, losses and time per epoch are in `checkpoints/llm-sft/<name>/sft.json` and are copied into the result file under `method_info`. Checkpoints are not tracked by git.

Training stops with an error, without saving the epoch, if it becomes unstable: a NaN value, or a loss that climbs to 5 times its lowest. Lower `--lr` and start again.

## ViT5

`scripts/vit5_train.py` fine-tunes ViT5-base to write the labels of a review, for example `BATTERY: positive; PRICE: neutral`. `--prompt` sets the input: `review` (the review alone), `definition` (after a task definition) or `examples` (after the definition and two labelled reviews). It needs a GPU with 16 GB and the VietAI/vit5-base weights; the three runs take about 6, 12 and 19 minutes on an RTX 4060 Ti.

```bash
uv run --extra wp2 python scripts/vit5_train.py --prompt definition
uv run --extra wp2 python scripts/run.py --method vit5 --set prompt=definition   # dev
```

The committed results were made with torch 2.16.0 and transformers 4.57.6, not the versions in `uv.lock`. Checkpoints go to `checkpoints/vit5/` and are not in git. The instructions made no significant difference on test (`results/compare/rq6-*-test.json`).

## CNN

The `cnn-kim` method is the CNN of Kim (2014) for sentence classification, in its CNN-rand variant: the word embeddings start random and are learned with the network. One network predicts both tasks, from shared convolution features:

- **Review polarity:** 3 classes, trained on the reviews with a `GENERAL` label only.
- **Aspects:** for each of the 10 aspects, 4 states (none and the 3 polarities), trained on all reviews.

Each syllable or run of punctuation is a token, after the shared normalization. Every review is cut or padded to `max_len` tokens. Training stops when the dev pair macro-F1 has not improved for `patience` epochs, and keeps the weights of the best epoch. The result file records, under `method_info`, that epoch and, for every epoch, the train and dev loss, the dev F1 scores and the time taken, for learning curves.

PyTorch is an optional dependency. The CPU is enough:

```
uv sync --extra cnn
uv run python scripts/run.py --method cnn-kim
uv run python scripts/run.py --method cnn-kim --set balanced=false --set filter_sizes=[2,3,4]
```

## Report tables and figures

Every table and figure of the report is built from the result files by one command, so the report and the slides always match them:

```
uv run --with matplotlib python scripts/make_report_assets.py                # tables and figures
uv run python scripts/make_report_assets.py --no-figures                     # tables only
uv run --with matplotlib python scripts/make_report_assets.py --out <folder> # e.g. the report's LaTeX folder
```

[`report/assets.json`](report/assets.json) lists what each table and figure shows: for every row, the run folder it reads (`results/<method>/<run_id>`) and the split. When a method has its final results, set its `run` there and rerun the command. A row whose result file does not exist yet is left out with a warning; a result scored on the wrong split, or on fewer reviews than the split has, stops the build.

The output goes to `outputs/report/`: `tables/<name>.tex` (booktabs, for `\input`), `tables/<name>.md` (the same table for slides), and `figures/<name>.pdf` and `.png`. The LaTeX tables need `\usepackage{booktabs}`.

## WP5: Lexicon, PMI, Error Analysis & Report

WP5 implements the two label-free T1 baselines (`lexicon` and `pmi`), the plug-and-play error analysis script (`scripts/error_analysis.py`), the deterministic report asset generator (`scripts/build_wp5_report_assets.py`), and the Overleaf-ready LaTeX report (`report/main.tex`).

### Run WP5 baselines (M1 & M2)

```
uv run python scripts/run.py --method lexicon
uv run python scripts/run.py --method lexicon --set handle_negation=true --set neutral_margin=0 --split test --final
uv run python scripts/run.py --method pmi
uv run python scripts/run.py --method pmi --set smoothing=0.01 --set neutral_threshold=0.0 --set min_freq=5 --split test --final
```

### One-command refresh for tables, figures, and error analysis

```
uv run --with matplotlib python scripts/build_wp5_report_assets.py
```

This regenerates all LaTeX tables in `report/tables/`, deterministic PDF/PNG figures in `report/figures/`, and runs `scripts/error_analysis.py` to write `outputs/error_analysis/` and `report/tables/error_analysis.{md,tex}`. Use `--skip-error-analysis` to skip error sampling, or `--fallback-vit5-backup <dir>` to ingest a local backup of ViT5 JSONs before official WP3 results are merged.

While target T2 prediction files are pending, `scripts/error_analysis.py` falls back cleanly to the available official T1-only WP5 outputs (`lexicon` and `pmi`) and prints an `AVAILABLE`/`PENDING` status table without failing.

### Remaining missing items from the team (Các hạng mục còn thiếu để hoàn thiện)

- **WP3 (M6 ViT5 + instruction ablation):** `results/vit5/<run_id>/{dev,test}.json` for all three variants (`none`, `task_def`, `task_def_2shot`), `outputs/vit5/<run_id>/test.jsonl`, and the method/analysis draft for RQ6.
- **Prediction files for Error Analysis** (`outputs/<method>/<run_id>/test.jsonl`, gitignored under `outputs/` — share or regenerate locally at these exact paths):
  - WP1 (M7 — Hưng): `outputs/llm-prompting/5c850c1c-seed0/test.jsonl` (Qwen3-14B-AWQ, 10-shot) and `outputs/llm-sft/27a6c28f-seed0/test.jsonl` (Qwen3-8B-AWQ LoRA SFT)
  - WP2 (M5 — Hải): `outputs/phobert/wp2-100/test.jsonl` and `outputs/visobert/wp2-100/test.jsonl`
  - WP4 (M3/M4 — An): `outputs/tfidf-logreg/48318447-seed0/test.jsonl` and `outputs/cnn-kim/66e5c623-seed0/test.jsonl`
  - WP3 (M6): `outputs/vit5/<run_id>/test.jsonl`
- **Majority test result (minor):** `results/majority/44136fa3-seed0/test.json` (`main` currently has `dev.json` only; `report/tables/main_results.tex` notes the official test reference `0.281 / 0.727 / 0.146 / 0.035 / 0.288`).
- **Report review & PDF compilation (Duyệt nội dung & biên dịch PDF):** Section review/sign-off from WP1, WP3, and WP4 (WP2 is already documented in `docs/wp2/report.md` and WP1 in `docs/wp1/report.md`), then upload `report/` to Overleaf (or compile `report/main.tex` with `pdflatex`) to produce the 12–15 page PDF.

After dropping in the missing files above, re-run `uv run --with matplotlib python scripts/build_wp5_report_assets.py` to populate `tab:vit5-ablation`, the M6 row of `tab:main-results`, and `tab:error-analysis` automatically.

## Contributing

- Work on a branch named after the change, for example `phobert-visobert`.
- Merge into `main` through a pull request reviewed by someone else, with the tests passing.
- Do not commit data, model checkpoints, API keys or `.env` files. `.gitignore` already excludes the usual ones.
