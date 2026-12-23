# WP2 · M5 Vietnamese encoders

[Results notebook](results.ipynb) · [Report draft](report.md) · [Two slide drafts](slides.md) · [Learning curve](learning_curve.png)

The notebook includes the saved tables, learning curves, confusion matrices and per-aspect comparisons.
To rerun it from the repository root in a temporary environment, use
`uv run --no-project --with jupyterlab --with pandas --with matplotlib jupyter lab docs/wp2/results.ipynb`.
Choose **Run All Cells**. It reads the committed JSON scores and needs neither the dataset nor a GPU.

## Refresh comparisons without training

From the repository root, use the Python environment with the `wp2` extra.
The report reads the six local M5 test results and the two full-data dev results.
It never loads the encoders, predictions or gold labels.

```sh
python scripts/wp2_report.py
python scripts/wp2_report.py --m3 M3_1.json M3_10.json M3_25.json M3_50.json M3_100.json --m7 M7_10shot.json
```

By default the report uses WP1’s [Qwen3-14B-AWQ 10-shot result](../../results/llm-prompting/5c850c1c-seed0/test.json).
Use `--m7` to choose another 10-shot run. Supply `--m3` with WP4’s five TF-IDF plus logistic regression test JSONs when available.
Use only final runner JSONs, with the same test set and the shared training subsets. Confirm the M7 prompt variant before supplying it.
The figure shows a horizontal reference for M7 and lines for M5 and M3. The first strict win is reported separately by task and jointly across tasks.
A missing baseline stays pending. No values are copied from the proposal.

## Reproduce on a fresh checkout

Python 3.12 and CUDA PyTorch 2.8 were used on Windows. The optional extra keeps model dependencies out of the baseline environment.
Use the appropriate CUDA wheel for your machine. For the RTX 3060 setup used here:

```sh
uv sync --extra wp2 --locked --no-install-package torch
uv pip install --no-deps torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

Activate the project virtual environment, or use its Python executable directly.
On Windows this is `.venv\Scripts\python.exe`. Run from the repository root.

```sh
python scripts/download_data.py
python -m pytest -q
python scripts/run.py --list
```

The model IDs and revisions are pinned in [m5.py](../../src/phone_aspect_sa/methods/m5.py).
Use [PhoBERT-base](https://huggingface.co/vinai/phobert-base) and [ViSoBERT](https://huggingface.co/uitnlp/visobert).
For hub downloads, obtain any required model access beforehand. Alternatively place trusted local files in the following ignored directories.

| Directory | Files |
|---|---|
| `.cache/vinai/phobert-base/` | config.json, pytorch_model.bin, vocab.txt, bpe.codes |
| `.cache/uitnlp/visobert/` | config.json, pytorch_model.bin, sentencepiece.bpe.model |

For this run, ViSoBERT came from UIT. PhoBERT-base weights and configuration came from [QuangDuy/phobert_up](https://huggingface.co/QuangDuy/phobert_up), and tokenizer files from [congdt912/phobert-base](https://huggingface.co/congdt912/phobert-base).
All four matched VinAI’s Git blob IDs or LFS SHA-256 at the pinned revision. PhoBERT weight SHA-256 was `a0b0f0912c710147fbaac015b0a4011216a0061a56c03b840b639e40d3bb49cc`.

## Experiment protocol

```sh
python scripts/wp2_train.py
```

This invokes `scripts/run.py` for full-data dev runs, keeping the best model from epochs 1, 3 and 5 by T2b macro-F1.
The same metric picks the encoder for the curve. Each run uses seed 0.
The runner stores first-epoch timing, peak allocated training memory, the training sample fingerprint and inspected dev scores under `method_info`.
The saved M5 results predate this shared field. We renamed the original `training_info` field and made prediction paths relative for portability, preserving all scores and run metadata.
The full-data checkpoints and predictions stay local under `checkpoints/` and `outputs/`.

Only on a new experiment with the plan locked and full dev checkpoints present, run the following once.

```sh
python scripts/wp2_train.py --final
python scripts/wp2_report.py
```

The final stage restores both full-data models. For each smaller fraction it fits a fresh copy of the dev winner, selects the epoch on dev, and holds the selected weights in memory for one test evaluation.
All scoring goes through the repository runner and its test log. The wrapper skips existing test results and stops on an orphaned log entry.
A checkout with existing results can regenerate the report without downloading any weights.
For independent dev experiments use a different run ID, for example `python scripts/run.py --method visobert --fraction 0.1 --run-id local-dev`.
