"""Run a method end to end: load, fit, predict, score, and save the results.

Every number in the results comes through `run`, so that all methods see the
same data, the same hidden labels and the same scoring. The test split is
locked: it is scored only when `final=True`, and every test scoring is
appended to results/test_log.jsonl.

Files written for a run:
    outputs/<method>/<run_id>/<split>.jsonl   predictions (not in git)
    results/<method>/<run_id>/<split>.json    scores and run details (in git)
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import pkgutil
import random
import subprocess
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import methods as _methods_package
from .base import BaseMethod, get_method
from .data import Review, load_split, train_subset
from .metrics import score
from .predictions import Prediction, PredictionError, validate, write_jsonl

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = ROOT / "outputs"
RESULTS_DIR = ROOT / "results"
TEST_LOG = "test_log.jsonl"


class SplitLockedError(RuntimeError):
    """Raised when the test split is scored without final=True."""


def load_methods() -> None:
    """Import every module in phone_aspect_sa.methods, registering its methods."""
    for module in pkgutil.iter_modules(_methods_package.__path__):
        if not module.name.startswith("_"):
            importlib.import_module(f"{_methods_package.__name__}.{module.name}")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and, if installed, PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_run_id(seed: int, config: Mapping, fraction: float = 1.0) -> str:
    """Build a run id from the config, the train fraction and the seed.

    Args:
        seed: The run's seed.
        config: Hyperparameters other than the seed.
        fraction: Share of the training split used.

    Returns:
        "<8 hex digits of the config hash>-seed<seed>", e.g. "3f2a9c1b-seed0",
        or "3f2a9c1b-f0.1-seed0" when fraction is below 1. The same inputs
        always give the same id, so rerunning overwrites the earlier files.
    """
    blob = json.dumps(dict(config), sort_keys=True, default=str)
    part = f"-f{fraction:g}" if fraction < 1 else ""
    return f"{hashlib.sha256(blob.encode()).hexdigest()[:8]}{part}-seed{seed}"


def hide(reviews: Sequence[Review], keep_labels: bool, keep_star: bool) -> list[Review]:
    """Remove what a method may not see from each review.

    Args:
        reviews: Labelled reviews.
        keep_labels: Keep the gold labels (training and dev reviews).
        keep_star: Keep the star rating.

    Returns:
        New Review objects; the originals are unchanged.
    """
    if not keep_labels:
        return [r.hide_labels(keep_star=keep_star) for r in reviews]
    if keep_star:
        return list(reviews)
    return [dataclasses.replace(r, n_star=None) for r in reviews]


def check_order(preds: Sequence[Prediction], reviews: Sequence[Review]) -> None:
    """Raise PredictionError unless preds match reviews one to one, in order."""
    validate(preds, reviews)
    for i, (pred, review) in enumerate(zip(preds, reviews)):
        if pred.id != review.id:
            raise PredictionError(f"prediction {i} is for {pred.id}, expected {review.id}; keep the input order")


def git_state() -> dict:
    """Return the current commit and whether the working tree has changes.

    Changes under results/ do not count: earlier runs write there, and would
    otherwise mark every later run of a batch as dirty.

    Returns:
        {"commit": hash or None, "dirty": bool or None}; None when git is
        unavailable.
    """
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()

    try:
        changes = git("status", "--porcelain", "--", ".", ":(exclude)results")
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(changes)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def record_test_scoring(entry: Mapping, results_dir: Path = RESULTS_DIR) -> None:
    """Append one line to results/test_log.jsonl.

    Args:
        entry: What was scored and its headline scores.
        results_dir: Directory of the log.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / TEST_LOG).open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(entry), ensure_ascii=False, default=str) + "\n")


def run(
    method: str | BaseMethod,
    *,
    split: str = "dev",
    seed: int = 0,
    config: Mapping | None = None,
    final: bool = False,
    fraction: float = 1.0,
    run_id: str | None = None,
    outputs_dir: Path = OUTPUTS_DIR,
    results_dir: Path = RESULTS_DIR,
) -> dict:
    """Fit a method on train, predict a split, score it and save everything.

    Args:
        method: A registered method name, or a method instance (then `seed`
            and `config` are ignored and read from the instance).
        split: "dev" or "test".
        seed: Random seed; also passed to the method.
        config: Hyperparameters passed to the method's `__init__`.
        final: Required to score the test split. Use it once per final model.
        fraction: Share of the training split to fit on, for learning curves;
            see `data.train_subset`. Dev is always passed whole.
        run_id: Name of the run's folder. Defaults to `make_run_id`.
        outputs_dir: Root for prediction files.
        results_dir: Root for result files and the test log.

    Returns:
        The saved result: method name, run id, split, config, train
        fraction and size, polarity source, git state, timings, the
        method's `run_info`, file paths and the `scores` dict of
        `metrics.score`.

    Raises:
        SplitLockedError: split is "test" and final is False.
        ValueError: split is unknown, or fraction is not in (0, 1].
        KeyError: The method name is not registered.
        PredictionError: The method's predictions do not cover the split in
            order or use unknown labels, or its probabilities fail the checks
            of `predictions.to_predictions`.
    """
    if split not in ("dev", "test"):
        raise ValueError(f"split must be 'dev' or 'test', not {split!r}")
    if split == "test" and not final:
        raise SplitLockedError("the test split is scored once per final model; pass final=True (--final) to do it")

    if isinstance(method, BaseMethod):
        instance = method
    else:
        load_methods()
        instance = get_method(method)(seed=seed, **dict(config or {}))
    cls = type(instance)
    config = instance.get_config()
    seed = config.get("seed", seed)
    run_id = run_id or make_run_id(seed, {k: v for k, v in config.items() if k != "seed"}, fraction)

    train = train_subset(load_split("train"), fraction)
    dev = load_split("dev")
    gold = dev if split == "dev" else load_split("test")

    set_seed(seed)
    started = time.perf_counter()
    instance.fit(hide(train, True, cls.uses_star), hide(dev, True, cls.uses_star))
    fit_seconds = time.perf_counter() - started

    inputs = hide(gold, False, cls.uses_star)
    started = time.perf_counter()
    preds = instance.predictions(inputs)
    predict_seconds = time.perf_counter() - started
    check_order(preds, inputs)

    pred_path = Path(outputs_dir) / cls.name / run_id / f"{split}.jsonl"
    result_path = Path(results_dir) / cls.name / run_id / f"{split}.json"
    write_jsonl(preds, pred_path)

    scores = score(gold, preds)
    result = {
        "method": cls.name,
        "run_id": run_id,
        "split": split,
        "seed": seed,
        "config": config,
        "polarity_source": cls.polarity_source,
        "uses_star": cls.uses_star,
        "train_fraction": fraction,
        "train_size": len(train),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(),
        "seconds": {"fit": round(fit_seconds, 2), "predict": round(predict_seconds, 2)},
        "method_info": instance.run_info(),
        "predictions_file": str(pred_path),
        "scores": scores,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")

    if split == "test":
        record_test_scoring(
            {
                "created": result["created"],
                "method": cls.name,
                "run_id": run_id,
                "config": config,
                "train_fraction": fraction,
                "git": result["git"],
                "headline": scores["headline"],
            },
            Path(results_dir),
        )
    return result
