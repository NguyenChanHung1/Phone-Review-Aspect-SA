"""Scores for review polarity, aspect detection, and aspect and polarity pairs.

- Review polarity: macro-F1 over the 3 polarities, and accuracy, on the
  reviews whose gold label has GENERAL. Other reviews have no gold polarity.
- Aspect detection: for each of the 10 aspects, binary F1 of "the review
  mentions it"; the macro-F1 is their mean. Polarity is ignored.
- Aspect and polarity: for each of the 30 ASPECT#polarity labels, binary F1;
  the macro-F1 is their mean. Micro-F1 pools the 30 labels.

Every average is over the full label set, so a label with no gold example and
no prediction counts as F1 = 0. On the official dev and test splits every
label has at least one gold example, so this never happens there.

`pr_auc` adds a threshold-free score for methods that output probabilities:
macro PR-AUC (average precision) for review polarity and aspect detection.
`score` computes it automatically when the predictions carry
`polarity_scores` or `aspect_scores`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support

from .data import Review
from .labels import ASPECTS, POLARITIES
from .predictions import Prediction, validate

PAIR_LABELS: tuple[str, ...] = tuple(f"{a}#{p}" for a in ASPECTS for p in POLARITIES)
"""The 30 aspect and polarity labels, e.g. "CAMERA#negative"."""


def score(gold: Sequence[Review], preds: Sequence[Prediction]) -> dict:
    """Score predictions against labelled reviews.

    Args:
        gold: Reviews with their labels, e.g. `load_split("dev")`.
        preds: Exactly one prediction per review, in any order; they are
            matched to reviews by id.

    Returns:
        A JSON-ready dict:

        - "n_reviews": number of reviews scored.
        - "polarity": review polarity scores, on the reviews with a gold
          GENERAL label only:
            - "n": number of those reviews.
            - "macro_f1", "accuracy": floats, None if n is 0.
            - "per_class": for each polarity, a dict with "precision",
              "recall", "f1" and "support" (number of gold examples).
            - "confusion": {"labels": POLARITIES, "rows_are": "gold",
              "matrix": 3x3 counts}, None if n is 0.
        - "aspect_detection": None if the predictions have no aspects, else
          {"macro_f1": float, "per_aspect": {aspect: precision, recall, f1,
          support}} over the 10 aspects.
        - "aspect_polarity": None if the predictions have no aspects, else
          {"macro_f1": float, "micro_f1": float, "per_label": {label:
          precision, recall, f1, support}} over the 30 PAIR_LABELS.
        - "pr_auc": None if the predictions have no scores, else the result
          of `pr_auc` on their polarity_scores and aspect_scores.
        - "headline": the main numbers, see `headline`.

    Raises:
        ValueError: A gold review has its labels hidden.
        PredictionError: The predictions do not cover the reviews exactly
            (see `predictions.validate`).
    """
    if any(r.aspects is None for r in gold):
        raise ValueError("gold reviews must keep their labels")
    validate(preds, gold)
    by_id = {p.id: p for p in preds}
    ordered = [by_id[r.id] for r in gold]

    result = {
        "n_reviews": len(gold),
        "polarity": _score_polarity(gold, ordered),
        "aspect_detection": None,
        "aspect_polarity": None,
        "pr_auc": None,
    }
    if ordered and ordered[0].aspects is not None:
        result["aspect_detection"] = _score_aspect_detection(gold, ordered)
        result["aspect_polarity"] = _score_aspect_polarity(gold, ordered)
    if ordered and (ordered[0].polarity_scores is not None or ordered[0].aspect_scores is not None):
        result["pr_auc"] = pr_auc(gold, *_score_arrays(ordered))
    result["headline"] = headline(result)
    return result


def _score_arrays(preds: Sequence[Prediction]) -> tuple:
    """Stack the scores of predictions into (n, 3) and (n, 10) arrays, or None."""
    polarity = aspects = None
    if preds[0].polarity_scores is not None:
        polarity = [[p.polarity_scores[c] for c in POLARITIES] for p in preds]
    if preds[0].aspect_scores is not None:
        aspects = [[p.aspect_scores[a] for a in ASPECTS] for p in preds]
    return polarity, aspects


def pr_auc(gold: Sequence[Review], polarity_proba=None, aspect_proba=None) -> dict:
    """Macro PR-AUC of predicted probabilities, for methods that have them.

    PR-AUC is computed as average precision, one class against the rest, then
    averaged over classes. Unlike F1 it needs no threshold: it measures how
    well the scores rank the gold examples above the others. A random ranking
    scores about the share of gold examples in that class (e.g. 0.02 for a
    rare aspect), not 0.5 as with ROC-AUC, which suits imbalanced labels.

    Args:
        gold: Reviews with their labels, in the same order as the rows of the
            arrays, e.g. `load_split("dev")`.
        polarity_proba: Array-like of shape (len(gold), 3): the score of each
            polarity for each review, columns in POLARITIES order (positive,
            neutral, negative). Probabilities are typical, but any score where
            higher means more likely works. Rows of reviews without a gold
            GENERAL label are ignored. None to skip.
        aspect_proba: Array-like of shape (len(gold), 10): the probability
            that each review mentions each aspect, columns in ASPECTS order.
            None to skip.

    Returns:
        A JSON-ready dict:

        - "polarity": None if polarity_proba is None, else {"n": reviews
          scored, "macro_pr_auc": float, "per_class": {polarity: float}}.
        - "aspect_detection": None if aspect_proba is None, else
          {"macro_pr_auc": float, "per_aspect": {aspect: float}}.

        A class with no gold example gets None and is left out of the mean.

    Raises:
        ValueError: A gold review has its labels hidden, or an array has the
            wrong shape or a value that is not a finite number.

    Example:
        >>> clf.fit(X_train, y_train)                        # doctest: +SKIP
        >>> pr_auc(dev, polarity_proba=clf.predict_proba(X_dev))  # doctest: +SKIP
    """
    if any(r.aspects is None for r in gold):
        raise ValueError("gold reviews must keep their labels")
    result = {"polarity": None, "aspect_detection": None}

    if polarity_proba is not None:
        scores = _check_scores(polarity_proba, len(gold), len(POLARITIES), "polarity_proba")
        rows = [i for i, r in enumerate(gold) if r.polarity is not None]
        y = np.array([[gold[i].polarity == p for p in POLARITIES] for i in rows], dtype=int).reshape(-1, len(POLARITIES))
        per_class = _average_precision(y, scores[rows], POLARITIES)
        result["polarity"] = {"n": len(rows), "macro_pr_auc": _mean(per_class), "per_class": per_class}

    if aspect_proba is not None:
        scores = _check_scores(aspect_proba, len(gold), len(ASPECTS), "aspect_proba")
        y = np.array([[a in r.aspects for a in ASPECTS] for r in gold], dtype=int).reshape(-1, len(ASPECTS))
        per_aspect = _average_precision(y, scores, ASPECTS)
        result["aspect_detection"] = {"macro_pr_auc": _mean(per_aspect), "per_aspect": per_aspect}
    return result


def headline(result: dict) -> dict:
    """Pick the five numbers of the main results table from a `score` result.

    Args:
        result: The dict returned by `score`.

    Returns:
        {"polarity_macro_f1", "polarity_accuracy", "aspect_macro_f1",
        "pair_macro_f1", "pair_micro_f1", "polarity_pr_auc",
        "aspect_pr_auc"} mapped to floats. The aspect numbers are None for
        methods that do not predict aspects, and the PR-AUC numbers are None
        for methods without probabilities.
    """
    detection, pairs = result["aspect_detection"], result["aspect_polarity"]
    curves = result.get("pr_auc") or {}
    pol_curve, asp_curve = curves.get("polarity"), curves.get("aspect_detection")
    return {
        "polarity_macro_f1": result["polarity"]["macro_f1"],
        "polarity_accuracy": result["polarity"]["accuracy"],
        "aspect_macro_f1": detection and detection["macro_f1"],
        "pair_macro_f1": pairs and pairs["macro_f1"],
        "pair_micro_f1": pairs and pairs["micro_f1"],
        "polarity_pr_auc": pol_curve and pol_curve["macro_pr_auc"],
        "aspect_pr_auc": asp_curve and asp_curve["macro_pr_auc"],
    }


def format_summary(result: dict) -> str:
    """Format the headline numbers of a `score` result as a short text table.

    Args:
        result: The dict returned by `score`.

    Returns:
        Four lines: the number of reviews scored, then one line per task,
        plus a PR-AUC line for methods with probabilities. "n/a" stands for
        a score that was not computed.
    """

    def fmt(value):
        return "  n/a" if value is None else f"{value:.3f}"

    h = result["headline"]
    lines = [
        f"Reviews scored: {result['n_reviews']} ({result['polarity']['n']} with a gold review polarity)",
        f"  Review polarity      macro-F1 {fmt(h['polarity_macro_f1'])}   accuracy {fmt(h['polarity_accuracy'])}",
        f"  Aspect detection     macro-F1 {fmt(h['aspect_macro_f1'])}",
        f"  Aspect and polarity  macro-F1 {fmt(h['pair_macro_f1'])}   micro-F1 {fmt(h['pair_micro_f1'])}",
    ]
    if result.get("pr_auc"):
        lines.append(f"  Macro PR-AUC         polarity {fmt(h['polarity_pr_auc'])}   aspect detection {fmt(h['aspect_pr_auc'])}")
    return "\n".join(lines)


def _score_polarity(gold: Sequence[Review], preds: Sequence[Prediction]) -> dict:
    pairs = [(r.polarity, p.polarity) for r, p in zip(gold, preds) if r.polarity is not None]
    if not pairs:
        return {"n": 0, "macro_f1": None, "accuracy": None, "per_class": {}, "confusion": None}
    y_true, y_pred = map(list, zip(*pairs))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(POLARITIES), average=None, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(POLARITIES))
    return {
        "n": len(pairs),
        "macro_f1": float(np.mean(f1)),
        "accuracy": float(np.mean([t == p for t, p in pairs])),
        "per_class": _per_label(POLARITIES, precision, recall, f1, support),
        "confusion": {
            "labels": list(POLARITIES),
            "rows_are": "gold",
            "matrix": matrix.tolist(),
        },
    }


def _score_aspect_detection(gold: Sequence[Review], preds: Sequence[Prediction]) -> dict:
    y_true = np.array([[a in r.aspects for a in ASPECTS] for r in gold])
    y_pred = np.array([[a in p.aspects for a in ASPECTS] for p in preds])
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    return {
        "macro_f1": float(np.mean(f1)),
        "per_aspect": _per_label(ASPECTS, precision, recall, f1, support),
    }


def _score_aspect_polarity(gold: Sequence[Review], preds: Sequence[Prediction]) -> dict:
    def indicator(aspect_maps):
        return np.array([[m.get(a) == p for a in ASPECTS for p in POLARITIES] for m in aspect_maps])

    y_true = indicator(r.aspects for r in gold)
    y_pred = indicator(p.aspects for p in preds)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )
    _, _, micro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="micro", zero_division=0)
    return {
        "macro_f1": float(np.mean(f1)),
        "micro_f1": float(micro_f1),
        "per_label": _per_label(PAIR_LABELS, precision, recall, f1, support),
    }


def _per_label(labels, precision, recall, f1, support) -> dict:
    return {
        label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
        for label, p, r, f, s in zip(labels, precision, recall, f1, support)
    }



def _check_scores(values, n_rows: int, n_cols: int, name: str) -> np.ndarray:
    try:
        scores = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numbers") from None
    if scores.shape != (n_rows, n_cols):
        raise ValueError(f"{name} has shape {scores.shape}, expected ({n_rows}, {n_cols})")
    if not np.isfinite(scores).all():
        raise ValueError(f"{name} has NaN or infinite values")
    return scores


def _average_precision(y: np.ndarray, scores: np.ndarray, labels) -> dict:
    return {
        label: float(average_precision_score(y[:, j], scores[:, j])) if y[:, j].any() else None
        for j, label in enumerate(labels)
    }


def _mean(values: dict) -> float | None:
    defined = [v for v in values.values() if v is not None]
    return float(np.mean(defined)) if defined else None
