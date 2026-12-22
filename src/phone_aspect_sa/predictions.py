"""The prediction format shared by every method, and its JSON Lines files.

Every method returns one Prediction per review, and every prediction file has
one JSON object per line:

    {"id": "test-00042", "polarity": "positive", "aspects": {"CAMERA": "negative"}}

Methods that output probabilities also fill "polarity_scores" and
"aspect_scores"; `to_predictions` builds such predictions from probability
arrays and checks the arrays strictly. The scoring code reads only this
format, so any method that produces it can be compared with the others. See
`Prediction` for what each field means.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from .data import Review
from .labels import ASPECT_STATES, ASPECTS, POLARITIES

PROBABILITY_TOLERANCE = 1e-3
"""How far a row of probabilities may sum from 1."""


class PredictionError(ValueError):
    """Raised for predictions that break the format or do not match the reviews."""


@dataclass(frozen=True)
class Prediction:
    """A method's prediction for one review, covering both tasks.

    The two fields are separate predictions, scored separately:

    - `polarity` answers "is the review as a whole positive, neutral or
      negative?" (review polarity task). Its gold label is the annotators'
      overall opinion, stored as the polarity of GENERAL. It is not an average
      or a vote over the aspects: on the training split, a majority vote of
      the other aspects agrees with it on only 74% of reviews. How a method
      produces it is up to the method: a dedicated classifier, its own GENERAL
      prediction with a fallback, or anything else.
    - `aspects` answers "which aspects does the review evaluate, and with what
      polarity?" (aspect detection and aspect and polarity tasks). It may hold
      GENERAL with a polarity different from `polarity`; each is scored in its
      own task.

    Attributes:
        id: Id of the review being predicted, e.g. "test-00042".
        polarity: One of POLARITIES. Required for every review, including
            those without a gold GENERAL label; it is only scored on reviews
            that have one.
        aspects: Maps each aspect the method predicts the review evaluates to
            its polarity, e.g. {"CAMERA": "negative"}. Keys from ASPECTS, values
            from POLARITIES. {} means "evaluates no aspect". None means the
            method does not predict aspects, as with the sentiment lexicon;
            then the aspect scores are not computed. Stored read-only.
        polarity_scores: Probability of each polarity, e.g. {"positive": 0.7,
            "neutral": 0.2, "negative": 0.1}: all 3 keys, values in [0, 1]
            summing to 1. None for methods without probabilities. Used for
            PR-AUC only; `polarity` is what F1 scores.
        aspect_scores: Probability that the review evaluates each aspect, e.g.
            {"CAMERA": 0.91, ...}: all 10 keys, values in [0, 1], independent
            of each other. Needs `aspects`. None for methods without
            probabilities. Used for PR-AUC only.

    Methods with probabilities rarely build these fields by hand: they return
    arrays from `predict` and `to_predictions` fills them.

    Example:
        >>> Prediction("test-00042", "positive", {"CAMERA": "negative"}).to_dict()
        {'id': 'test-00042', 'polarity': 'positive', 'aspects': {'CAMERA': 'negative'}}
    """

    id: str
    polarity: str
    aspects: Mapping[str, str] | None = None
    polarity_scores: Mapping[str, float] | None = None
    aspect_scores: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        for name in ("aspects", "polarity_scores", "aspect_scores"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, MappingProxyType):
                object.__setattr__(self, name, MappingProxyType(dict(value)))

    def to_dict(self) -> dict:
        """Return the prediction as a JSON-ready dict.

        Returns:
            Keys id, polarity and aspects, plus polarity_scores and
            aspect_scores when they are set.
        """
        aspects = None if self.aspects is None else dict(self.aspects)
        data = {"id": self.id, "polarity": self.polarity, "aspects": aspects}
        for name in ("polarity_scores", "aspect_scores"):
            if getattr(self, name) is not None:
                data[name] = dict(getattr(self, name))
        return data

    @classmethod
    def from_dict(cls, data: Mapping) -> Prediction:
        """Build a prediction from one parsed line of a prediction file.

        Only the structure is checked here; use `check_prediction` for the
        label values.

        Args:
            data: A mapping with keys "id" and "polarity", and optionally
                "aspects", "polarity_scores" and "aspect_scores" (missing
                means None).

        Returns:
            The Prediction.

        Raises:
            PredictionError: "id" or "polarity" is missing, or there is an
                unknown key.
        """
        unknown = set(data) - {"id", "polarity", "aspects", "polarity_scores", "aspect_scores"}
        if unknown:
            raise PredictionError(f"unknown fields {sorted(unknown)} in {dict(data)}")
        if "id" not in data or "polarity" not in data:
            raise PredictionError(f"missing 'id' or 'polarity' in {dict(data)}")
        return cls(
            id=data["id"],
            polarity=data["polarity"],
            aspects=data.get("aspects"),
            polarity_scores=data.get("polarity_scores"),
            aspect_scores=data.get("aspect_scores"),
        )


def check_prediction(pred: Prediction) -> None:
    """Check that one prediction uses only known labels.

    Args:
        pred: The prediction to check.

    Raises:
        PredictionError: The id is empty or not a string, the polarity is not
            one of POLARITIES, `aspects` has a key outside ASPECTS or a value
            outside POLARITIES, or the scores break the rules in `Prediction`.
            Labels are case-sensitive: "Positive" is rejected.
    """
    if not isinstance(pred.id, str) or not pred.id:
        raise PredictionError(f"bad id {pred.id!r}")
    if pred.polarity not in POLARITIES:
        raise PredictionError(f"{pred.id}: polarity {pred.polarity!r} is not one of {POLARITIES}")
    if pred.aspects is not None:
        for aspect, polarity in pred.aspects.items():
            if aspect not in ASPECTS:
                raise PredictionError(f"{pred.id}: unknown aspect {aspect!r}")
            if polarity not in POLARITIES:
                raise PredictionError(f"{pred.id}: polarity {polarity!r} for {aspect} is not one of {POLARITIES}")

    if pred.polarity_scores is not None:
        _check_score_map(pred.id, "polarity_scores", pred.polarity_scores, POLARITIES)
        total = sum(pred.polarity_scores.values())
        if abs(total - 1) > PROBABILITY_TOLERANCE:
            raise PredictionError(f"{pred.id}: polarity_scores sum to {total:.4f}, not 1")
    if pred.aspect_scores is not None:
        if pred.aspects is None:
            raise PredictionError(f"{pred.id}: aspect_scores needs aspects")
        _check_score_map(pred.id, "aspect_scores", pred.aspect_scores, ASPECTS)


def _check_score_map(pred_id: str, name: str, scores: Mapping, keys: Sequence[str]) -> None:
    if set(scores) != set(keys):
        raise PredictionError(f"{pred_id}: {name} must have exactly the keys {list(keys)}, got {sorted(scores)}")
    for key, value in scores.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise PredictionError(f"{pred_id}: {name}[{key!r}] = {value!r} is not a finite number")
        if not 0 <= value <= 1:
            raise PredictionError(f"{pred_id}: {name}[{key!r}] = {value} is outside [0, 1]")


def validate(preds: Sequence[Prediction], reviews: Sequence[Review]) -> None:
    """Check that a set of predictions covers exactly the given reviews.

    Order does not matter: predictions are matched to reviews by id.

    Args:
        preds: One prediction per review, in any order.
        reviews: The reviews the predictions are for, e.g. a whole split.

    Raises:
        PredictionError: A prediction uses unknown labels (see
            `check_prediction`), an id is predicted twice, a review has no
            prediction, a prediction has no matching review, or some but not
            all predictions have `aspects`, `polarity_scores` or
            `aspect_scores`.
    """
    for pred in preds:
        check_prediction(pred)

    counts = Counter(p.id for p in preds)
    duplicates = sorted(i for i, n in counts.items() if n > 1)
    if duplicates:
        raise PredictionError(f"{len(duplicates)} ids predicted twice, e.g. {duplicates[:3]}")

    expected = {r.id for r in reviews}
    missing = sorted(expected - counts.keys())
    extra = sorted(counts.keys() - expected)
    if missing or extra:
        raise PredictionError(
            f"predictions do not match the reviews: {len(missing)} missing (e.g. {missing[:3]}), "
            f"{len(extra)} unexpected (e.g. {extra[:3]})"
        )

    for name in ("aspects", "polarity_scores", "aspect_scores"):
        given = sum(getattr(p, name) is not None for p in preds)
        if 0 < given < len(preds):
            raise PredictionError(f"only {given} of {len(preds)} predictions have {name}; give all or none")


def to_predictions(
    reviews: Sequence[Review],
    polarity_proba,
    polarity_labels: Sequence,
    aspect_proba=None,
    aspect_threshold: float | None = None,
) -> list[Prediction]:
    """Turn probability arrays into predictions, checking the arrays strictly.

    A method with probabilities can return them from `predict` as a dict, and
    `BaseMethod.predictions` calls this function. It can also be called
    directly, e.g. to score dev in `fit`.

    Decisions:
        - Review polarity: the most probable polarity.
        - Aspects: an aspect is predicted when its most probable state is not
          "none", or, with `aspect_threshold`, when 1 - P(none) reaches the
          threshold. Its polarity is the most probable of the 3 polarities.

    Args:
        reviews: The reviews predicted, in the order of the array rows.
        polarity_proba: Array-like of shape (n, 3): class probabilities, e.g.
            `clf.predict_proba(X)` or a softmax output.
        polarity_labels: The polarity of each column of polarity_proba, e.g.
            `clf.classes_`: names ("negative", "neutral", "positive") or codes
            of `labels.encode_polarity` (0, 1, 2), in any order. The columns
            are reordered from these labels. For a PyTorch model trained on
            `encode_polarity` codes, pass POLARITIES.
        aspect_proba: Array-like of shape (n, 10, 4), or None if the method
            does not predict aspects: for each aspect in ASPECTS order, the
            probabilities of its 4 states in ASPECT_STATES order (none,
            positive, neutral, negative), as output by a model trained on
            `labels.encode_aspects` codes.
        aspect_threshold: Optional threshold in (0, 1) on 1 - P(none), e.g.
            chosen on dev. None uses the most probable state.

    Returns:
        One Prediction per review, in order, with polarity_scores, and with
        aspects and aspect_scores when aspect_proba is given.

    Raises:
        PredictionError: The labels are not the 3 polarities; an array has the
            wrong shape, values that are not finite or outside [0, 1], or rows
            that do not sum to 1 (as when logits are passed instead of
            probabilities); or aspect_threshold is outside (0, 1). The message
            says how to fix it.
    """
    n = len(reviews)
    order = _column_order(polarity_labels)
    pol = _probabilities(polarity_proba, (n, len(POLARITIES)), "polarity_proba")[:, order]

    asp = None
    if aspect_proba is not None:
        asp = _probabilities(aspect_proba, (n, len(ASPECTS), len(ASPECT_STATES)), "aspect_proba")
        if aspect_threshold is not None and not 0 < aspect_threshold < 1:
            raise PredictionError(f"aspect_threshold must be in (0, 1), not {aspect_threshold}")

    preds = []
    for i, review in enumerate(reviews):
        polarity_scores = {p: float(v) for p, v in zip(POLARITIES, pol[i])}
        aspects = aspect_scores = None
        if asp is not None:
            mention = 1 - asp[i, :, 0]
            if aspect_threshold is None:
                chosen = asp[i].argmax(axis=1) != 0
            else:
                chosen = mention >= aspect_threshold
            aspects = {a: POLARITIES[int(asp[i, j, 1:].argmax())] for j, a in enumerate(ASPECTS) if chosen[j]}
            aspect_scores = {a: float(np.clip(m, 0, 1)) for a, m in zip(ASPECTS, mention)}
        preds.append(
            Prediction(
                id=review.id,
                polarity=POLARITIES[int(pol[i].argmax())],
                aspects=aspects,
                polarity_scores=polarity_scores,
                aspect_scores=aspect_scores,
            )
        )
    return preds


def _column_order(labels: Sequence) -> list[int]:
    """Column index of each polarity, in POLARITIES order."""
    names = []
    for label in list(labels):
        if isinstance(label, (int, np.integer)) and not isinstance(label, bool):
            if not 0 <= label < len(POLARITIES):
                raise PredictionError(f"polarity code {label} is not one of 0, 1, 2 (see labels.encode_polarity)")
            names.append(POLARITIES[int(label)])
        else:
            names.append(str(label).lower())
    if sorted(names) != sorted(POLARITIES):
        raise PredictionError(
            f"polarity_labels must name each of {POLARITIES} once, got {list(labels)}; "
            "pass clf.classes_, or POLARITIES for a model trained on encode_polarity codes"
        )
    return [names.index(p) for p in POLARITIES]


def _probabilities(values, shape: tuple[int, ...], name: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError, RuntimeError) as err:
        raise PredictionError(f"{name} is not an array of numbers ({err}); for a tensor, pass .detach().cpu().numpy()") from None
    if array.shape != shape:
        raise PredictionError(f"{name} has shape {array.shape}, expected {shape}")
    if not np.isfinite(array).all():
        raise PredictionError(f"{name} has NaN or infinite values")
    if array.min(initial=0) < -PROBABILITY_TOLERANCE or array.max(initial=0) > 1 + PROBABILITY_TOLERANCE:
        raise PredictionError(
            f"{name} has values outside [0, 1] (min {array.min():.3g}, max {array.max():.3g}); "
            "pass probabilities, not logits: apply softmax"
        )
    sums = array.sum(axis=-1)
    bad = np.abs(sums - 1) > PROBABILITY_TOLERANCE
    if bad.any():
        index = tuple(int(i) for i in np.argwhere(bad)[0])
        raise PredictionError(
            f"{name} rows must sum to 1, but row {index} sums to {sums[index]:.4f}; "
            "pass probabilities, not logits: apply softmax over the last axis"
        )
    return np.clip(array, 0, 1)


def write_jsonl(preds: Iterable[Prediction], path: str | Path) -> None:
    """Write predictions to a JSON Lines file, one object per line.

    Vietnamese text is written as is (UTF-8, no escapes). Missing parent
    directories are created and an existing file is overwritten. Nothing is
    validated; call `validate` first if needed.

    Args:
        preds: The predictions, written in the given order.
        path: Destination file, usually ending in ".jsonl".
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for pred in preds:
            f.write(json.dumps(pred.to_dict(), ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[Prediction]:
    """Read a prediction file written by `write_jsonl` or by any other tool.

    Blank lines are skipped. Each prediction is checked with
    `check_prediction`; whether the file covers a whole split is checked later,
    by `validate` or `metrics.score`.

    Args:
        path: The JSON Lines file to read.

    Returns:
        The predictions, in file order.

    Raises:
        FileNotFoundError: The file does not exist.
        PredictionError: A line is not a JSON object, lacks a required key,
            or uses unknown labels. The message gives the line number.
    """
    preds = []
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as err:
                raise PredictionError(f"{path}:{line_no}: not valid JSON ({err})") from err
            if not isinstance(data, dict):
                raise PredictionError(f"{path}:{line_no}: expected a JSON object")
            try:
                pred = Prediction.from_dict(data)
                check_prediction(pred)
            except PredictionError as err:
                raise PredictionError(f"{path}:{line_no}: {err}") from err
            preds.append(pred)
    return preds
