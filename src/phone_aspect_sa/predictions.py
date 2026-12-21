"""The prediction format shared by every method, and its JSON Lines files.

Every method returns one Prediction per review, and every prediction file has
one JSON object per line:

    {"id": "test-00042", "polarity": "positive", "aspects": {"CAMERA": "negative"}}

The scoring code reads only this format, so any method that produces it can be
compared with the others. See `Prediction` for what each field means.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .data import Review
from .labels import ASPECTS, POLARITIES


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

    Example:
        >>> Prediction("test-00042", "positive", {"CAMERA": "negative"}).to_dict()
        {'id': 'test-00042', 'polarity': 'positive', 'aspects': {'CAMERA': 'negative'}}
    """

    id: str
    polarity: str
    aspects: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if self.aspects is not None and not isinstance(self.aspects, MappingProxyType):
            object.__setattr__(self, "aspects", MappingProxyType(dict(self.aspects)))

    def to_dict(self) -> dict:
        """Return the prediction as a JSON-ready dict with keys id, polarity, aspects."""
        aspects = None if self.aspects is None else dict(self.aspects)
        return {"id": self.id, "polarity": self.polarity, "aspects": aspects}

    @classmethod
    def from_dict(cls, data: Mapping) -> Prediction:
        """Build a prediction from one parsed line of a prediction file.

        Only the structure is checked here; use `check_prediction` for the
        label values.

        Args:
            data: A mapping with keys "id" and "polarity", and optionally
                "aspects" (missing means None).

        Returns:
            The Prediction.

        Raises:
            PredictionError: "id" or "polarity" is missing, or there is a key
                other than the three above.
        """
        unknown = set(data) - {"id", "polarity", "aspects"}
        if unknown:
            raise PredictionError(f"unknown fields {sorted(unknown)} in {dict(data)}")
        if "id" not in data or "polarity" not in data:
            raise PredictionError(f"missing 'id' or 'polarity' in {dict(data)}")
        return cls(id=data["id"], polarity=data["polarity"], aspects=data.get("aspects"))


def check_prediction(pred: Prediction) -> None:
    """Check that one prediction uses only known labels.

    Args:
        pred: The prediction to check.

    Raises:
        PredictionError: The id is empty or not a string, the polarity is not
            one of POLARITIES, or `aspects` has a key outside ASPECTS or a
            value outside POLARITIES. Labels are case-sensitive: "Positive" is
            rejected.
    """
    if not isinstance(pred.id, str) or not pred.id:
        raise PredictionError(f"bad id {pred.id!r}")
    if pred.polarity not in POLARITIES:
        raise PredictionError(f"{pred.id}: polarity {pred.polarity!r} is not one of {POLARITIES}")
    if pred.aspects is None:
        return
    for aspect, polarity in pred.aspects.items():
        if aspect not in ASPECTS:
            raise PredictionError(f"{pred.id}: unknown aspect {aspect!r}")
        if polarity not in POLARITIES:
            raise PredictionError(f"{pred.id}: polarity {polarity!r} for {aspect} is not one of {POLARITIES}")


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
            all predictions have `aspects`.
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

    with_aspects = sum(p.aspects is not None for p in preds)
    if 0 < with_aspects < len(preds):
        raise PredictionError(f"only {with_aspects} of {len(preds)} predictions have aspects; give all or none")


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
