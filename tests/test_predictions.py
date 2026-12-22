import json

import numpy as np
import pytest

from phone_aspect_sa.data import Review
from phone_aspect_sa.labels import ASPECTS, POLARITIES
from phone_aspect_sa.predictions import (
    Prediction,
    PredictionError,
    check_prediction,
    read_jsonl,
    to_predictions,
    validate,
    write_jsonl,
)

REVIEWS = [Review(id=f"dev-0000{i}", text="t", aspects={}) for i in range(3)]


def preds(aspects=({}, {}, {})):
    return [Prediction(id=f"dev-0000{i}", polarity="positive", aspects=a) for i, a in enumerate(aspects)]


def test_roundtrip(tmp_path):
    original = [
        Prediction(id="dev-00000", polarity="negative", aspects={"CAMERA": "negative", "SER&ACC": "positive"}),
        Prediction(id="dev-00001", polarity="neutral", aspects={}),
        Prediction(id="dev-00002", polarity="positive", aspects=None),
    ]
    path = tmp_path / "sub" / "preds.jsonl"
    write_jsonl(original, path)
    assert read_jsonl(path) == original
    assert path.read_text(encoding="utf-8").splitlines()[2] == '{"id": "dev-00002", "polarity": "positive", "aspects": null}'


def test_aspects_are_read_only():
    pred = Prediction(id="a", polarity="positive", aspects={"CAMERA": "positive"})
    with pytest.raises(TypeError):
        pred.aspects["PRICE"] = "negative"


def test_validate_accepts_any_order():
    validate(list(reversed(preds())), REVIEWS)
    validate(preds((None, None, None)), REVIEWS)


@pytest.mark.parametrize(
    "bad",
    [
        preds()[:2],  # missing a review
        preds() + [Prediction(id="dev-00009", polarity="positive", aspects={})],  # unexpected id
        preds() + preds()[:1],  # duplicate id
        preds(({}, {}, None)),  # aspects for some predictions only
        [Prediction(id="dev-00000", polarity="good", aspects={})] + preds()[1:],
        [Prediction(id="dev-00000", polarity="positive", aspects={"OTHERS": "positive"})] + preds()[1:],
        [Prediction(id="dev-00000", polarity="positive", aspects={"CAMERA": "Positive"})] + preds()[1:],
    ],
)
def test_validate_rejects(bad):
    with pytest.raises(PredictionError):
        validate(bad, REVIEWS)


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        '["dev-00000", "positive"]',
        '{"id": "dev-00000"}',
        '{"id": "dev-00000", "polarity": "positive", "aspects": {}, "extra": 1}',
        '{"id": "dev-00000", "polarity": "great", "aspects": {}}',
    ],
)
def test_read_rejects(tmp_path, line):
    path = tmp_path / "preds.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(PredictionError):
        read_jsonl(path)


# Scores and to_predictions

POL_SCORES = {"positive": 0.7, "neutral": 0.2, "negative": 0.1}
ASP_SCORES = dict.fromkeys(ASPECTS, 0.1) | {"CAMERA": 0.9}


def aspect_proba(n, states):
    """(n, 10, 4) probabilities: every aspect "none" with 0.9, except the given ones."""
    proba = np.tile([0.9, 0.05, 0.03, 0.02], (n, len(ASPECTS), 1))
    for (i, aspect), row in states.items():
        proba[i, ASPECTS.index(aspect)] = row
    return proba


def test_scores_roundtrip_and_compact_json(tmp_path):
    scored = Prediction("dev-00000", "positive", {"CAMERA": "negative"}, POL_SCORES, ASP_SCORES)
    plain = Prediction("dev-00001", "neutral", None)
    path = tmp_path / "p.jsonl"
    write_jsonl([scored, plain], path)
    assert read_jsonl(path) == [scored, plain]
    # Methods without probabilities write the same lines as before.
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[1]) == {"id": "dev-00001", "polarity": "neutral", "aspects": None}
    with pytest.raises(TypeError):
        scored.polarity_scores["positive"] = 1.0


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"polarity_scores": {"positive": 0.7, "neutral": 0.3}}, "exactly the keys"),
        ({"polarity_scores": {"positive": 0.7, "neutral": 0.2, "negative": 0.2}}, "sum to"),
        ({"polarity_scores": {"positive": 1.5, "neutral": -0.4, "negative": -0.1}}, "outside"),
        ({"polarity_scores": {"positive": float("nan"), "neutral": 0.5, "negative": 0.5}}, "finite"),
        ({"polarity_scores": {"positive": True, "neutral": 0, "negative": 0}}, "finite"),
        ({"aspects": None, "aspect_scores": ASP_SCORES}, "needs aspects"),
        ({"aspects": {}, "aspect_scores": {"CAMERA": 0.9}}, "exactly the keys"),
    ],
)
def test_check_prediction_rejects_bad_scores(kwargs, message):
    kwargs = {"aspects": {}} | kwargs
    with pytest.raises(PredictionError, match=message):
        check_prediction(Prediction("dev-00000", "positive", **kwargs))


def test_validate_scores_all_or_none():
    mixed = [Prediction(r.id, "positive", {}, POL_SCORES if i == 0 else None) for i, r in enumerate(REVIEWS)]
    with pytest.raises(PredictionError, match="polarity_scores"):
        validate(mixed, REVIEWS)


def test_to_predictions_reorders_columns():
    # sklearn orders classes alphabetically: negative, neutral, positive.
    proba = [[0.1, 0.2, 0.7], [0.6, 0.3, 0.1], [0.2, 0.5, 0.3]]
    out = to_predictions(REVIEWS, proba, np.array(["negative", "neutral", "positive"]))
    assert [p.polarity for p in out] == ["positive", "negative", "neutral"]
    assert dict(out[0].polarity_scores) == pytest.approx({"positive": 0.7, "neutral": 0.2, "negative": 0.1})
    assert all(p.aspects is None and p.aspect_scores is None for p in out)
    validate(out, REVIEWS)

    # Codes of encode_polarity, e.g. clf.classes_ after training on them, give the same result.
    codes = to_predictions(REVIEWS, np.array(proba)[:, [2, 1, 0]], np.array([0, 1, 2]))
    assert [p.polarity for p in codes] == ["positive", "negative", "neutral"]


def test_to_predictions_aspects():
    proba = aspect_proba(3, {
        (0, "CAMERA"): [0.1, 0.1, 0.1, 0.7],    # clearly mentioned, negative
        (1, "PRICE"): [0.55, 0.40, 0.03, 0.02],  # "none" most probable, P(mentioned) = 0.45
    })
    pol = np.tile([0.6, 0.3, 0.1], (3, 1))
    out = to_predictions(REVIEWS, pol, POLARITIES, proba)
    assert [dict(p.aspects) for p in out] == [{"CAMERA": "negative"}, {}, {}]
    assert out[0].aspect_scores["CAMERA"] == pytest.approx(0.9)
    assert out[1].aspect_scores["PRICE"] == pytest.approx(0.45)
    assert out[2].aspect_scores["GENERAL"] == pytest.approx(0.1)
    validate(out, REVIEWS)

    lowered = to_predictions(REVIEWS, pol, POLARITIES, proba, aspect_threshold=0.4)
    assert dict(lowered[1].aspects) == {"PRICE": "positive"}


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"polarity_labels": ["positive", "neutral"]}, "polarity_labels"),
        ({"polarity_labels": ["positive", "positive", "negative"]}, "polarity_labels"),
        ({"polarity_labels": [0, 1, 5]}, "code 5"),
        ({"polarity_proba": np.full((3, 2), 0.5)}, "shape"),
        ({"polarity_proba": np.full((2, 3), 1 / 3)}, "shape"),
        ({"polarity_proba": [[2.0, -1.0, 0.5]] * 3}, "logits"),
        ({"polarity_proba": [[0.5, 0.4, 0.4]] * 3}, "sum to 1"),
        ({"polarity_proba": [[np.nan, 0.5, 0.5]] * 3}, "NaN"),
        ({"polarity_proba": [["a", "b", "c"]] * 3}, "array of numbers"),
        ({"aspect_proba": np.full((3, 10), 0.5)}, "shape"),
        ({"aspect_proba": np.full((3, 10, 4), 0.5)}, "sum to 1"),
        ({"aspect_proba": aspect_proba(3, {}), "aspect_threshold": 1.0}, "aspect_threshold"),
    ],
)
def test_to_predictions_rejects(kwargs, message):
    args = {"polarity_proba": np.full((3, 3), 1 / 3), "polarity_labels": POLARITIES} | kwargs
    with pytest.raises(PredictionError, match=message):
        to_predictions(REVIEWS, **args)
