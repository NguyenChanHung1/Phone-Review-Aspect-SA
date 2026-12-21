import pytest

from phone_aspect_sa.data import Review
from phone_aspect_sa.predictions import (
    Prediction,
    PredictionError,
    read_jsonl,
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
