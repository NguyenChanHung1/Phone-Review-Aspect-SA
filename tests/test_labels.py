import numpy as np
import pytest

from phone_aspect_sa.data import Review
from phone_aspect_sa.labels import ASPECT_STATES, ASPECTS, POLARITIES, LabelError, encode_aspects, encode_polarity, parse_label


def test_vocabulary():
    assert len(ASPECTS) == 10 and len(set(ASPECTS)) == 10
    assert "OTHERS" not in ASPECTS
    assert POLARITIES == ("positive", "neutral", "negative")


@pytest.mark.parametrize(
    "label, aspects, others",
    [
        ("{CAMERA#Negative};{GENERAL#Positive};", {"CAMERA": "negative", "GENERAL": "positive"}, False),
        ("{SER&ACC#Neutral};", {"SER&ACC": "neutral"}, False),
        ("{OTHERS};", {}, True),
        ("{BATTERY#Positive};{OTHERS};", {"BATTERY": "positive"}, True),
        ("  {PRICE#Negative};  ", {"PRICE": "negative"}, False),
        ("{PRICE#Negative}", {"PRICE": "negative"}, False),
    ],
)
def test_parse_valid(label, aspects, others):
    assert parse_label(label) == (aspects, others)


@pytest.mark.parametrize(
    "label",
    [
        "",
        "   ",
        "{BATTERY#Positive",
        "{UNKNOWN#Positive};",
        "{CAMERA#Good};",
        "{CAMERA};",
        "{OTHERS#Positive};",
        "{CAMERA#Positive};{CAMERA#Negative};",
        "{CAMERA#Positive};garbage",
        "garbage{CAMERA#Positive};",
    ],
)
def test_parse_invalid(label):
    with pytest.raises(LabelError):
        parse_label(label)


def labelled(*aspects):
    return [Review(f"r{i}", "", aspects=a) for i, a in enumerate(aspects)]


def test_aspect_states():
    assert ASPECT_STATES == ("none", "positive", "neutral", "negative")


def test_encode_polarity():
    reviews = labelled({"GENERAL": "positive"}, {"CAMERA": "negative"}, {"GENERAL": "neutral"}, {"GENERAL": "negative"})
    y = encode_polarity(reviews)
    assert y.tolist() == [0, -1, 1, 2]
    assert y.dtype.kind == "i"
    assert [POLARITIES[c] for c in y[y >= 0]] == ["positive", "neutral", "negative"]


def test_encode_aspects():
    reviews = labelled({"CAMERA": "negative", "GENERAL": "positive"}, {}, {"STORAGE": "neutral"})
    codes = encode_aspects(reviews)
    assert codes.shape == (3, 10)
    expected = np.zeros((3, 10), dtype=int)
    expected[0, ASPECTS.index("CAMERA")] = 3
    expected[0, ASPECTS.index("GENERAL")] = 1
    expected[2, ASPECTS.index("STORAGE")] = 2
    assert (codes == expected).all()


def test_encode_empty():
    assert encode_polarity([]).shape == (0,)
    assert encode_aspects([]).shape == (0, 10)


@pytest.mark.parametrize("encode", [encode_polarity, encode_aspects])
def test_encode_needs_labels(encode):
    with pytest.raises(ValueError):
        encode([Review("r0", "")])
