import pytest

from phone_aspect_sa.labels import ASPECTS, POLARITIES, LabelError, parse_label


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
