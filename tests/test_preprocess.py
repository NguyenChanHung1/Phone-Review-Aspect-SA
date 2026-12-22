import unicodedata

import pytest

from phone_aspect_sa.base import BaseMethod
from phone_aspect_sa.data import Review
from phone_aspect_sa.preprocess import normalize


@pytest.mark.parametrize(
    "raw, expected",
    [
        # NFC and lowercase
        (unicodedata.normalize("NFD", "Pin Trâu"), "pin trâu"),
        # abbreviations, whole words only
        ("ko đc", "không được"),
        ("đt dùng ok, nv tgdđ nhiệt tình", "điện thoại dùng ok, nhân viên thế giới di động nhiệt tình"),
        ("pin 5000 k thể đòi hỏi hơn", "pin 5000 không thể đòi hỏi hơn"),
        ("kkkk", "kkkk"),
        ("giá 500k", "giá 500k"),
        ("khoẻ", "khoẻ"),
        # emoji and emoticons become tokens
        ("đẹp:)) quá", "đẹp :)) quá"),
        ("ok👍👍", "ok 👍 👍"),
        ("máy đẹp❤️", "máy đẹp ❤"),
        ("tệ:(", "tệ :("),
        ("hay^^", "hay ^^"),
        ("mua lúc 10:30", "mua lúc 10:30"),
        # negation, repeated letters and punctuation are kept
        ("không lag, không nóng", "không lag, không nóng"),
        ("đẹpppp!!!", "đẹpppp!!!"),
        # whitespace
        ("  pin \n\t trâu  ", "pin trâu"),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


def test_normalize_is_idempotent():
    text = "Máy ok,pin trâu nhưng ko đc sạc nhanh:(( 😂"
    assert normalize(normalize(text)) == normalize(text)


def test_default_preprocess_normalizes():
    class Plain(BaseMethod):
        def predict(self, reviews):
            return []

    class Raw(Plain):
        def preprocess(self, text):
            return text

    reviews = [Review(id="a", text="Pin Trâu, ko lag")]
    assert Plain().texts(reviews) == ["pin trâu, không lag"]
    assert Raw().texts(reviews) == ["Pin Trâu, ko lag"]
