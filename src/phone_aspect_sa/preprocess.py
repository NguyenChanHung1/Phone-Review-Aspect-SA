"""Shared text normalization for Vietnamese reviews.

`normalize` is what `BaseMethod.preprocess` applies by default. Methods that
want the raw text, e.g. models with their own tokenizer, override
`preprocess` to return the text unchanged.
"""

from __future__ import annotations

import re
import unicodedata

ABBREVIATIONS: dict[str, str] = {
    # không
    "ko": "không", "k": "không", "kh": "không", "kg": "không", "khg": "không",
    "hk": "không", "hok": "không", "hông": "không",
    # được
    "đc": "được", "dc": "được", "đk": "được", "dk": "được", "đươc": "được",
    # nouns
    "đt": "điện thoại", "dt": "điện thoại", "đth": "điện thoại", "dthoai": "điện thoại",
    "sp": "sản phẩm", "nv": "nhân viên", "mn": "mọi người", "ae": "anh em",
    "tgdd": "thế giới di động", "tgdđ": "thế giới di động", "fb": "facebook",
    # function words
    "j": "gì", "r": "rồi", "vs": "với", "cx": "cũng", "cũg": "cũng", "cg": "cũng",
    "nhưg": "nhưng", "nhg": "nhưng", "ms": "mới", "trc": "trước", "ntn": "như thế nào",
    "wa": "quá", "qá": "quá", "qa": "quá", "mik": "mình", "mk": "mình",
    # verbs and adjectives
    "sd": "sử dụng", "bt": "bình thường", "bth": "bình thường", "thik": "thích", "bik": "biết",
    "oke": "ok", "okie": "ok", "oki": "ok", "okê": "ok", "okela": "ok",
}
"""Common abbreviations in the training split, each replaced only as a whole word.

Ambiguous ones are left out: single-letter pronouns (a, e, m, t), "h" (giờ or
hours), "v" (vậy or volts) and "tr" (triệu or trước).
"""

_ABBREVIATION = re.compile(
    r"\b(?:" + "|".join(map(re.escape, sorted(ABBREVIATIONS, key=len, reverse=True))) + r")\b"
)
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B50\u2B55]")
# :) :(( :D :v ;)) =)) ^^ <3; not "10:30", and not a letter that starts a word.
_EMOTICON = re.compile(r"(?<!\d)(?:[:;=][-']?(?:\)+|\(+|[dpv3]+(?!\w))|\^\^|<3)")
_VARIATION_SELECTOR = re.compile("[\uFE0E\uFE0F]")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Normalize one review text.

    Steps, in order:
        1. Unicode NFC, so that the same letter always has the same code
           points (240 training reviews are not in NFC).
        2. Lowercase.
        3. Put spaces around emoji and emoticons such as ":))", so that they
           become tokens of their own.
        4. Expand the abbreviations in `ABBREVIATIONS`, as whole words only:
           "ko đc" becomes "không được", but "kkkk" and "500k" stay as they are.
        5. Collapse runs of whitespace into one space.

    Negation words, repeated letters and punctuation are kept.

    Args:
        text: A raw review text.

    Returns:
        The normalized text.

    Example:
        >>> normalize("Máy ok,pin trâu nhưng ko đc sạc nhanh:((")
        'máy ok,pin trâu nhưng không được sạc nhanh :(('
    """
    text = unicodedata.normalize("NFC", text).lower()
    text = _VARIATION_SELECTOR.sub("", text)
    text = _EMOJI.sub(lambda m: f" {m.group()} ", text)
    text = _EMOTICON.sub(lambda m: f" {m.group()} ", text)
    text = _ABBREVIATION.sub(lambda m: ABBREVIATIONS[m.group()], text)
    return _SPACES.sub(" ", text).strip()
