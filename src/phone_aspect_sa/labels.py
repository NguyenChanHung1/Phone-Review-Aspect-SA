"""Label vocabulary of UIT-ViSFD and the parser for its label strings.

In the CSV files, each review's labels are one string of items such as
"{CAMERA#Negative};{GENERAL#Positive};{OTHERS};". This module turns that
string into a dict of aspect polarities, and defines the names every other
module uses: the 10 aspects and the 3 polarities, always in lowercase.
"""

from __future__ import annotations

import re

ASPECTS: tuple[str, ...] = (
    "SCREEN",
    "CAMERA",
    "FEATURES",
    "BATTERY",
    "PERFORMANCE",
    "STORAGE",
    "DESIGN",
    "PRICE",
    "GENERAL",
    "SER&ACC",
)
"""The 10 aspects, in the order used by every score table.

SER&ACC is service and accessories. OTHERS is not an aspect: it marks text
that evaluates no aspect, and is kept apart (see `parse_label`).
"""

POLARITIES: tuple[str, ...] = ("positive", "neutral", "negative")
"""The 3 polarities, lowercased, in the order used by every score table."""

GENERAL = "GENERAL"
"""The aspect whose polarity is the gold label of the review polarity task.

It is the annotators' overall opinion of the review, not an aggregate of the
other aspects.
"""

OTHERS = "OTHERS"
"""Label for text that evaluates no aspect. It takes no polarity."""

_ITEM = re.compile(r"\{([^{}#]+)(?:#([^{}#]+))?\};?")


class LabelError(ValueError):
    """Raised for a label string that does not follow the UIT-ViSFD format."""


def parse_label(label: str) -> tuple[dict[str, str], bool]:
    """Parse one label string from the `label` column.

    The format is a sequence of "{ASPECT#Polarity}" items and at most one
    "{OTHERS}" item, each optionally followed by ";". Surrounding whitespace is
    ignored. The parser is strict: anything else raises LabelError rather than
    being skipped, so a malformed file fails loudly.

    Args:
        label: The raw label string, for example
            "{CAMERA#Negative};{GENERAL#Positive};{OTHERS};".

    Returns:
        A pair (aspects, others):

        - aspects: maps each aspect the review evaluates to its polarity,
          lowercased, for example {"CAMERA": "negative", "GENERAL": "positive"}.
          Keys are from ASPECTS and values from POLARITIES. Empty when the
          label is only "{OTHERS}".
        - others: True if the label contains "{OTHERS}".

    Raises:
        LabelError: The string is empty, names an unknown aspect or polarity,
            gives an aspect twice, gives OTHERS a polarity, or has text outside
            the braces.

    Example:
        >>> parse_label("{CAMERA#Negative};{GENERAL#Positive};{OTHERS};")
        ({'CAMERA': 'negative', 'GENERAL': 'positive'}, True)
    """
    label = label.strip()
    if not label:
        raise LabelError("empty label")

    aspects: dict[str, str] = {}
    others = False
    pos = 0
    for match in _ITEM.finditer(label):
        if match.start() != pos:
            raise LabelError(f"unexpected text {label[pos:match.start()]!r} in {label!r}")
        pos = match.end()

        name, polarity = match.group(1), match.group(2)
        if name == OTHERS:
            if polarity is not None:
                raise LabelError(f"OTHERS takes no polarity in {label!r}")
            others = True
            continue
        if name not in ASPECTS:
            raise LabelError(f"unknown aspect {name!r} in {label!r}")
        if polarity is None or polarity.lower() not in POLARITIES:
            raise LabelError(f"bad polarity {polarity!r} for {name} in {label!r}")
        if name in aspects:
            raise LabelError(f"aspect {name} given twice in {label!r}")
        aspects[name] = polarity.lower()

    if pos != len(label):
        raise LabelError(f"unexpected text {label[pos:]!r} in {label!r}")
    return aspects, others
