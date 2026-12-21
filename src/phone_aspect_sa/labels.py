"""Label vocabulary of UIT-ViSFD and the parser for its label strings."""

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
"""The 10 aspects. OTHERS is not an aspect: it marks text that evaluates none."""

POLARITIES: tuple[str, ...] = ("positive", "neutral", "negative")

GENERAL = "GENERAL"
"""The aspect whose polarity is the gold label of the review polarity task."""

OTHERS = "OTHERS"

_ITEM = re.compile(r"\{([^{}#]+)(?:#([^{}#]+))?\};?")


class LabelError(ValueError):
    """A label string that does not follow the UIT-ViSFD format."""


def parse_label(label: str) -> tuple[dict[str, str], bool]:
    """Parse one label string into its aspect polarities and its OTHERS flag.

    >>> parse_label("{CAMERA#Negative};{GENERAL#Positive};{OTHERS};")
    ({'CAMERA': 'negative', 'GENERAL': 'positive'}, True)

    Polarities are lowercased. Raises LabelError on an empty string, an unknown
    aspect or polarity, an aspect given twice, or text outside the braces.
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
