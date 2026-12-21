"""Aspect-based sentiment analysis of Vietnamese smartphone reviews (UIT-ViSFD)."""

from .data import SPLITS, Review, load_split
from .labels import ASPECTS, GENERAL, POLARITIES, LabelError, parse_label

__all__ = [
    "ASPECTS",
    "GENERAL",
    "POLARITIES",
    "SPLITS",
    "LabelError",
    "Review",
    "load_split",
    "parse_label",
]

__version__ = "0.1.0"
