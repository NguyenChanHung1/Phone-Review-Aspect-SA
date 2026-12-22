"""Aspect-based sentiment analysis of Vietnamese smartphone reviews (UIT-ViSFD)."""

from .data import SPLITS, Review, load_split
from .labels import ASPECT_STATES, ASPECTS, GENERAL, POLARITIES, LabelError, encode_aspects, encode_polarity, parse_label

__all__ = [
    "ASPECT_STATES",
    "ASPECTS",
    "GENERAL",
    "POLARITIES",
    "SPLITS",
    "LabelError",
    "Review",
    "encode_aspects",
    "encode_polarity",
    "load_split",
    "parse_label",
]

__version__ = "0.1.0"
