"""Load the official UIT-ViSFD splits as Review objects."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import pandas as pd

from .labels import GENERAL, parse_label

SPLITS: tuple[str, ...] = ("train", "dev", "test")
SPLIT_FILES = {"train": "Train.csv", "dev": "Dev.csv", "test": "Test.csv"}

DATA_DIR_ENV = "PHONE_ASPECT_SA_DATA_DIR"
"""Environment variable that overrides the directory of the CSV files."""

_DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
_COLUMNS = ("index", "comment", "n_star", "label")


@dataclass(frozen=True)
class Review:
    """One review. Labels and star rating are None when hidden from a method."""

    id: str
    """Unique across splits, e.g. "test-00042"."""
    text: str
    n_star: int | None = None
    aspects: Mapping[str, str] | None = None
    """Polarity of each aspect the review mentions, e.g. {"CAMERA": "negative"}."""
    others: bool | None = None
    """Whether the label includes OTHERS."""

    @property
    def polarity(self) -> str | None:
        """Gold review polarity: the polarity of GENERAL, or None without one."""
        if self.aspects is None:
            return None
        return self.aspects.get(GENERAL)

    def hide_labels(self, keep_star: bool = False) -> Review:
        """Copy without the labels, and without the star rating unless kept."""
        return dataclasses.replace(
            self,
            aspects=None,
            others=None,
            n_star=self.n_star if keep_star else None,
        )


def data_dir() -> Path:
    """Directory of Train.csv, Dev.csv and Test.csv."""
    return Path(os.environ.get(DATA_DIR_ENV, _DEFAULT_DATA_DIR))


def load_split(split: str, directory: str | Path | None = None) -> list[Review]:
    """Load one official split, in file order.

    Raises FileNotFoundError if the file is missing, ValueError if it does not
    look like UIT-ViSFD, and LabelError if a label cannot be parsed.
    """
    if split not in SPLIT_FILES:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    path = Path(directory or data_dir()) / SPLIT_FILES[split]
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run scripts/download_data.py")

    df = pd.read_csv(path, dtype={"comment": str, "label": str})
    missing = [c for c in _COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} lacks columns {missing}")
    if not df["index"].is_unique:
        raise ValueError(f"{path} has duplicate values in 'index'")
    if df["comment"].isna().any() or df["label"].isna().any():
        raise ValueError(f"{path} has empty comments or labels")
    if not df["n_star"].between(1, 5).all():
        raise ValueError(f"{path} has star ratings outside 1 to 5")

    reviews = []
    for index, text, n_star, label in df[list(_COLUMNS)].itertuples(index=False):
        aspects, others = parse_label(label)
        reviews.append(
            Review(
                id=f"{split}-{int(index):05d}",
                text=text,
                n_star=int(n_star),
                aspects=MappingProxyType(aspects),
                others=others,
            )
        )
    return reviews
