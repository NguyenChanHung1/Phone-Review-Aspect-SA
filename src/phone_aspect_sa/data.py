"""Load the official UIT-ViSFD splits as Review objects, and train subsets.

The CSV files are read from data/raw/ in the repository, or from the
directory named by the PHONE_ASPECT_SA_DATA_DIR environment variable (useful
on Kaggle or Colab). Run scripts/download_data.py to get them.
"""

from __future__ import annotations

import dataclasses
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from .labels import GENERAL, parse_label

SPLITS: tuple[str, ...] = ("train", "dev", "test")
"""Names of the official splits."""

SPLIT_FILES = {"train": "Train.csv", "dev": "Dev.csv", "test": "Test.csv"}
"""File name of each split inside the data directory."""

DATA_DIR_ENV = "PHONE_ASPECT_SA_DATA_DIR"
"""Environment variable that overrides the directory of the CSV files."""

SUBSET_SEED = 0
"""Seed of `train_subset`, fixed so that everyone trains on the same subsets."""

_DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
_COLUMNS = ("index", "comment", "n_star", "label")


@dataclass(frozen=True)
class Review:
    """One review with its labels.

    Methods receive reviews with the labels hidden (see `hide_labels`), so a
    method can only read `id` and `text`, plus `n_star` if it is allowed to.

    Attributes:
        id: "<split>-<index>", e.g. "test-00042". Unique across all splits.
        text: The review text, exactly as in the file.
        n_star: Star rating from 1 to 5, or None when hidden.
        aspects: Gold polarity of each aspect the review evaluates, e.g.
            {"CAMERA": "negative", "GENERAL": "positive"}. Keys from
            labels.ASPECTS, values from labels.POLARITIES. {} when the review
            evaluates no aspect. None when hidden. Read-only when loaded.
        others: Whether the gold label includes OTHERS. None when hidden.
    """

    id: str
    text: str
    n_star: int | None = None
    aspects: Mapping[str, str] | None = None
    others: bool | None = None

    @property
    def polarity(self) -> str | None:
        """Gold review polarity: the polarity of GENERAL.

        Returns:
            One of labels.POLARITIES, or None if the review has no GENERAL
            label (about 38% of reviews) or its labels are hidden. Reviews
            with None are left out of the review polarity score.
        """
        if self.aspects is None:
            return None
        return self.aspects.get(GENERAL)

    def hide_labels(self, keep_star: bool = False) -> Review:
        """Return a copy that a method may see.

        Args:
            keep_star: Keep `n_star`. Only the star-rating baseline should
                see it; the input of every other method is the text alone.

        Returns:
            A new Review with `aspects` and `others` set to None, and `n_star`
            set to None unless keep_star is True. The original is unchanged.
        """
        return dataclasses.replace(
            self,
            aspects=None,
            others=None,
            n_star=self.n_star if keep_star else None,
        )


def data_dir() -> Path:
    """Return the directory that holds Train.csv, Dev.csv and Test.csv.

    Returns:
        The value of PHONE_ASPECT_SA_DATA_DIR if it is set, otherwise
        data/raw/ in the repository.
    """
    return Path(os.environ.get(DATA_DIR_ENV, _DEFAULT_DATA_DIR))


def load_split(split: str, directory: str | Path | None = None) -> list[Review]:
    """Load one official split with its labels.

    Args:
        split: "train", "dev" or "test".
        directory: Where the CSV files are. Defaults to `data_dir()`.

    Returns:
        One Review per row, in file order, with labels and star rating.
        Sizes: train 7,786, dev 1,112, test 2,224.

    Raises:
        ValueError: The split name is unknown, or the file lacks a column, has
            duplicate indices, empty comments or labels, or star ratings
            outside 1 to 5.
        FileNotFoundError: The file is not in the directory.
        labels.LabelError: A label string cannot be parsed.

    Example:
        >>> reviews = load_split("dev")
        >>> reviews[0].id, len(reviews)
        ('dev-00000', 1112)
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


def train_subset(reviews: Sequence[Review], fraction: float, seed: int = SUBSET_SEED) -> list[Review]:
    """Take a stratified fraction of the training reviews, for learning curves.

    How it works:
        1. Group the reviews by their GENERAL polarity. Reviews without a
           GENERAL label form a group of their own.
        2. Shuffle each group into a fixed order that depends on `seed` only.
        3. Keep the first `fraction` of each group, so every subset has about
           the same polarity mix as the full split.

    Since the order in step 2 is the same for every `fraction`, a larger
    subset only adds reviews to a smaller one: the 10% subset contains the
    whole 1% subset, the 25% subset contains the 10% subset, and so on. A
    learning curve then measures the effect of more data, not of a different
    sample.

    This is for the training split only. The runner always passes the whole
    dev split to `fit` and scores on the whole dev or test split, so every
    point of a learning curve is scored on the same reviews.

    Args:
        reviews: Labelled training reviews, as from `load_split("train")`.
        fraction: Share of reviews to keep, in (0, 1]. Each group keeps at
            least one review.
        seed: Shuffle seed. Keep the default so that every method uses the
            same subsets, whatever its own seed.

    Returns:
        The kept reviews, in their original order. All of them when fraction
        is 1.

    Raises:
        ValueError: fraction is not in (0, 1].

    Example:
        >>> train = load_split("train")
        >>> len(train_subset(train, 0.1))
        779
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], not {fraction}")
    if fraction == 1:
        return list(reviews)

    groups = defaultdict(list)
    for i, review in enumerate(reviews):
        groups[review.polarity].append(i)

    # RandomState, unlike default_rng, gives the same stream in every NumPy version.
    rng = np.random.RandomState(seed)
    kept = []
    for key in sorted(groups, key=str):
        members = groups[key]
        order = rng.permutation(len(members))
        size = max(1, round(len(members) * fraction))
        kept.extend(members[j] for j in order[:size])
    return [reviews[i] for i in sorted(kept)]
