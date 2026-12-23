"""Turn review texts into TF-IDF vectors."""

from __future__ import annotations

import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


def normalize(text: str) -> str:
    """Compose accents (NFC) and lowercase.

    About 3% of the reviews store accents as separate characters. Without NFC
    their words would not match the same words in other reviews.
    """
    return unicodedata.normalize("NFC", text).lower()


def make_features(ngram_max: int, min_df: int, char_ngrams: bool) -> FeatureUnion:
    """Build the unfitted TF-IDF vectorizer. It expects normalised texts.

    Args:
        ngram_max: Longest word n-gram.
        min_df: Drop n-grams found in fewer training reviews than this.
        char_ngrams: Add character n-grams of length 2 to 5 within words.

    Returns:
        A FeatureUnion with a "word" part and, if asked for, a "char" part.
    """
    # The default token pattern drops one-letter words, which would lose "k",
    # a common way to write "không" (not).
    word = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, ngram_max),
        min_df=min_df,
        sublinear_tf=True,
    )
    parts = [("word", word)]
    if char_ngrams:
        char = TfidfVectorizer(
            lowercase=False, analyzer="char_wb", ngram_range=(2, 5), min_df=min_df, sublinear_tf=True
        )
        parts.append(("char", char))
    return FeatureUnion(parts)
