"""Turney (2002) PMI semantic orientation baseline (M2, review polarity only).

Computes Pointwise Mutual Information (PMI) semantic orientation strictly from
unlabeled training review texts using the Vietnamese seed words "tốt" (positive)
and "kém" (negative). Neither training labels nor dev/test data are ever read
during vocabulary/orientation estimation.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from ..base import BaseMethod
from ..data import Review
from ..predictions import Prediction

_TOKEN_RE = re.compile(r"[^\W\d_]+(?:_[^\W\d_]+)*", re.UNICODE)


class PMIMethod(BaseMethod):
    """Unsupervised Turney (2002) PMI semantic orientation (M2, T1 only)."""

    name = "pmi"
    uses_star = False
    polarity_source = "Turney (2002) PMI semantic orientation from unlabeled train text"

    def __init__(
        self,
        seed: int = 0,
        pos_seed: str = "tốt",
        neg_seed: str = "kém",
        min_freq: int = 5,
        smoothing: float = 0.01,
        neutral_threshold: float = 0.0,
        window_size: int | None = None,
        use_vi_tokenizer: bool = False,
    ) -> None:
        super().__init__(seed)
        self.pos_seed = pos_seed
        self.neg_seed = neg_seed
        self.min_freq = min_freq
        self.smoothing = smoothing
        self.neutral_threshold = neutral_threshold
        self.window_size = window_size
        self.use_vi_tokenizer = use_vi_tokenizer
        self._so: dict[str, float] = {}

    def preprocess(self, text: str) -> str:
        normalized = super().preprocess(text)
        if self.use_vi_tokenizer:
            from pyvi import ViTokenizer

            return ViTokenizer.tokenize(normalized)
        return normalized

    def _tokenize(self, text: str) -> list[str]:
        return _TOKEN_RE.findall(text.lower())

    def fit(self, train: Sequence[Review], dev: Sequence[Review] | None = None) -> PMIMethod:
        """Estimate word semantic orientation from unlabeled train texts only."""
        del dev  # Unused: PMI is strictly unsupervised on unlabeled train texts.
        pos_seed = self.pos_seed.lower()
        neg_seed = self.neg_seed.lower()

        doc_freq: Counter[str] = Counter()
        co_pos: Counter[str] = Counter()
        co_neg: Counter[str] = Counter()
        hits_pos = 0
        hits_neg = 0

        for text in self.texts(train):
            tokens = self._tokenize(text)
            if not tokens:
                continue

            if self.window_size is None:
                unique_toks = set(tokens)
                for tok in unique_toks:
                    doc_freq[tok] += 1
                has_pos = pos_seed in unique_toks
                has_neg = neg_seed in unique_toks
                if has_pos:
                    hits_pos += 1
                    for tok in unique_toks:
                        if tok != pos_seed:
                            co_pos[tok] += 1
                if has_neg:
                    hits_neg += 1
                    for tok in unique_toks:
                        if tok != neg_seed:
                            co_neg[tok] += 1
            else:
                half = self.window_size
                for i, tok in enumerate(tokens):
                    doc_freq[tok] += 1
                    if tok == pos_seed:
                        hits_pos += 1
                    if tok == neg_seed:
                        hits_neg += 1
                    left = max(0, i - half)
                    right = min(len(tokens), i + half + 1)
                    neighbors = set(tokens[left:right])
                    if pos_seed in neighbors and tok != pos_seed:
                        co_pos[tok] += 1
                    if neg_seed in neighbors and tok != neg_seed:
                        co_neg[tok] += 1

        alpha = self.smoothing
        denom_pos = max(hits_pos, 1) + alpha
        denom_neg = max(hits_neg, 1) + alpha

        so: dict[str, float] = {}
        for tok, freq in doc_freq.items():
            if freq < self.min_freq or tok in (pos_seed, neg_seed):
                continue
            num = (co_pos[tok] + alpha) * denom_neg
            den = (co_neg[tok] + alpha) * denom_pos
            so[tok] = math.log2(num / den)

        so[pos_seed] = 1.0
        so[neg_seed] = -1.0
        self._so = so
        return self

    def score_text(self, text: str) -> float:
        """Return mean semantic orientation of known tokens in text."""
        tokens = self._tokenize(text)
        vals = [self._so[t] for t in tokens if t in self._so]
        if not vals:
            return 0.0
        return sum(vals) / len(vals)

    def predict(self, reviews: Sequence[Review]) -> list[Prediction]:
        preds: list[Prediction] = []
        for review in reviews:
            avg_so = self.score_text(self.preprocess(review.text))
            if avg_so > self.neutral_threshold:
                polarity = "positive"
            elif avg_so < -self.neutral_threshold:
                polarity = "negative"
            else:
                polarity = "neutral"
            preds.append(Prediction(id=review.id, polarity=polarity, aspects=None))
        return preds
