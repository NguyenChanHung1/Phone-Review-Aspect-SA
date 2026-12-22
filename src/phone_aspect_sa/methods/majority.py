"""Majority-class baseline: the same prediction for every review."""

from __future__ import annotations

from collections import Counter

from ..base import BaseMethod
from ..labels import ASPECTS
from ..predictions import Prediction


class Majority(BaseMethod):
    """Predict what is most common in the training split, ignoring the text.

    - Review polarity: the most common GENERAL polarity.
    - Aspects: those mentioned in more than half of the training reviews, each
      with its most common polarity.

    On UIT-ViSFD this is "positive" for every review, with
    {"GENERAL": "positive", "PERFORMANCE": "positive"} as aspects. Use it as
    the floor every other method must beat, and as a template for new methods.
    """

    name = "majority"
    polarity_source = "most common GENERAL polarity in train"

    def fit(self, train, dev=None):
        general = [r.polarity for r in train if r.polarity is not None]
        if not general:
            raise ValueError("no training review has a GENERAL label")
        self.polarity_ = Counter(general).most_common(1)[0][0]

        self.aspects_ = {}
        for aspect in ASPECTS:
            polarities = [r.aspects[aspect] for r in train if aspect in r.aspects]
            if len(polarities) > len(train) / 2:
                self.aspects_[aspect] = Counter(polarities).most_common(1)[0][0]
        return self

    def predict(self, reviews):
        return [Prediction(r.id, self.polarity_, dict(self.aspects_)) for r in reviews]
