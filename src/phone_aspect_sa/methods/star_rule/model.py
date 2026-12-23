"""Star-rating rule: read the review polarity off the star rating.

The only method that sees `n_star`, and the only one that ignores the text. It
is the reference for RQ1: does the text tell more than the stars?
"""

from __future__ import annotations

from collections.abc import Sequence

from ...base import BaseMethod
from ...data import Review
from ...predictions import Prediction


def star_polarity(n_star: int) -> str:
    """Map a star rating to a polarity: 1-2 negative, 3 neutral, 4-5 positive."""
    if n_star <= 2:
        return "negative"
    return "neutral" if n_star == 3 else "positive"


class StarRule(BaseMethod):
    """Fixed rule with nothing to learn or tune.

    It predicts the review polarity only: one rating per review says nothing
    about which aspects the text mentions.
    """

    name = "star-rule"
    uses_star = True
    polarity_source = "star rating: 1-2 negative, 3 neutral, 4-5 positive"

    def predict(self, reviews: Sequence[Review]) -> list[Prediction]:
        return [Prediction(r.id, star_polarity(r.n_star)) for r in reviews]
