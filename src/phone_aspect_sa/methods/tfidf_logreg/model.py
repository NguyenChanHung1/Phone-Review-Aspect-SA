"""TF-IDF with logistic regression, the classical supervised baseline (M3).

One TF-IDF representation is shared by 11 logistic regressions:

- 1 for the review polarity: 3 classes, trained on the reviews with a GENERAL
  label;
- 10 for the aspects, one each: 4 classes, "not mentioned" and the 3
  polarities, trained on all reviews. One classifier therefore decides both
  whether the aspect is mentioned and with what polarity.

`predict` returns class probabilities, so the runner also scores PR-AUC. The
decisions are the most probable class, the same as `LogisticRegression.predict`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from ...base import BaseMethod
from ...data import Review
from ...labels import ASPECT_STATES, ASPECTS, NONE, POLARITIES
from .features import make_features, normalize


class TfidfLogReg(BaseMethod):
    """TF-IDF features with one logistic regression per decision.

    Args:
        seed: Random seed. The solver is deterministic, so it has no effect on
            the scores.
        C: Inverse regularisation strength; larger fits the training data more.
        ngram_max: Longest word n-gram. 2 adds pairs such as "không tốt".
        min_df: Drop n-grams found in fewer training reviews than this.
        char_ngrams: Add character n-grams of length 2 to 5 within words, which
            can match misspelt and abbreviated words.
        balanced: Weight classes inversely to their frequency, so that rare
            ones such as neutral are not ignored.
    """

    name = "tfidf-logreg"
    polarity_source = "separate 3-class classifier, trained on the reviews with a GENERAL label"

    def __init__(
        self,
        seed: int = 0,
        C: float = 4.0,
        ngram_max: int = 2,
        min_df: int = 2,
        char_ngrams: bool = False,
        balanced: bool = True,
    ) -> None:
        super().__init__(seed)
        self.C = C
        self.ngram_max = ngram_max
        self.min_df = min_df
        self.char_ngrams = char_ngrams
        self.balanced = balanced

    def preprocess(self, text: str) -> str:
        return normalize(text)

    def fit(self, train: Sequence[Review], dev: Sequence[Review] | None = None) -> TfidfLogReg:
        self.features_ = make_features(self.ngram_max, self.min_df, self.char_ngrams)
        X = self.features_.fit_transform(self.texts(train))

        rated = [i for i, r in enumerate(train) if r.polarity is not None]
        self.polarity_model_ = self._fit_one(X[rated], [train[i].polarity for i in rated])
        self.aspect_models_ = {
            aspect: self._fit_one(X, [r.aspects.get(aspect, NONE) for r in train]) for aspect in ASPECTS
        }
        return self

    def predict(self, reviews: Sequence[Review]) -> dict:
        X = self.features_.transform(self.texts(reviews))
        P_asp = np.stack([_proba(self.aspect_models_[a], X, ASPECT_STATES) for a in ASPECTS], axis=1)
        return {
            "polarity": _proba(self.polarity_model_, X, POLARITIES),
            "polarity_labels": POLARITIES,
            "aspects": P_asp,
        }

    def _fit_one(self, X, y: list[str]) -> LogisticRegression | DummyClassifier:
        # A small training subset may hold a single class, e.g. no review that
        # mentions STORAGE. Logistic regression needs two, so predict that one.
        if len(np.unique(y)) == 1:
            return DummyClassifier(strategy="most_frequent").fit(X, y)
        model = LogisticRegression(
            C=self.C,
            class_weight="balanced" if self.balanced else None,
            max_iter=1000,
            random_state=self.seed,
        )
        return model.fit(X, y)


def _proba(model, X, states: Sequence[str]) -> np.ndarray:
    """Class probabilities with one column per state, in the order of `states`.

    `classes_` is alphabetical and may lack a class the training data never
    had, e.g. no neutral review in a small subset; that column stays 0.
    """
    P = np.zeros((X.shape[0], len(states)))
    P[:, [states.index(c) for c in model.classes_]] = model.predict_proba(X)
    return P
