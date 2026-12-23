"""Base class of every method, and the registry that finds methods by name.

To add a method, put a module in src/phone_aspect_sa/methods/ with a subclass
of BaseMethod. Give it a unique `name`, take its hyperparameters as keyword
arguments of `__init__` stored under the same attribute names (as in
scikit-learn), and implement `predict`, plus `fit` if it learns anything:

    class TfidfLogReg(BaseMethod):
        name = "tfidf-logreg"

        def __init__(self, seed: int = 0, C: float = 1.0):
            super().__init__(seed)
            self.C = C

        def fit(self, train, dev=None):
            texts = self.texts(train)
            ...  # train on texts and the labels in train
            return self

        def predict(self, reviews):
            X = self.vectorizer_.transform(self.texts(reviews))
            return {
                "polarity": self.polarity_clf_.predict_proba(X),
                "polarity_labels": self.polarity_clf_.classes_,
                "aspects": ...,  # (n, 10, 4) probabilities, optional
            }

`predict` returns either a list of Prediction (labels only) or, as above, a
dict of probability arrays; see `BaseMethod.predict`. The runner then finds
the method by name: scripts/run.py --method tfidf-logreg.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import ClassVar

from .data import Review
from .predictions import Prediction, PredictionError, to_predictions
from .preprocess import normalize

_REGISTRY: dict[str, type[BaseMethod]] = {}
_PROBABILITY_KEYS = {"polarity", "polarity_labels", "aspects", "aspect_threshold"}


class BaseMethod(ABC):
    """A method that predicts review polarity, and optionally aspect sentiment.

    Subclasses set the class attributes below and override `predict`, and
    `fit` and `preprocess` when needed. The runner calls `fit(train, dev)`
    once, then `predictions(reviews)` on the split being scored, which calls
    `predict` and turns its output into Prediction objects.

    Class attributes:
        name: Unique name used on the command line and in result paths, e.g.
            "tfidf-logreg". A subclass without a name is not registered, which
            lets you write intermediate base classes.
        uses_star: Whether the method may read the star rating. Only the
            star-rating baseline sets this; for every other method the runner
            removes `n_star` from all reviews it passes in.
        polarity_source: One short sentence on how the method produces the
            review polarity, e.g. "separate 3-class classifier" or "its own
            GENERAL prediction, else positive". Recorded with each result.

    Attributes:
        seed: Random seed. The runner also seeds Python, NumPy and, if
            installed, PyTorch before calling `fit`.
    """

    name: ClassVar[str]
    uses_star: ClassVar[bool] = False
    polarity_source: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        name = cls.__dict__.get("name")
        if name is None:
            return
        if not isinstance(name, str) or not name:
            raise TypeError(f"{cls.__qualname__}.name must be a non-empty string")
        if name in _REGISTRY and _REGISTRY[name] is not cls:
            raise ValueError(f"method name {name!r} is used by both {_REGISTRY[name].__qualname__} and {cls.__qualname__}")
        _REGISTRY[name] = cls

    def __init__(self, seed: int = 0) -> None:
        """Store the seed.

        Subclasses take their hyperparameters as keyword arguments, call
        `super().__init__(seed)`, and store each one in an attribute of the
        same name, so `get_config` can record them. Do not load data or large
        models here; do that in `fit`.

        Args:
            seed: Random seed for this run.
        """
        self.seed = seed

    def preprocess(self, text: str) -> str:
        """Turn one raw review text into the input the method works on.

        The default applies the shared `preprocess.normalize`: NFC, lowercase,
        emoji as separate tokens, common abbreviations expanded. Override it
        to change the input, e.g. `return text` for a model with its own
        tokenizer, or word segmentation for PhoBERT.

        Args:
            text: The review text as in the file.

        Returns:
            The text the method should use.
        """
        return normalize(text)

    def texts(self, reviews: Sequence[Review]) -> list[str]:
        """Apply `preprocess` to the text of each review.

        Args:
            reviews: Reviews, labelled or not.

        Returns:
            The preprocessed texts, in the same order.
        """
        return [self.preprocess(r.text) for r in reviews]

    def fit(self, train: Sequence[Review], dev: Sequence[Review] | None = None) -> BaseMethod:
        """Learn from the training split.

        The default learns nothing, which suits methods such as zero-shot
        prompting.

        Args:
            train: Labelled training reviews. `n_star` is None unless
                `uses_star` is True.
            dev: Labelled dev reviews, for early stopping or choosing a
                threshold only, never as extra training data. The runner
                always passes it, so a model trains the same way whether the
                dev or the test split is scored. None when called directly
                without one.

        Returns:
            self, so that `method.fit(train).predict(reviews)` works.
        """
        return self

    @abstractmethod
    def predict(self, reviews: Sequence[Review]) -> list[Prediction] | Mapping:
        """Predict every review.

        Args:
            reviews: Reviews with labels hidden: only `id` and `text` are set,
                plus `n_star` if `uses_star` is True.

        Returns:
            One of two forms, for the reviews in the same order:

            - Labels: a list with exactly one Prediction per review. Each has
              a `polarity`; `aspects` is set for all of them or for none (see
              predictions.Prediction). For methods without probabilities.
            - Probabilities: a dict with the keys below, turned into
              Prediction objects by `predictions.to_predictions`, which also
              enables PR-AUC. Rows must follow the order of `reviews`.

                - "polarity" (required): array (n, 3) of class probabilities.
                - "polarity_labels" (required): the polarity of each column,
                  e.g. `clf.classes_`; see `to_predictions`.
                - "aspects" (optional): array (n, 10, 4) of probabilities,
                  aspects in ASPECTS order, states in ASPECT_STATES order.
                - "aspect_threshold" (optional): threshold on 1 - P(none).
        """

    def predictions(self, reviews: Sequence[Review]) -> list[Prediction]:
        """Call `predict` and return its output as Prediction objects.

        Do not override this. The runner calls it instead of `predict`; call
        it yourself when you need Prediction objects, e.g. to score dev with
        `metrics.score` in `fit`.

        Args:
            reviews: Reviews to predict, as for `predict`.

        Returns:
            A list of Prediction, one per review, in order. With the
            probability form of `predict`, each has polarity_scores, and
            aspect_scores when "aspects" is given.

        Raises:
            PredictionError: The dict lacks a required key or has an unknown
                one, its arrays fail the checks of `to_predictions`, or
                `predict` returns neither a list nor a dict.
        """
        output = self.predict(reviews)
        if isinstance(output, Mapping):
            unknown = set(output) - _PROBABILITY_KEYS
            missing = {"polarity", "polarity_labels"} - set(output)
            if unknown or missing:
                raise PredictionError(
                    f"{type(self).__qualname__}.predict returned a dict with missing keys {sorted(missing)} "
                    f"and unknown keys {sorted(unknown)}; expected {sorted(_PROBABILITY_KEYS)}"
                )
            return to_predictions(
                reviews,
                output["polarity"],
                output["polarity_labels"],
                output.get("aspects"),
                output.get("aspect_threshold"),
            )
        if isinstance(output, (str, bytes)) or not isinstance(output, Sequence):
            raise PredictionError(
                f"{type(self).__qualname__}.predict must return a list of Prediction or a dict of "
                f"probabilities, not {type(output).__name__}"
            )
        return list(output)

    def run_info(self) -> dict:
        """Facts about the last fit and predict worth keeping with the result.

        The runner saves them under "method_info" in the result file, e.g.
        the number of answers an LLM gave that could not be read, or the epoch
        early stopping chose. Facts only: hyperparameters belong in the
        config. The default has none.

        Returns:
            A dict of JSON values.
        """
        return {}

    def get_config(self) -> dict:
        """Return the hyperparameters, read from the `__init__` arguments.

        Returns:
            {argument name: current attribute value} for each keyword argument
            of the subclass's `__init__`, including "seed".

        Raises:
            AttributeError: An `__init__` argument is not stored under its own
                name.
        """
        params = inspect.signature(type(self).__init__).parameters.values()
        names = [p.name for p in params if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
        missing = [n for n in names if not hasattr(self, n)]
        if missing:
            raise AttributeError(f"{type(self).__qualname__} does not store __init__ arguments {missing} as attributes")
        return {n: getattr(self, n) for n in names}

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_config().items())
        return f"{type(self).__name__}({args})"


def get_method(name: str) -> type[BaseMethod]:
    """Find a registered method class by name.

    Args:
        name: The class's `name` attribute.

    Returns:
        The class.

    Raises:
        KeyError: No registered method has that name. The message lists the
            available names.
    """
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown method {name!r}; available: {sorted(_REGISTRY) or 'none'}") from None


def available_methods() -> list[str]:
    """Return the names of all registered methods, sorted."""
    return sorted(_REGISTRY)
