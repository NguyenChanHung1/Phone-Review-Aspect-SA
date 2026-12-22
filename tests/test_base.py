import numpy as np
import pytest

from phone_aspect_sa.base import BaseMethod, available_methods, get_method
from phone_aspect_sa.data import Review
from phone_aspect_sa.labels import ASPECTS
from phone_aspect_sa.predictions import Prediction, PredictionError


class Constant(BaseMethod):
    name = "test-constant"

    def __init__(self, seed: int = 0, polarity: str = "positive", lower: bool = False):
        super().__init__(seed)
        self.polarity = polarity
        self.lower = lower

    def preprocess(self, text):
        return text.lower() if self.lower else text

    def predict(self, reviews):
        return [Prediction(r.id, self.polarity) for r in reviews]


class Intermediate(BaseMethod):
    """No name: not registered."""

    def predict(self, reviews):
        return []


def test_registry():
    assert get_method("test-constant") is Constant
    assert "test-constant" in available_methods()
    assert Intermediate not in [get_method(n) for n in available_methods()]
    with pytest.raises(KeyError, match="test-constant"):
        get_method("no-such-method")


def test_duplicate_name_rejected():
    with pytest.raises(ValueError, match="test-constant"):

        class Clash(BaseMethod):
            name = "test-constant"

            def predict(self, reviews):
                return []


def test_predict_is_required():
    class NoPredict(BaseMethod):
        pass

    with pytest.raises(TypeError):
        NoPredict()


def test_config_and_defaults():
    method = Constant(seed=3, polarity="neutral")
    assert method.get_config() == {"seed": 3, "polarity": "neutral", "lower": False}
    assert repr(method) == "Constant(seed=3, polarity='neutral', lower=False)"
    reviews = [Review(id="a", text="Pin Trâu")]
    assert method.fit(reviews) is method
    assert method.texts(reviews) == ["Pin Trâu"]
    assert Constant(lower=True).texts(reviews) == ["pin trâu"]


def test_config_needs_attributes():
    class Forgetful(BaseMethod):
        def __init__(self, seed: int = 0, C: float = 1.0):
            super().__init__(seed)

        def predict(self, reviews):
            return []

    with pytest.raises(AttributeError, match="C"):
        Forgetful().get_config()


class Returns(BaseMethod):
    """Unregistered: predict returns whatever it was given."""

    def __init__(self, seed: int = 0, output=None):
        super().__init__(seed)
        self.output = output

    def predict(self, reviews):
        return self.output


TWO = [Review(id="a", text="x"), Review(id="b", text="y")]


def test_predictions_passes_labels_through():
    labels = [Prediction("a", "positive"), Prediction("b", "negative")]
    assert Returns(output=labels).predictions(TWO) == labels
    assert Returns(output=tuple(labels)).predictions(TWO) == labels


def test_predictions_converts_probabilities():
    aspects = np.tile([0.9, 0.05, 0.03, 0.02], (2, len(ASPECTS), 1))
    aspects[1, ASPECTS.index("BATTERY")] = [0.1, 0.8, 0.05, 0.05]
    output = {
        "polarity": [[0.1, 0.2, 0.7], [0.6, 0.3, 0.1]],
        "polarity_labels": ["negative", "neutral", "positive"],
        "aspects": aspects,
    }
    preds = Returns(output=output).predictions(TWO)
    assert [p.polarity for p in preds] == ["positive", "negative"]
    assert [dict(p.aspects) for p in preds] == [{}, {"BATTERY": "positive"}]
    assert preds[1].aspect_scores["BATTERY"] == pytest.approx(0.9)
    assert preds[0].polarity_scores["positive"] == pytest.approx(0.7)


@pytest.mark.parametrize(
    "output, message",
    [
        ({"polarity": [[1, 0, 0]] * 2}, "missing keys"),
        ({"polarity": [[1, 0, 0]] * 2, "polarity_labels": ["positive", "neutral", "negative"], "extra": 1}, "unknown keys"),
        ({"polarity": [[3.0, -1, 0]] * 2, "polarity_labels": ["positive", "neutral", "negative"]}, "logits"),
        (None, "not NoneType"),
        ("positive", "not str"),
    ],
)
def test_predictions_rejects(output, message):
    with pytest.raises(PredictionError, match=message):
        Returns(output=output).predictions(TWO)
