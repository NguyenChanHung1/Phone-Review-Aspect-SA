import pytest

from phone_aspect_sa.base import BaseMethod, available_methods, get_method
from phone_aspect_sa.data import Review
from phone_aspect_sa.predictions import Prediction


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
