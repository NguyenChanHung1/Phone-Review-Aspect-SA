from collections import Counter

import pytest

from phone_aspect_sa.data import Review, data_dir, load_split
from phone_aspect_sa.labels import ASPECTS, POLARITIES
from phone_aspect_sa.metrics import PAIR_LABELS, score
from phone_aspect_sa.predictions import Prediction, PredictionError

needs_data = pytest.mark.skipif(
    not (data_dir() / "Test.csv").is_file(),
    reason="data/raw/ is empty; run scripts/download_data.py",
)


def test_pair_labels():
    assert len(PAIR_LABELS) == 30
    assert PAIR_LABELS[:3] == ("SCREEN#positive", "SCREEN#neutral", "SCREEN#negative")


def test_hand_computed_example():
    gold = [
        Review(id="r1", text="", aspects={"CAMERA": "negative", "GENERAL": "positive"}),
        Review(id="r2", text="", aspects={"BATTERY": "positive"}),
        Review(id="r3", text="", aspects={"CAMERA": "positive", "GENERAL": "negative"}),
    ]
    preds = [
        Prediction(id="r1", polarity="positive", aspects={"CAMERA": "negative"}),
        Prediction(id="r2", polarity="negative", aspects={"BATTERY": "positive", "PRICE": "negative"}),
        Prediction(id="r3", polarity="positive", aspects={"CAMERA": "negative", "GENERAL": "negative"}),
    ]
    result = score(gold, preds)

    # Review polarity: only r1 and r3 have GENERAL; r1 right, r3 wrong.
    polarity = result["polarity"]
    assert polarity["n"] == 2
    assert polarity["accuracy"] == pytest.approx(0.5)
    assert polarity["per_class"]["positive"]["f1"] == pytest.approx(2 / 3)
    assert polarity["macro_f1"] == pytest.approx((2 / 3 + 0 + 0) / 3)
    assert polarity["confusion"]["matrix"] == [[1, 0, 0], [0, 0, 0], [1, 0, 0]]

    # Aspect detection: CAMERA 1, BATTERY 1, GENERAL 2/3, PRICE 0, six others 0.
    assert result["aspect_detection"]["macro_f1"] == pytest.approx((1 + 1 + 2 / 3) / 10)
    assert result["aspect_detection"]["per_aspect"]["PRICE"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}

    # Pairs: CAMERA#negative 2/3, GENERAL#negative 1, BATTERY#positive 1, the rest 0.
    # Micro: tp 3, fp 2, fn 2, so F1 = 6 / 10.
    pairs = result["aspect_polarity"]
    assert pairs["macro_f1"] == pytest.approx((2 / 3 + 1 + 1) / 30)
    assert pairs["micro_f1"] == pytest.approx(0.6)
    assert pairs["per_label"]["CAMERA#negative"]["support"] == 1

    assert result["headline"] == {
        "polarity_macro_f1": polarity["macro_f1"],
        "polarity_accuracy": 0.5,
        "aspect_macro_f1": result["aspect_detection"]["macro_f1"],
        "pair_macro_f1": pairs["macro_f1"],
        "pair_micro_f1": pairs["micro_f1"],
    }


def test_order_does_not_matter():
    gold = [Review(id=f"r{i}", text="", aspects={"GENERAL": p}) for i, p in enumerate(POLARITIES)]
    preds = [Prediction(id=r.id, polarity=r.polarity, aspects=dict(r.aspects)) for r in gold]
    assert score(gold, preds) == score(gold, list(reversed(preds)))


def test_polarity_only_predictions():
    gold = [Review(id="r1", text="", aspects={"GENERAL": "neutral"})]
    result = score(gold, [Prediction(id="r1", polarity="neutral")])
    assert result["aspect_detection"] is None and result["aspect_polarity"] is None
    assert result["headline"]["aspect_macro_f1"] is None
    assert result["polarity"]["accuracy"] == 1.0


def test_rejects_unlabelled_gold_and_mismatched_predictions():
    review = Review(id="r1", text="", aspects={"GENERAL": "neutral"})
    with pytest.raises(ValueError):
        score([review.hide_labels()], [Prediction(id="r1", polarity="neutral")])
    with pytest.raises(PredictionError):
        score([review], [Prediction(id="r2", polarity="neutral")])


# Deterministic baselines on the official test split. Any change in these numbers
# means the loader or the metrics changed.


@pytest.fixture(scope="module")
def test_split():
    return load_split("test")


def constant(reviews, polarity, aspects=None):
    return [Prediction(id=r.id, polarity=polarity, aspects=aspects) for r in reviews]


@needs_data
def test_gold_as_prediction_is_perfect(test_split):
    preds = [Prediction(id=r.id, polarity=r.polarity or "positive", aspects=dict(r.aspects)) for r in test_split]
    assert all(v == pytest.approx(1.0) for v in score(test_split, preds)["headline"].values())


@needs_data
def test_majority_polarity(test_split):
    h = score(test_split, constant(test_split, "positive"))["headline"]
    assert h["polarity_macro_f1"] == pytest.approx(0.281, abs=5e-4)
    assert h["polarity_accuracy"] == pytest.approx(0.727, abs=5e-4)


@needs_data
def test_star_rule(test_split):
    def rule(n_star):
        return "negative" if n_star <= 2 else "neutral" if n_star == 3 else "positive"

    preds = [Prediction(id=r.id, polarity=rule(r.n_star)) for r in test_split]
    h = score(test_split, preds)["headline"]
    assert h["polarity_macro_f1"] == pytest.approx(0.647, abs=5e-4)
    assert h["polarity_accuracy"] == pytest.approx(0.850, abs=5e-4)


@needs_data
def test_two_step_majority_aspects(test_split):
    # On train, GENERAL and PERFORMANCE are the only aspects mentioned in over
    # half of the reviews, and positive is the most common polarity of both.
    train = load_split("train")
    mentioned = {a for a in ASPECTS if sum(a in r.aspects for r in train) > len(train) / 2}
    assert mentioned == {"GENERAL", "PERFORMANCE"}
    aspects = {a: Counter(r.aspects[a] for r in train if a in r.aspects).most_common(1)[0][0] for a in mentioned}
    assert aspects == {"GENERAL": "positive", "PERFORMANCE": "positive"}

    h = score(test_split, constant(test_split, "positive", aspects))["headline"]
    assert h["aspect_macro_f1"] == pytest.approx(0.146, abs=5e-4)
    assert h["pair_macro_f1"] == pytest.approx(0.035, abs=5e-4)
    assert h["pair_micro_f1"] == pytest.approx(0.288, abs=5e-4)
