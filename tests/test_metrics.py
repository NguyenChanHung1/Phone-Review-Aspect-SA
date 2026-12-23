from collections import Counter

import numpy as np
import pytest

from phone_aspect_sa.data import Review, data_dir, load_split
from phone_aspect_sa.labels import ASPECTS, POLARITIES
from phone_aspect_sa.metrics import BOOTSTRAP_METRICS, PAIR_LABELS, format_summary, paired_bootstrap, pr_auc, score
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
        "polarity_pr_auc": None,
        "aspect_pr_auc": None,
    }
    assert result["pr_auc"] is None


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
    h = score(test_split, preds)["headline"]
    assert h.pop("polarity_pr_auc") is None and h.pop("aspect_pr_auc") is None
    assert all(v == pytest.approx(1.0) for v in h.values())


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


def pr_auc_reviews():
    return [
        Review("r1", "", aspects={"GENERAL": "positive", "BATTERY": "positive"}),
        Review("r2", "", aspects={"CAMERA": "negative"}),  # no GENERAL: left out of polarity
        Review("r3", "", aspects={"GENERAL": "neutral"}),
        Review("r4", "", aspects={"GENERAL": "negative", "BATTERY": "negative"}),
    ]


def test_pr_auc_polarity_hand_computed():
    proba = [
        [0.5, 0.3, 0.2],  # r1, gold positive: ranked last of 3 for positive
        [0.9, 0.0, 0.1],  # r2, ignored
        [0.8, 0.1, 0.1],  # r3, gold neutral
        [0.6, 0.0, 0.4],  # r4, gold negative
    ]
    result = pr_auc(pr_auc_reviews(), polarity_proba=proba)
    assert result["aspect_detection"] is None
    pol = result["polarity"]
    assert pol["n"] == 3
    # Average precision = precision at the rank of the single gold example.
    # positive: r1 (0.5) is ranked 3rd after r3 (0.8) and r4 (0.6) -> 1/3.
    # neutral: r3 (0.1) is ranked 2nd after r1 (0.3) -> 1/2.
    # negative: r4 (0.4) is ranked 1st -> 1.
    assert pol["per_class"] == pytest.approx({"positive": 1 / 3, "neutral": 1 / 2, "negative": 1.0})
    assert pol["macro_pr_auc"] == pytest.approx((1 / 3 + 1 / 2 + 1) / 3)


def test_pr_auc_aspects():
    reviews = pr_auc_reviews()
    y = np.array([[a in r.aspects for a in ASPECTS] for r in reviews], dtype=float)
    result = pr_auc(reviews, aspect_proba=y)
    per_aspect = result["aspect_detection"]["per_aspect"]
    # Aspects with a gold example are ranked perfectly; the others have no gold example.
    assert {a for a, v in per_aspect.items() if v is not None} == {"BATTERY", "CAMERA", "GENERAL"}
    assert all(v == 1.0 for v in per_aspect.values() if v is not None)
    assert result["aspect_detection"]["macro_pr_auc"] == 1.0

    # A constant score ranks at random: average precision equals the share of gold examples.
    flat = pr_auc(reviews, aspect_proba=np.full((4, len(ASPECTS)), 0.5))["aspect_detection"]["per_aspect"]
    assert flat["GENERAL"] == pytest.approx(3 / 4) and flat["BATTERY"] == pytest.approx(2 / 4)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"polarity_proba": np.zeros((4, 2))},
        {"aspect_proba": np.zeros((3, 10))},
        {"aspect_proba": np.full((4, 10), np.nan)},
        {"polarity_proba": [["a", "b", "c"]] * 4},
    ],
)
def test_pr_auc_rejects_bad_arrays(kwargs):
    with pytest.raises(ValueError):
        pr_auc(pr_auc_reviews(), **kwargs)


def test_pr_auc_needs_gold_labels():
    with pytest.raises(ValueError):
        pr_auc([Review("r1", "")], polarity_proba=[[1, 0, 0]])


def test_score_computes_pr_auc_from_prediction_scores():
    reviews = pr_auc_reviews()
    pol = np.array([[0.5, 0.3, 0.2], [0.9, 0.0, 0.1], [0.8, 0.1, 0.1], [0.6, 0.0, 0.4]])
    asp = np.array([[a in r.aspects for a in ASPECTS] for r in reviews], dtype=float)
    preds = [
        Prediction(
            r.id,
            POLARITIES[int(pol[i].argmax())],
            {},
            dict(zip(POLARITIES, pol[i])),
            dict(zip(ASPECTS, asp[i])),
        )
        for i, r in enumerate(reviews)
    ]
    result = score(reviews, preds)
    assert result["pr_auc"] == pr_auc(reviews, polarity_proba=pol, aspect_proba=asp)
    assert result["headline"]["polarity_pr_auc"] == pytest.approx((1 / 3 + 1 / 2 + 1) / 3)
    assert result["headline"]["aspect_pr_auc"] == 1.0
    assert "Macro PR-AUC" in format_summary(result)
    assert "Macro PR-AUC" not in format_summary(score(reviews, constant(reviews, "positive")))


def random_reviews(n, seed):
    """n labelled reviews and two random sets of predictions for them."""
    rng = np.random.default_rng(seed)

    def aspects():
        chosen = rng.choice(ASPECTS, size=rng.integers(0, 4), replace=False)
        return {a: str(rng.choice(POLARITIES)) for a in chosen}

    gold = []
    for i in range(n):
        labels = aspects()
        if rng.random() < 0.6:
            labels["GENERAL"] = str(rng.choice(POLARITIES))
        gold.append(Review(f"dev-{i:05d}", "x", aspects=labels))
    preds = [
        [Prediction(r.id, str(rng.choice(POLARITIES)), aspects()) for r in gold] for _ in range(2)
    ]
    return gold, preds[0], preds[1]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bootstrap_full_set_matches_score(seed):
    gold, a, b = random_reviews(80, seed)
    result = paired_bootstrap(gold, a, b, n_resamples=50)
    assert set(result) == set(BOOTSTRAP_METRICS)
    for preds, side in ((a, "a"), (b, "b")):
        headline = score(gold, preds)["headline"]
        for name in BOOTSTRAP_METRICS:
            assert result[name][side] == pytest.approx(headline[name], abs=1e-12)
    for r in result.values():
        assert r["diff"] == pytest.approx(r["b"] - r["a"])
        assert r["ci95"][0] <= r["ci95"][1] and 0 <= r["p"] <= 1


def test_bootstrap_same_predictions():
    gold, a, _ = random_reviews(50, 0)
    for r in paired_bootstrap(gold, a, a, n_resamples=50).values():
        assert r["diff"] == 0 and r["ci95"] == [0, 0] and r["p"] == 1


def test_bootstrap_detects_a_clear_gain():
    gold, a, _ = random_reviews(200, 0)
    perfect = [Prediction(r.id, r.polarity or "positive", dict(r.aspects)) for r in gold]
    result = paired_bootstrap(gold, a, perfect, n_resamples=200)
    for r in result.values():
        assert r["diff"] > 0 and r["ci95"][0] > 0 and r["p"] == 0


def test_bootstrap_is_seeded():
    gold, a, b = random_reviews(60, 0)
    assert paired_bootstrap(gold, a, b, n_resamples=30, seed=1) == paired_bootstrap(gold, a, b, n_resamples=30, seed=1)
    assert paired_bootstrap(gold, a, b, n_resamples=30, seed=1) != paired_bootstrap(gold, a, b, n_resamples=30, seed=2)


def test_bootstrap_polarity_only():
    gold, a, _ = random_reviews(40, 0)
    polarity_only = [Prediction(p.id, p.polarity) for p in a]
    result = paired_bootstrap(gold, a, polarity_only, n_resamples=20)
    assert set(result) == {"polarity_macro_f1", "polarity_accuracy"}


def test_bootstrap_checks_inputs():
    gold, a, b = random_reviews(10, 0)
    with pytest.raises(PredictionError):
        paired_bootstrap(gold, a[:-1], b)
    with pytest.raises(ValueError):
        paired_bootstrap([r.hide_labels() for r in gold], a, b)
