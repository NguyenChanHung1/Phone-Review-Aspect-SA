import json
import re
from collections import Counter
from pathlib import Path

import pytest

from phone_aspect_sa.data import DATA_DIR_ENV, SPLITS, Review, data_dir, load_split, train_subset
from phone_aspect_sa.labels import ASPECTS, POLARITIES

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))

needs_data = pytest.mark.skipif(
    not (data_dir() / "Train.csv").is_file(),
    reason="data/raw/ is empty; run scripts/download_data.py",
)


@pytest.fixture(scope="module")
def splits():
    return {split: load_split(split) for split in SPLITS}


@needs_data
@pytest.mark.parametrize("split", SPLITS)
def test_load_matches_manifest(splits, split):
    reviews, expected = splits[split], MANIFEST["splits"][split]
    assert len(reviews) == expected["rows"]
    assert sum(len(r.aspects) for r in reviews) == expected["pairs"]
    assert sum(r.others for r in reviews) == expected["reviews_with_others"]
    assert dict(Counter(a for r in reviews for a in r.aspects)) == expected["aspect_reviews"]
    assert dict(Counter(r.polarity for r in reviews if r.polarity)) == expected["general_polarity"]
    assert dict(Counter(str(r.n_star) for r in reviews)) == expected["n_star"]


@needs_data
def test_ids_unique_and_formatted(splits):
    ids = [r.id for reviews in splits.values() for r in reviews]
    assert len(ids) == len(set(ids))
    assert all(re.fullmatch(r"(train|dev|test)-\d{5}", i) for i in ids)
    assert splits["test"][0].id == "test-00000"


@needs_data
def test_label_values(splits):
    for reviews in splits.values():
        for r in reviews:
            assert set(r.aspects) <= set(ASPECTS)
            assert set(r.aspects.values()) <= set(POLARITIES)


@needs_data
def test_labels_are_read_only(splits):
    with pytest.raises(TypeError):
        splits["train"][0].aspects["CAMERA"] = "positive"


def test_polarity_and_hide_labels():
    review = Review(id="dev-00001", text="pin trâu", n_star=5, aspects={"BATTERY": "positive", "GENERAL": "positive"}, others=False)
    assert review.polarity == "positive"
    assert Review(id="x", text="t", aspects={"BATTERY": "negative"}).polarity is None

    hidden = review.hide_labels()
    assert (hidden.id, hidden.text) == (review.id, review.text)
    assert hidden.aspects is None and hidden.others is None and hidden.n_star is None
    assert hidden.polarity is None
    assert review.hide_labels(keep_star=True).n_star == 5


def test_unknown_split():
    with pytest.raises(ValueError):
        load_split("validation")


def test_data_dir_override(tmp_path, monkeypatch):
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path))
    assert data_dir() == tmp_path
    with pytest.raises(FileNotFoundError):
        load_split("train")


def test_rejects_bad_file(tmp_path):
    (tmp_path / "Dev.csv").write_text("index,comment,n_star,label\n0,ok,7,{CAMERA#Positive};\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_split("dev", tmp_path)


def synthetic_train():
    """1,000 reviews: 600 positive, 250 negative, 50 neutral, 100 without GENERAL."""
    counts = {"positive": 600, "negative": 250, "neutral": 50, None: 100}
    labels = [{"GENERAL": p} if p else {"CAMERA": "positive"} for p, n in counts.items() for _ in range(n)]
    return [Review(f"train-{i:05d}", "x", 5, aspects, False) for i, aspects in enumerate(labels)]


def test_train_subset_sizes_and_strata():
    train = synthetic_train()
    subset = train_subset(train, 0.1)
    assert Counter(r.polarity for r in subset) == {"positive": 60, "negative": 25, "neutral": 5, None: 10}
    # Every group keeps at least one review.
    assert Counter(r.polarity for r in train_subset(train, 0.001)) == {"positive": 1, "negative": 1, "neutral": 1, None: 1}
    assert train_subset(train, 1.0) == train


def test_train_subset_nested_ordered_deterministic():
    train = synthetic_train()
    position = {r.id: i for i, r in enumerate(train)}
    previous = set()
    for fraction in (0.01, 0.1, 0.25, 0.5):
        subset = train_subset(train, fraction)
        ids = [r.id for r in subset]
        assert ids == sorted(ids, key=position.get)
        assert previous <= set(ids)
        assert subset == train_subset(train, fraction)
        previous = set(ids)
    assert train_subset(train, 0.1, seed=1) != train_subset(train, 0.1)


@pytest.mark.parametrize("fraction", [0, -0.1, 1.5])
def test_train_subset_bad_fraction(fraction):
    with pytest.raises(ValueError):
        train_subset(synthetic_train(), fraction)
