import json
import subprocess

import numpy as np
import pytest

from phone_aspect_sa.base import BaseMethod
from phone_aspect_sa.predictions import Prediction, PredictionError
from phone_aspect_sa import runner
from phone_aspect_sa.runner import SplitLockedError, git_state, make_run_id, run


class Recorder(BaseMethod):
    """Records what the runner passes in, and predicts from a seeded draw."""

    name = "test-recorder"
    polarity_source = "random draw"

    def __init__(self, seed: int = 0, shuffle: bool = False, drop_one: bool = False):
        super().__init__(seed)
        self.shuffle = shuffle
        self.drop_one = drop_one

    def fit(self, train, dev=None):
        self.seen_train, self.seen_dev = list(train), list(dev)
        return self

    def predict(self, reviews):
        self.seen_predict = list(reviews)
        draw = np.random.randint(0, 3, size=len(reviews))
        preds = [Prediction(r.id, ("positive", "neutral", "negative")[d], {}) for r, d in zip(reviews, draw)]
        if self.shuffle:
            preds.reverse()
        return preds[:-1] if self.drop_one else preds


class StarReader(Recorder):
    name = "test-star-reader"
    uses_star = True


class Probabilistic(BaseMethod):
    """Returns probabilities: positive for the first half of the reviews."""

    name = "test-probabilistic"
    polarity_source = "probabilities"

    def predict(self, reviews):
        n = len(reviews)
        polarity = np.array([[0.8, 0.1, 0.1] if i < n / 2 else [0.1, 0.1, 0.8] for i in range(n)])
        aspects = np.tile([0.25, 0.25, 0.25, 0.25], (n, 10, 1))
        return {"polarity": polarity, "polarity_labels": ["positive", "neutral", "negative"], "aspects": aspects}


def run_tiny(tmp_path, method, **kwargs):
    return run(method, outputs_dir=tmp_path / "outputs", results_dir=tmp_path / "results", **kwargs)


def test_labels_and_star_are_hidden(tiny_data, tmp_path):
    method = Recorder()
    run_tiny(tmp_path, method)
    assert all(r.aspects is not None and r.n_star is None for r in method.seen_train + method.seen_dev)
    assert all(r.aspects is None and r.others is None and r.n_star is None for r in method.seen_predict)
    assert [r.text for r in method.seen_predict][0] == "pin trâu, máy đẹp"


def test_star_kept_when_allowed(tiny_data, tmp_path):
    method = StarReader()
    run_tiny(tmp_path, method)
    assert [r.n_star for r in method.seen_predict] == [5, 2, 3, 2]
    assert all(r.n_star is not None for r in method.seen_train)
    assert all(r.aspects is None for r in method.seen_predict)


def test_files_written(tiny_data, tmp_path):
    result = run_tiny(tmp_path, "test-recorder", seed=7, config={"shuffle": False})
    run_dir = f"test-recorder/{result['run_id']}"
    assert result["run_id"] == make_run_id(7, {"shuffle": False, "drop_one": False})
    assert (tmp_path / "outputs" / run_dir / "dev.jsonl").read_text(encoding="utf-8").count("\n") == 4

    saved = json.loads((tmp_path / "results" / run_dir / "dev.json").read_text(encoding="utf-8"))
    assert saved["config"] == {"seed": 7, "shuffle": False, "drop_one": False}
    assert saved["polarity_source"] == "random draw"
    assert saved["scores"]["n_reviews"] == 4
    assert set(saved["git"]) == {"commit", "dirty"}
    assert not (tmp_path / "results" / "test_log.jsonl").exists()


def test_same_seed_same_predictions(tiny_data, tmp_path):
    first = run_tiny(tmp_path / "a", "test-recorder", seed=1)
    second = run_tiny(tmp_path / "b", "test-recorder", seed=1)
    assert first["scores"] == second["scores"]
    read = lambda r, base: (base / "outputs" / "test-recorder" / r["run_id"] / "dev.jsonl").read_text()
    assert read(first, tmp_path / "a") == read(second, tmp_path / "b")


def test_test_split_is_locked(tiny_data, tmp_path):
    with pytest.raises(SplitLockedError):
        run_tiny(tmp_path, "test-recorder", split="test")
    assert not (tmp_path / "results").exists()

    run_tiny(tmp_path, "test-recorder", split="test", final=True)
    run_tiny(tmp_path, "test-recorder", split="test", final=True, seed=1)
    log = (tmp_path / "results" / "test_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log) == 2
    entry = json.loads(log[0])
    assert entry["method"] == "test-recorder" and "polarity_macro_f1" in entry["headline"]


@pytest.mark.parametrize("config", [{"shuffle": True}, {"drop_one": True}])
def test_bad_predictions_rejected(tiny_data, tmp_path, config):
    with pytest.raises(PredictionError):
        run_tiny(tmp_path, "test-recorder", config=config)
    assert not (tmp_path / "results").exists()


def test_unknown_split(tiny_data, tmp_path):
    with pytest.raises(ValueError):
        run_tiny(tmp_path, "test-recorder", split="train")


def test_fraction(tiny_data, tmp_path):
    method = Recorder()
    result = run_tiny(tmp_path, method, fraction=0.5)
    # Each GENERAL group of the tiny train split keeps at least one review.
    assert result["train_fraction"] == 0.5 and result["train_size"] == len(method.seen_train) == 4
    assert len(method.seen_dev) == 4
    assert result["run_id"] == make_run_id(0, {"shuffle": False, "drop_one": False}, 0.5)
    assert "-f0.5-seed0" in result["run_id"]
    assert make_run_id(0, {}) == make_run_id(0, {}, 1.0) and "-f" not in make_run_id(0, {})


def test_bad_fraction(tiny_data, tmp_path):
    with pytest.raises(ValueError):
        run_tiny(tmp_path, "test-recorder", fraction=0)
    assert not (tmp_path / "results").exists()


def test_probabilities_give_pr_auc(tiny_data, tmp_path):
    result = run_tiny(tmp_path, "test-probabilistic")
    h = result["scores"]["headline"]
    assert h["polarity_pr_auc"] is not None and h["aspect_pr_auc"] is not None
    line = json.loads(open(result["predictions_file"], encoding="utf-8").readline())
    assert set(line) == {"id", "polarity", "aspects", "polarity_scores", "aspect_scores"}

    plain = run_tiny(tmp_path, "test-recorder")
    assert plain["scores"]["pr_auc"] is None and plain["scores"]["headline"]["polarity_pr_auc"] is None


def test_dirty_ignores_results(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    (tmp_path / "code.py").write_text("x = 1\n")
    git("add", ".")
    git("commit", "-m", "init")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    assert git_state()["dirty"] is False
    (tmp_path / "results" / "m" / "run").mkdir(parents=True)
    (tmp_path / "results" / "m" / "run" / "dev.json").write_text("{}")
    assert git_state()["dirty"] is False  # an earlier run's result
    (tmp_path / "code.py").write_text("x = 2\n")
    assert git_state()["dirty"] is True


class Informative(BaseMethod):
    name = "test-informative"
    polarity_source = "always positive"

    def predict(self, reviews):
        self.n_ = len(reviews)
        return [Prediction(r.id, "positive") for r in reviews]

    def run_info(self):
        return {"predicted": self.n_}


def test_run_info_is_saved(tiny_data, tmp_path):
    result = run("test-informative", outputs_dir=tmp_path / "o", results_dir=tmp_path / "r")
    assert result["method_info"] == {"predicted": 4}
    saved = json.loads((tmp_path / "r" / "test-informative" / result["run_id"] / "dev.json").read_text())
    assert saved["method_info"] == {"predicted": 4}


def test_run_info_defaults_to_empty(tiny_data, tmp_path):
    result = run("majority", outputs_dir=tmp_path / "o", results_dir=tmp_path / "r")
    assert result["method_info"] == {}
