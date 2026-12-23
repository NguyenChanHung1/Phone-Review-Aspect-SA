"""The handoff can be refreshed without loading a model."""

import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("wp2_report")


def test_strict_crossover_and_nonmonotonic_scores(report):
    data = {1: (0.2, 0.2, 0.1), 10: (0.3, 0.5, 0.4), 25: (0.5, 0.4, 0.6),
            50: (0.6, 0.6, 0.5), 100: (0.7, 0.8, 0.7)}
    assert report.crossings(data, (0.3, 0.4, 0.5)) == [25, 10, 25, 100]
    assert report.crossings(data, (0.7, 0.8, 0.7)) == [None] * 4


def test_late_comparisons(report):
    full = {"phobert": (0.9, 0.8, 0.7), "visobert": (0.8, 0.7, 0.6)}
    m5 = {p: tuple(v * p / 100 for v in full["phobert"]) for p in report.LEVELS}
    pending = report.compare("PhoBERT", full, None, None, m5)
    assert all("pending" in answer for answer in pending)
    rq3, rq4 = report.compare("PhoBERT", full, {100: (0.85, 0.6, 0.6)}, (0.3, 0.3, 0.3), m5)
    assert "PhoBERT beat M3 on 3 of 3" in rq3
    assert "ViSoBERT beat M3 on 1 of 3" in rq3
    assert "50% was the first" in rq4


def test_reject_dev_and_duplicate_fraction(report, tmp_path):
    result = {"split": "dev", "scores": {"n_reviews": 2224, "headline": dict.fromkeys(report.KEYS, 0.5)},
              "train_fraction": 1.0, "train_size": 7786, "method": "m3"}
    file = tmp_path / "scores.json"
    file.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="complete"):
        report.read_test(file)
    result["split"] = "test"
    file.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="duplicate"):
        report.curve([file, file])


def test_final_guard(tmp_path, monkeypatch, report):
    train = importlib.import_module("wp2_train")
    monkeypatch.setattr(train, "RESULTS", tmp_path)
    monkeypatch.setattr(train.subprocess, "run", lambda *a, **k: pytest.fail("test scored twice"))
    entry = {"method": "phobert", "train_fraction": 0.1}
    (tmp_path / "test_log.jsonl").write_text(json.dumps(entry))
    with pytest.raises(ValueError, match="already"):
        train.execute("phobert", 10, True)
    test = train.result_path("phobert", 10, "test")
    test.parent.mkdir(parents=True)
    test.write_text("{}")
    train.execute("phobert", 10, True)
