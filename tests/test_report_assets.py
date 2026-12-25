import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_report_assets as assets  # noqa: E402

HEADLINE = {"polarity_macro_f1": 0.7, "polarity_accuracy": 0.9, "aspect_macro_f1": 0.8,
            "pair_macro_f1": 0.5, "pair_micro_f1": 0.6}


def write_result(root, run, split="dev", n_reviews=1112, train_size=7786, **headline):
    path = root / run / f"{split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"split": split, "train_size": train_size,
              "scores": {"n_reviews": n_reviews, "headline": {**HEADLINE, **headline}}}
    path.write_text(json.dumps(record), encoding="utf-8")


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "ROOT", tmp_path)
    return tmp_path


def table(rows, **spec):
    return {"name": "t", "split": "dev", "caption": "Scores & more", "rows": rows, **spec}


def test_best_value_in_bold_and_missing_runs_left_out(root):
    write_result(root, "results/a/1", pair_macro_f1=0.4)
    write_result(root, "results/b/1", pair_macro_f1=0.6, aspect_macro_f1=None)
    warnings = []
    latex, md = assets.build_table(table([
        {"id": "M1", "label": "A", "run": "results/a/1"},
        {"id": "M1", "label": "B", "run": "results/b/1"},
        {"id": "M2", "label": "Not run yet", "run": None},
        {"id": "M3", "label": "Still running", "run": "results/c/1"},
    ], columns=["t2a_f1", "t2b_f1"]), warnings)
    assert r"\textbf{0.600}" in latex and r"\textbf{0.400}" not in latex
    assert "| M1 | B | -- | **0.600** |" in md
    assert "\n     & B & " in latex  # the repeated ID is printed once
    assert "Not run yet" not in latex and "Still running" not in latex
    assert len(warnings) == 2
    assert r"\caption{Scores \& more}" in latex


def test_ties_are_all_bold_and_bold_can_be_off(root):
    write_result(root, "results/a/1")
    write_result(root, "results/b/1")
    rows = [{"label": "A", "run": "results/a/1"}, {"label": "B", "run": "results/b/1"}]
    latex, _ = assets.build_table(table(rows, columns=["t1_f1"]), [])
    assert latex.count(r"\textbf{0.700}") == 2
    latex, _ = assets.build_table(table(rows, columns=["train_size", "t1_f1"], bold_best=False), [])
    assert r"\textbf" not in latex and "7,786" in latex


def test_table_without_any_result_is_not_written(root):
    warnings = []
    assert assets.build_table(table([{"label": "A", "run": None}]), warnings) is None
    assert "not written" in warnings[-1]


def test_result_of_another_split_stops_the_build(root):
    write_result(root, "results/a/1", split="test", n_reviews=2224)
    path = root / "results/a/1/dev.json"
    path.write_text((root / "results/a/1/test.json").read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(assets.AssetError, match="scored on 'test'"):
        assets.build_table(table([{"label": "A", "run": "results/a/1"}]), [])


def test_incomplete_result_stops_the_build(root):
    write_result(root, "results/a/1", n_reviews=4)
    with pytest.raises(assets.AssetError, match="scored 4 reviews"):
        assets.build_table(table([{"label": "A", "run": "results/a/1"}]), [])


def test_comparisons_table(root):
    path = root / "results/compare/x.json"
    path.parent.mkdir(parents=True)
    scores = {"pair_macro_f1": {"a": 0.5, "b": 0.6, "diff": 0.1, "ci95": [0.05, 0.15], "p": 0.0},
              "polarity_macro_f1": {"a": 0.7, "b": 0.69, "diff": -0.01, "ci95": [-0.03, 0.01], "p": 0.4}}
    path.write_text(json.dumps({"split": "test", "resamples": 1000, "scores": scores}), encoding="utf-8")
    spec = {"name": "c", "kind": "comparisons", "split": "test", "caption": "C",
            "rows": [{"label": "A vs B", "file": "results/compare/x.json",
                      "metrics": ["pair_macro_f1", "polarity_macro_f1"]}]}
    latex, md = assets.build_comparisons(spec, [])
    assert "A vs B & T2b macro-F1 & 0.500 & 0.600 & +0.100 & [+0.050, +0.150] & $<$0.001" in latex
    assert "|  | T1 macro-F1 | 0.700 | 0.690 | -0.010 | [-0.030, +0.010] | 0.400 |" in md


def test_tex_escapes_special_characters():
    assert assets.tex("SER&ACC 50% k_1") == r"SER\&ACC 50\% k\_1"


def test_report_spec_is_well_formed():
    spec = json.loads((ROOT / "report" / "assets.json").read_text(encoding="utf-8"))
    names = [t["name"] for t in spec["tables"]] + [f["name"] for f in spec["figures"]]
    assert len(names) == len(set(names))
    for t in spec["tables"]:
        assert t["split"] in assets.SPLIT_SIZES and t["caption"]
        assert set(t.get("columns", [])) <= set(assets.COLUMNS)
    for f in spec["figures"]:
        assert f["kind"] in assets.FIGURES


def test_report_tables_build_from_the_committed_results(tmp_path):
    spec = json.loads((ROOT / "report" / "assets.json").read_text(encoding="utf-8"))
    assets.build(spec, tmp_path, figures=False)
    assert (tmp_path / "tables" / "main_test.tex").is_file()
