import pytest

from phone_aspect_sa.data import data_dir, load_split
from phone_aspect_sa.methods.majority import Majority
from phone_aspect_sa.runner import run

needs_data = pytest.mark.skipif(
    not (data_dir() / "Test.csv").is_file(),
    reason="dataset not downloaded; run scripts/download_data.py",
)


def test_tiny_data(tiny_data):
    method = Majority().fit(load_split("train"))
    # GENERAL is in 3 of 4 reviews; its polarities tie, so the first seen wins.
    assert method.polarity_ == "positive"
    assert method.aspects_ == {"GENERAL": "positive"}

    preds = method.predict(load_split("test"))
    assert len(preds) == 4
    assert all(p.polarity == "positive" and p.aspects == {"GENERAL": "positive"} for p in preds)


def test_needs_general_labels():
    with pytest.raises(ValueError, match="GENERAL"):
        Majority().fit([])


@needs_data
def test_scores_on_test(tmp_path):
    result = run("majority", split="test", final=True, outputs_dir=tmp_path / "out", results_dir=tmp_path / "res")
    h = result["scores"]["headline"]
    assert h["polarity_macro_f1"] == pytest.approx(0.281, abs=5e-4)
    assert h["polarity_accuracy"] == pytest.approx(0.727, abs=5e-4)
    assert h["aspect_macro_f1"] == pytest.approx(0.146, abs=5e-4)
    assert h["pair_macro_f1"] == pytest.approx(0.035, abs=5e-4)
    assert h["pair_micro_f1"] == pytest.approx(0.288, abs=5e-4)
    assert (tmp_path / "res" / "test_log.jsonl").is_file()
