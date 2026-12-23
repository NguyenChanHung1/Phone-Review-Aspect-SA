import unicodedata

import pytest

from phone_aspect_sa.data import Review
from phone_aspect_sa.methods.tfidf_logreg import TfidfLogReg
from phone_aspect_sa.runner import run

TRAIN = [
    Review("a", "pin trâu", aspects={"BATTERY": "positive", "GENERAL": "positive"}),
    Review("b", "pin tệ", aspects={"BATTERY": "negative", "GENERAL": "negative"}),
    Review("c", "camera đẹp", aspects={"CAMERA": "positive", "GENERAL": "positive"}),
    Review("d", "camera tệ", aspects={"CAMERA": "negative", "GENERAL": "negative"}),
    Review("e", "giao hàng hôm qua", aspects={}),
] * 3


def unlabelled(*texts):
    return [Review(f"x{i}", text) for i, text in enumerate(texts)]


@pytest.fixture(scope="module")
def fitted():
    return TfidfLogReg(C=100).fit(TRAIN)


def test_learns_polarity_and_aspects(fitted):
    trau, te, none = fitted.predictions(unlabelled("pin trâu", "camera tệ", "giao hàng hôm qua"))
    assert trau.polarity == "positive" and trau.aspects["BATTERY"] == "positive" and "CAMERA" not in trau.aspects
    assert te.polarity == "negative" and te.aspects["CAMERA"] == "negative" and "BATTERY" not in te.aspects
    assert none.aspects == {}


def test_aspect_missing_from_train_is_never_predicted(fitted):
    assert all("STORAGE" not in p.aspects for p in fitted.predictions(unlabelled("pin trâu", "bộ nhớ")))


def test_text_with_only_unknown_words(fitted):
    assert len(fitted.predictions(unlabelled("xyz", "!!!"))) == 2


def test_accents_and_case_do_not_matter(fitted):
    decomposed = unicodedata.normalize("NFD", "PIN TRÂU")
    assert decomposed != "PIN TRÂU"
    assert fitted.texts(unlabelled(decomposed)) == ["pin trâu"]


def test_one_letter_words_are_kept():
    method = TfidfLogReg(min_df=1).fit([*TRAIN, Review("f", "k tốt", aspects={"GENERAL": "negative"})])
    assert {"word__k", "word__k tốt"} <= set(method.features_.get_feature_names_out())


@pytest.mark.parametrize("char_ngrams", [False, True])
def test_runs_by_name(tiny_data, tmp_path, char_ngrams):
    config = {"min_df": 1, "char_ngrams": char_ngrams}
    kwargs = {"config": config, "outputs_dir": tmp_path / "outputs", "results_dir": tmp_path / "results"}
    result = run("tfidf-logreg", **kwargs)
    assert result["uses_star"] is False
    assert result["scores"]["aspect_polarity"] is not None
    assert result["scores"]["headline"]["aspect_pr_auc"] is not None
    assert run("tfidf-logreg", **kwargs)["scores"] == result["scores"]
