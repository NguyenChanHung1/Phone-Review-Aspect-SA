"""Unit tests for WP5 methods: M1 Sentiment Lexicon and M2 Turney PMI."""

from __future__ import annotations

from phone_aspect_sa.base import get_method
from phone_aspect_sa.data import Review
from phone_aspect_sa.metrics import score
from phone_aspect_sa.methods.lexicon import SentimentLexiconMethod
from phone_aspect_sa.methods.pmi import PMIMethod
from phone_aspect_sa.runner import load_methods


def test_wp5_methods_registered():
    load_methods()
    assert get_method("lexicon") is SentimentLexiconMethod
    assert get_method("pmi") is PMIMethod
    assert SentimentLexiconMethod.uses_star is False
    assert PMIMethod.uses_star is False


def test_lexicon_polarity_and_negation():
    reviews = [
        Review(id="r1", text="Máy đẹp, pin trâu, rất tốt"),
        Review(id="r2", text="Máy kém, giật lag, quá tệ"),
        Review(id="r3", text="Sản phẩm bình thường"),
        Review(id="r4", text="Camera không tốt, dùng ko ổn"),
    ]
    method = SentimentLexiconMethod(handle_negation=True)
    preds = method.predict(reviews)
    assert [p.polarity for p in preds] == ["positive", "negative", "neutral", "negative"]
    assert all(p.aspects is None for p in preds)


def test_lexicon_neutral_margin():
    reviews = [Review(id="r1", text="Pin tốt")]
    assert SentimentLexiconMethod(neutral_margin=0).predict(reviews)[0].polarity == "positive"
    assert SentimentLexiconMethod(neutral_margin=1).predict(reviews)[0].polarity == "neutral"


def test_pmi_unsupervised_no_label_leakage():
    labelled_train = [
        Review(id=f"t{i}", text="Máy tốt, pin khỏe, màn đẹp", aspects={"GENERAL": "negative"})
        for i in range(6)
    ] + [
        Review(id=f"n{i}", text="Máy kém, pin yếu, màn xấu", aspects={"GENERAL": "positive"})
        for i in range(6)
    ]
    unlabelled_train = [r.hide_labels(keep_star=False) for r in labelled_train]

    m_labelled = PMIMethod(min_freq=2, smoothing=0.1).fit(labelled_train, dev=labelled_train)
    m_unlabelled = PMIMethod(min_freq=2, smoothing=0.1).fit(unlabelled_train, dev=None)

    assert m_labelled._so == m_unlabelled._so
    assert m_unlabelled._so["khỏe"] > 0
    assert m_unlabelled._so["yếu"] < 0

    test_reviews = [
        Review(id="x1", text="pin khỏe màn đẹp"),
        Review(id="x2", text="pin yếu màn xấu"),
        Review(id="x3", text="chưa biết"),
    ]
    preds = m_unlabelled.predict(test_reviews)
    assert [p.polarity for p in preds] == ["positive", "negative", "neutral"]
    assert all(p.aspects is None for p in preds)


def test_pmi_window_and_scoring_t1_only():
    train = [
        Review(id=f"p{i}", text="điện thoại tốt mượt mà")
        for i in range(5)
    ] + [
        Review(id=f"n{i}", text="điện thoại kém giật đơ")
        for i in range(5)
    ]
    dev = [
        Review(id="d1", text="rất mượt", aspects={"GENERAL": "positive"}),
        Review(id="d2", text="bị giật", aspects={"GENERAL": "negative"}),
    ]
    m = PMIMethod(min_freq=2, window_size=3).fit(train)
    preds = m.predict([r.hide_labels() for r in dev])
    res = score(dev, preds)
    assert res["aspect_detection"] is None
    assert res["aspect_polarity"] is None
    assert res["polarity"]["accuracy"] == 1.0


def test_pmi_preprocess_uses_normalize():
    m = PMIMethod(use_vi_tokenizer=False)
    assert m.preprocess("Ko tốt") == "không tốt"
    assert m.preprocess("Đt ok,pin trâu nhưng ko đc sạc nhanh:((") == "điện thoại ok,pin trâu nhưng không được sạc nhanh :(("
