import numpy as np
import pytest

from phone_aspect_sa.data import Review
from phone_aspect_sa.methods.cnn_kim.model import KimCNN, class_weights, tokenize
from phone_aspect_sa.runner import run

torch = pytest.importorskip("torch", reason="needs the cnn extra: uv sync --extra cnn")
from phone_aspect_sa.methods.cnn_kim.network import weighted_nll  # noqa: E402

TRAIN = [
    Review("a", "pin trâu", aspects={"BATTERY": "positive", "GENERAL": "positive"}),
    Review("b", "pin tệ", aspects={"BATTERY": "negative", "GENERAL": "negative"}),
    Review("c", "camera đẹp", aspects={"CAMERA": "positive", "GENERAL": "positive"}),
    Review("d", "camera tệ", aspects={"CAMERA": "negative", "GENERAL": "negative"}),
    Review("e", "giao hàng hôm qua", aspects={}),
] * 4
SMALL = {"emb_dim": 16, "filter_sizes": (1, 2), "n_filters": 16, "dropout": 0.0, "lr": 0.02, "min_freq": 1, "max_len": 8}


def unlabelled(*texts):
    return [Review(f"x{i}", text) for i, text in enumerate(texts)]


@pytest.fixture(scope="module")
def fitted():
    return KimCNN(max_epochs=60, **SMALL).fit(TRAIN)


def test_tokenize_keeps_emoticons_and_splits_punctuation():
    assert tokenize("máy ok,pin trâu :((") == ["máy", "ok", ",", "pin", "trâu", ":(("]


def test_class_weights_balanced_and_absent():
    w = class_weights(np.array([0, 0, 0, 2, -1]), 3, balanced=True)
    assert w[0] == pytest.approx(4 / (2 * 3)) and w[1] == 0 and w[2] == pytest.approx(4 / (2 * 1))
    assert class_weights(np.array([[0, 1], [0, 0]]), 2, balanced=False).tolist() == [[1, 0], [1, 1]]


def test_review_without_general_adds_no_polarity_loss():
    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 9.0]])
    w = torch.ones(3)
    assert weighted_nll(logits, torch.tensor([0, -1]), w) == pytest.approx(weighted_nll(logits[:1], torch.tensor([0]), w))
    assert weighted_nll(logits, torch.tensor([-1, -1]), w) == 0


def test_learns_polarity_and_aspects(fitted):
    trau, te, none = fitted.predictions(unlabelled("pin trâu", "camera tệ", "giao hàng hôm qua"))
    assert trau.polarity == "positive" and trau.aspects.get("BATTERY") == "positive" and "CAMERA" not in trau.aspects
    assert te.polarity == "negative" and te.aspects.get("CAMERA") == "negative" and "BATTERY" not in te.aspects
    assert none.aspects == {}


def test_prediction_does_not_depend_on_the_batch(fitted):
    alone = fitted.predict(unlabelled("pin trâu"))
    together = fitted.predict(unlabelled("pin trâu", "giao hàng hôm qua tệ tệ tệ"))
    np.testing.assert_allclose(alone["polarity"][0], together["polarity"][0], atol=1e-6)
    np.testing.assert_allclose(alone["aspects"][0], together["aspects"][0], atol=1e-6)


def test_short_unknown_and_long_texts(fitted):
    preds = fitted.predictions(unlabelled("", "xyz", " ".join(["pin"] * 50)))
    assert len(preds) == 3


def test_max_len_shorter_than_filter_is_refused():
    with pytest.raises(ValueError, match="widest filter"):
        KimCNN(**{**SMALL, "filter_sizes": (3, 9)}).fit(TRAIN)


def test_early_stopping_keeps_the_best_epoch():
    method = KimCNN(max_epochs=8, patience=2, **SMALL).fit(TRAIN, dev=TRAIN[:5])
    info = method.run_info()
    f1 = [row["dev_pair_macro_f1"] for row in info["history"]]
    assert info["best_epoch"] == 1 + int(np.argmax(f1))
    assert info["epochs_run"] == len(f1) <= 8
    assert {"train_loss", "dev_loss", "seconds"} <= set(info["history"][0])


def test_runs_by_name_with_pr_auc_and_same_scores_twice(tiny_data, tmp_path):
    config = {"emb_dim": 8, "filter_sizes": [2, 3], "n_filters": 4, "max_epochs": 3, "min_freq": 1}
    kwargs = {"config": config, "outputs_dir": tmp_path / "outputs", "results_dir": tmp_path / "results"}
    result = run("cnn-kim", **kwargs)
    assert result["scores"]["headline"]["aspect_pr_auc"] is not None
    assert run("cnn-kim", **kwargs)["scores"] == result["scores"]
