"""Exercise M5 without network access or pretrained weights."""

from types import SimpleNamespace

import pytest

from phone_aspect_sa.data import Review
from phone_aspect_sa.labels import ASPECTS, POLARITIES
from phone_aspect_sa.methods.m5 import GENERAL_INDEX, PhoBERT, ViSoBERT, decode, targets
from phone_aspect_sa.runner import run


def test_non_absent_general_is_used_only_for_t1():
    logits = [[4, 0, 0, 0] for _ in ASPECTS]
    logits[GENERAL_INDEX] = [4, 1, 3, 2]
    logits[ASPECTS.index("CAMERA")] = [1, 2, 3, 4]
    pred = decode("id", logits)
    assert pred.polarity == "neutral"
    assert pred.aspects == {"CAMERA": "negative"}


def test_label_order_and_missing_labels():
    for i, polarity in enumerate(POLARITIES, 1):
        labels = targets(Review("id", "text", aspects={"GENERAL": polarity}))
        assert labels[GENERAL_INDEX] == sum(labels) == i
    with pytest.raises(ValueError):
        targets(Review("id", "text"))


def test_inputs():
    assert ViSoBERT().preprocess("ĐT ko OK:(") == "ĐT ko OK:("
    pytest.importorskip("pyvi")
    assert "điện_thoại" in PhoBERT().preprocess("ĐT tốt")


@pytest.mark.parametrize("name", ["phobert", "visobert"])
def test_m5_offline_roundtrip(name, tiny_data, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    pytest.importorskip("pyvi")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class ToyEncoder(torch.nn.Module):
        config = SimpleNamespace(hidden_size=8)

        def __init__(self):
            super().__init__()
            self.embeddings = torch.nn.Embedding(8, 8)

        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(last_hidden_state=self.embeddings(input_ids))

    class ToyTokenizer:
        pad_token_id = 1

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[0] + [3] * (len(s) % 5) + [2] for s in texts]}

    monkeypatch.setattr(tr.AutoModel, "from_pretrained", lambda *a, **kw: ToyEncoder())
    for cls in (tr.PhobertTokenizer, tr.XLMRobertaTokenizer):
        monkeypatch.setattr(cls, "from_pretrained", lambda *a, **kw: ToyTokenizer())
    config = dict(epochs=1, batch_size=2, checkpoint=str(tmp_path / "test.pt"))
    kwargs = dict(outputs_dir=tmp_path / "outputs", results_dir=tmp_path / "results")
    dev = run(name, config=config, **kwargs)
    assert dev["method_info"]["selected_epoch"] == 1
    config["restore"] = True
    restored = run(name, config=config, **kwargs)
    assert dev["scores"] == restored["scores"]
    with pytest.raises(ValueError, match="configuration"):
        run(name, config={**config, "max_length": 64}, **kwargs)
