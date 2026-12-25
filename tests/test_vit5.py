import json
import unicodedata

import pytest

from phone_aspect_sa.base import get_method
from phone_aspect_sa.data import Review
from phone_aspect_sa.labels import ASPECTS
from phone_aspect_sa.methods.vit5 import ViT5
from phone_aspect_sa.methods.vit5 import method as method_module
from phone_aspect_sa.methods.vit5.prompts import (
    DEFINITION,
    EXAMPLE_IDS,
    PROMPTS,
    build_input,
    check_tokenizer,
    format_answer,
    parse_answer,
)

TRAIN = [
    Review(EXAMPLE_IDS[0], "máy ngon", aspects={"GENERAL": "positive"}),
    Review(EXAMPLE_IDS[1], "pin yếu", aspects={"BATTERY": "negative"}),
]
DEV = [Review("dev-00000", "pin trâu"), Review("dev-00001", "tệ"), Review("dev-00002", "???")]


def test_answer_round_trip():
    aspects = {"PRICE": "neutral", "SCREEN": "positive", "SER&ACC": "negative"}
    assert format_answer(aspects) == "SCREEN: positive; PRICE: neutral; SER&ACC: negative"
    assert parse_answer(format_answer(aspects)) == (aspects, True)
    every = dict.fromkeys(ASPECTS, "neutral")
    assert parse_answer(format_answer(every)) == (every, True)
    assert format_answer({}) == "none"
    assert parse_answer(" none ") == ({}, True)


@pytest.mark.parametrize(
    ("answer", "aspects"),
    [
        ("", {}),
        ("BATTERYpositive PRICEabsent", {}),  # what ViT5 makes of "BATTERY=positive\nPRICE=absent"
        ("BATTERY: positive; PRICE: cheap", {"BATTERY": "positive"}),
        ("BATTERY: positive; BATTERY: negative", {"BATTERY": "positive"}),
        ("BATTERY: positive; none", {"BATTERY": "positive"}),
        ("BATTERY: positive;", {"BATTERY": "positive"}),
    ],
)
def test_unreadable_answers_keep_their_valid_items(answer, aspects):
    assert parse_answer(answer) == (aspects, False)


def test_inputs():
    examples = [(r.text, r.aspects) for r in TRAIN]
    review, definition, shown = (build_input(p, "pin trâu", examples) for p in PROMPTS)
    assert review == "pin trâu"
    assert definition == f"{DEFINITION} Đánh giá: pin trâu Kết quả:"
    assert shown.startswith(DEFINITION) and shown.endswith("Đánh giá: pin trâu Kết quả:")
    assert "pin yếu Kết quả: BATTERY: negative." in shown
    assert all(a in DEFINITION for a in ASPECTS)
    with pytest.raises(ValueError, match="needs labelled examples"):
        build_input("examples", "pin trâu")
    with pytest.raises(ValueError, match="prompt must be"):
        build_input("other", "pin trâu")


def test_accents_typed_separately_are_joined():
    typed = unicodedata.normalize("NFD", "lướt web mượt")
    assert typed != "lướt web mượt"
    for prompt in PROMPTS:
        shown = build_input(prompt, typed, [(typed, {"PERFORMANCE": "positive"})])
        assert shown == unicodedata.normalize("NFC", shown)
        assert "lướt web mượt" in shown


class LossyTokenizer:
    """Like ViT5's: no "=", and a line break becomes a space."""

    def __call__(self, text):
        return {"input_ids": text.replace("=", "").replace("\n", " ")}

    def decode(self, ids, skip_special_tokens):
        return ids


def test_check_tokenizer():
    check_tokenizer(LossyTokenizer(), [format_answer({"BATTERY": "positive", "PRICE": "neutral"}), "none"])
    for answer in ("BATTERY=positive", "BATTERY: positive\nPRICE: neutral"):
        with pytest.raises(ValueError, match="cannot write"):
            check_tokenizer(LossyTokenizer(), [answer])


@pytest.fixture
def trained(tmp_path, monkeypatch):
    """A trained run for each input, with a model that answers by rule."""
    for prompt in PROMPTS:
        folder = tmp_path / f"{prompt}-seed0"
        (folder / "best").mkdir(parents=True)
        (folder / "best" / "model.safetensors").write_bytes(b"weights")
        (folder / "run.json").write_text(json.dumps({"train_size": len(TRAIN), "best_epoch": 2}))
    calls = []

    def write_answers(model, tokenizer, prompt, texts, examples):
        calls.append((prompt, examples))
        rule = {"pin trâu": "BATTERY: positive", "tệ": "GENERAL: negative"}
        return [rule.get(t, "* pin + pin") for t in texts]

    monkeypatch.setattr(method_module, "CHECKPOINTS_DIR", tmp_path)
    monkeypatch.setattr(method_module, "load_model", lambda path: (None, None))
    monkeypatch.setattr(method_module, "write_answers", write_answers)
    return calls


def test_registered_and_config():
    assert get_method("vit5") is ViT5
    assert ViT5(prompt="examples").get_config() == {"seed": 0, "prompt": "examples"}
    with pytest.raises(ValueError, match="prompt must be"):
        ViT5(prompt="other")


def test_predict(trained):
    method = ViT5().fit(TRAIN)
    preds = method.predictions(DEV)
    assert [p.aspects for p in preds] == [{"BATTERY": "positive"}, {"GENERAL": "negative"}, {}]
    assert [p.polarity for p in preds] == ["positive", "negative", "positive"]  # no GENERAL: the train majority
    info = method.run_info()
    assert info["unreadable_answers"] == 1
    assert info["training"]["best_epoch"] == 2
    json.dumps(info)


def test_examples_reach_the_model_only_when_asked(trained):
    for prompt in PROMPTS:
        ViT5(prompt=prompt).fit(TRAIN).predict(DEV)
    assert [(p, len(e)) for p, e in trained] == [("review", 0), ("definition", 0), ("examples", 2)]


def test_missing_or_mismatched_model(trained):
    with pytest.raises(FileNotFoundError, match="vit5_train.py --prompt review"):
        ViT5(seed=1).fit(TRAIN)
    with pytest.raises(ValueError, match="trained on 2 reviews, not 1"):
        ViT5().fit(TRAIN[:1])
