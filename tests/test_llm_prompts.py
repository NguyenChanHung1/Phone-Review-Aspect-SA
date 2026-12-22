import json

import pytest

from phone_aspect_sa.data import Review, data_dir, load_split
from phone_aspect_sa.labels import ASPECT_STATES, ASPECTS, NONE
from phone_aspect_sa.methods.llm_prompting.prompts import (
    PROMPT_STYLES,
    SYSTEM_DIRECT,
    SYSTEM_THREE_HOP,
    THREE_HOP_STEPS,
    direct_messages,
    format_labels,
    label_schema,
    parse_labels,
    select_examples,
    three_hop_messages,
)

needs_data = pytest.mark.skipif(
    not (data_dir() / "Train.csv").is_file(),
    reason="data/raw/ is empty; run scripts/download_data.py",
)


def review(i, aspects, text=None):
    return Review(id=f"train-{i:05d}", text=text or f"review {i}", aspects=aspects)


def test_styles():
    assert PROMPT_STYLES == ("zero-shot", "few-shot", "three-hop")


def test_schema_lists_every_aspect_and_state():
    schema = label_schema()
    assert schema["required"] == list(ASPECTS)
    assert list(schema["properties"]) == list(ASPECTS)
    assert all(p["enum"] == list(ASPECT_STATES) for p in schema["properties"].values())
    assert schema["additionalProperties"] is False


def test_format_labels_fills_missing_aspects_with_none():
    answer = json.loads(format_labels({"CAMERA": "negative", "GENERAL": "positive"}))
    assert list(answer) == list(ASPECTS)
    assert answer["CAMERA"] == "negative" and answer["GENERAL"] == "positive"
    assert sum(v == NONE for v in answer.values()) == len(ASPECTS) - 2


def test_parse_labels_reads_format_labels():
    labels = {"CAMERA": "negative", "SER&ACC": "positive", "GENERAL": "neutral"}
    assert parse_labels(format_labels(labels)) == labels


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ('{"GENERAL": "positive"}', {"GENERAL": "positive"}),
        ('```json\n{"GENERAL": "positive"}\n```', {"GENERAL": "positive"}),
        ('<think>{"GENERAL": "negative"}</think>\n{"GENERAL": "positive"}', {"GENERAL": "positive"}),
        ('Answer: {"general": " Positive ", "ser&acc": "NEGATIVE"}.', {"GENERAL": "positive", "SER&ACC": "negative"}),
        ('{"GENERAL": "mixed", "SOUND": "positive", "PRICE": null}', {}),
        ('{"SCREEN": "none"}', {}),
        ("{}", {}),
    ],
)
def test_parse_labels(answer, expected):
    assert parse_labels(answer) == expected


@pytest.mark.parametrize("answer", ["", "positive", '{"GENERAL": "positive"', '["GENERAL"]', "{not json}"])
def test_parse_labels_without_json_object(answer):
    assert parse_labels(answer) is None


def test_system_messages_describe_every_aspect():
    for system in (SYSTEM_DIRECT, SYSTEM_THREE_HOP):
        assert all(f"- {aspect}:" in system for aspect in ASPECTS)
    assert "JSON" in SYSTEM_DIRECT and "JSON" in THREE_HOP_STEPS[2]


def test_zero_shot_messages():
    messages = direct_messages("pin trâu")
    assert messages == [
        {"role": "system", "content": SYSTEM_DIRECT},
        {"role": "user", "content": "Review: pin trâu"},
    ]


def test_few_shot_messages_put_examples_as_earlier_turns():
    examples = [("máy đẹp", {"DESIGN": "positive"}), ("lag quá", {"PERFORMANCE": "negative"})]
    messages = direct_messages("pin trâu", examples)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert messages[1]["content"] == "Review: máy đẹp"
    assert json.loads(messages[2]["content"])["DESIGN"] == "positive"
    assert json.loads(messages[4]["content"])["PERFORMANCE"] == "negative"
    assert messages[-1]["content"] == "Review: pin trâu"


def test_three_hop_first_turn():
    messages = three_hop_messages("pin trâu")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_THREE_HOP
    assert messages[1]["content"].startswith("Review: pin trâu")
    assert messages[1]["content"].endswith(THREE_HOP_STEPS[0])


POOL = [review(i, {"BATTERY": "positive"}) for i in range(20)] + [
    review(20, {"STORAGE": "neutral"}),
    review(21, {"CAMERA": "negative", "BATTERY": "positive"}),
    review(22, {}),  # no aspect
    review(23, {"STORAGE": "negative"}, text="x" * 300),  # too long
]


def test_examples_show_rare_pairs_first():
    chosen = select_examples(POOL, 3)
    # Both pairs occur once; CAMERA comes before STORAGE in ASPECTS.
    assert chosen[0].id == "train-00021"  # CAMERA#negative
    assert chosen[1].id == "train-00020"  # STORAGE#neutral
    assert chosen[2].aspects == {"BATTERY": "positive"}


def test_examples_skip_reviews_without_aspects_or_too_long():
    chosen = select_examples(POOL, 22)
    assert {r.id for r in chosen} == {f"train-{i:05d}" for i in range(22)}
    with pytest.raises(ValueError, match="between 0 and 22"):
        select_examples(POOL, 23)


def test_examples_are_deterministic_and_nested():
    assert [r.id for r in select_examples(POOL, 8, seed=1)] == [r.id for r in select_examples(POOL, 8, seed=1)]
    assert [r.id for r in select_examples(POOL, 4, seed=1)] == [r.id for r in select_examples(POOL, 8, seed=1)][:4]
    assert select_examples(POOL, 0) == []


def test_seed_changes_the_examples():
    assert [r.id for r in select_examples(POOL, 8, seed=1)] != [r.id for r in select_examples(POOL, 8, seed=2)]


def test_negative_k():
    with pytest.raises(ValueError):
        select_examples(POOL, -1)


@needs_data
def test_examples_on_train_cover_rare_pairs_and_look_typical():
    chosen = select_examples(load_split("train"), 10)
    pairs = {pair for r in chosen for pair in r.aspects.items()}
    assert len(pairs) >= 20
    assert ("STORAGE", "neutral") in pairs
    assert sum(len(r.aspects) for r in chosen) / len(chosen) < 4.5
