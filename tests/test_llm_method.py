import json
from types import SimpleNamespace

import pytest

from phone_aspect_sa.base import get_method
from phone_aspect_sa.data import Review
from phone_aspect_sa.methods.llm_prompting import LLMPrompting
from phone_aspect_sa.methods.llm_prompting import method as method_module
from phone_aspect_sa.methods.llm_prompting.client import ChatClient
from phone_aspect_sa.methods.llm_prompting.prompts import PROMPT_VERSION, SYSTEM_THREE_HOP
from phone_aspect_sa.predictions import read_jsonl
from phone_aspect_sa.runner import run

ANSWERS = {
    "pin trâu, máy đẹp": {"BATTERY": "positive", "DESIGN": "positive", "GENERAL": "positive"},
    "camera mờ": {"CAMERA": "negative"},  # no GENERAL: polarity falls back
    "tạm ổn": "not json",
}


class FakeServer:
    """Stands in for openai.OpenAI: answers each review from ANSWERS."""

    def __init__(self, model="Qwen/Qwen3-14B-AWQ"):
        self.calls = []
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=model)]))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, **options):
        self.calls.append((messages, options))
        last = messages[-1]["content"]
        review = last if last.startswith("Review: ") else messages[1]["content"]
        text = review.removeprefix("Review: ").split("\n")[0]
        if "response_format" in options:
            answer = ANSWERS.get(text, {})
            content = answer if isinstance(answer, str) else json.dumps(answer)
        else:
            content = f"reasoning about {text}"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )


@pytest.fixture
def server(tmp_path, monkeypatch):
    """Route the method's ChatClient to a FakeServer with a cache in tmp_path."""
    fake = FakeServer()
    monkeypatch.setattr(
        method_module,
        "ChatClient",
        lambda model, concurrency: ChatClient(model, cache_dir=tmp_path / "cache", concurrency=concurrency, client=fake),
    )
    return fake


TRAIN = [
    Review("train-00000", "máy ngon", aspects={"GENERAL": "positive"}),
    Review("train-00001", "pin yếu", aspects={"BATTERY": "negative", "GENERAL": "negative"}),
    Review("train-00002", "giá ổn", aspects={"PRICE": "neutral", "GENERAL": "positive"}),
]
DEV = [Review(f"dev-{i:05d}", text) for i, text in enumerate(ANSWERS)]


def test_registered():
    assert get_method("llm-prompting") is LLMPrompting


def test_config_defaults():
    assert LLMPrompting().get_config() == {
        "seed": 0,
        "model": "Qwen/Qwen3-14B-AWQ",
        "prompt": "zero-shot",
        "k": None,
        "prompt_version": PROMPT_VERSION,
    }
    assert LLMPrompting(prompt="few-shot").k == 10
    assert LLMPrompting(prompt="few-shot", k=3).k == 3


@pytest.mark.parametrize(
    ("config", "match"),
    [
        ({"prompt": "cot"}, "prompt must be one of"),
        ({"prompt": "zero-shot", "k": 5}, "only for prompt='few-shot'"),
        ({"prompt": "three-hop", "k": 5}, "only for prompt='few-shot'"),
        ({"prompt": "few-shot", "k": 0}, "at least 1"),
        ({"prompt_version": PROMPT_VERSION - 1}, "prompt_version"),
    ],
)
def test_bad_config(config, match):
    with pytest.raises(ValueError, match=match):
        LLMPrompting(**config)


def test_zero_shot(server):
    method = LLMPrompting().fit(TRAIN)
    preds = method.predict(DEV)
    assert [p.polarity for p in preds] == ["positive", "positive", "positive"]
    assert preds[0].aspects == {"BATTERY": "positive", "DESIGN": "positive", "GENERAL": "positive"}
    assert preds[1].aspects == {"CAMERA": "negative"}  # polarity from the fallback
    assert preds[2].aspects == {}  # unreadable answer
    assert method.unreadable_ == 1
    messages, options = server.calls[0]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert options["temperature"] == 0
    assert options["response_format"]["type"] == "json_schema"
    assert options["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_fallback_is_the_train_majority(server):
    train = [Review(f"train-{i:05d}", "x", aspects={"GENERAL": "negative"}) for i in range(3)]
    preds = LLMPrompting().fit(train).predict(DEV)
    assert [p.polarity for p in preds] == ["positive", "negative", "negative"]


def test_raw_text_is_sent(server):
    LLMPrompting().fit(TRAIN).predict([Review("dev-00000", "Máy OK ko lag 👍")])
    assert server.calls[0][0][-1]["content"] == "Review: Máy OK ko lag 👍"


def test_few_shot_sends_examples(server):
    method = LLMPrompting(prompt="few-shot", k=2).fit(TRAIN)
    assert len(method.examples_) == 2
    method.predict(DEV)
    messages, _ = server.calls[0]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant", "user"]
    shown = {messages[1]["content"], messages[3]["content"]}
    assert shown <= {f"Review: {r.text}" for r in TRAIN}


def test_three_hop_asks_three_times(server):
    preds = LLMPrompting(prompt="three-hop").fit(TRAIN).predict(DEV)
    assert len(server.calls) == 3 * len(DEV)
    assert preds[0].aspects == {"BATTERY": "positive", "DESIGN": "positive", "GENERAL": "positive"}
    final = [(m, o) for m, o in server.calls if len(m) == 6]
    assert len(final) == len(DEV)
    messages, options = final[0]
    assert messages[0]["content"] == SYSTEM_THREE_HOP
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert messages[2]["content"].startswith("reasoning about")
    assert "response_format" in options
    assert all("response_format" not in o for m, o in server.calls if len(m) < 6)


def test_no_thinking_option_for_other_models(tmp_path, monkeypatch):
    fake = FakeServer(model="gpt-test")
    monkeypatch.setattr(
        method_module, "ChatClient", lambda model, concurrency: ChatClient(model, cache_dir=tmp_path, client=fake)
    )
    LLMPrompting(model="gpt-test").fit(TRAIN).predict(DEV[:1])
    assert "extra_body" not in fake.calls[0][1]


def test_runner_end_to_end_and_from_cache(server, tiny_data, tmp_path):
    dirs = {"outputs_dir": tmp_path / "outputs", "results_dir": tmp_path / "results"}
    result = run("llm-prompting", config={"prompt": "few-shot", "k": 2}, **dirs)
    assert result["config"]["k"] == 2
    assert len(read_jsonl(result["predictions_file"])) == 4
    sent = len(server.calls)
    again = run("llm-prompting", config={"prompt": "few-shot", "k": 2}, **dirs)
    assert len(server.calls) == sent  # every answer came from the cache
    assert again["scores"] == result["scores"]
    info = result["method_info"]
    assert info["unreadable_answers"] == 1  # "tạm ổn" gets "not json"
    assert info["truncated_answers"] == 0
    assert len(info["few_shot_examples"]) == 2
    assert all(i.startswith("train-") for i in info["few_shot_examples"])


def test_run_info_counts_unreadable_answers(server):
    method = LLMPrompting().fit(TRAIN)
    method.predict(DEV)
    assert method.run_info() == {"unreadable_answers": 1, "truncated_answers": 0, "few_shot_examples": []}
