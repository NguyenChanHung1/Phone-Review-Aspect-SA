import json
import subprocess
from types import SimpleNamespace

import pytest

from phone_aspect_sa.base import get_method
from phone_aspect_sa.data import Review
from phone_aspect_sa.labels import ASPECTS
from phone_aspect_sa.methods.llm_prompting.client import ROOT, ChatClient
from phone_aspect_sa.methods.llm_prompting.prompts import format_labels
from phone_aspect_sa.methods.llm_sft import LLMFineTuned
from phone_aspect_sa.methods.llm_sft import method as method_module
from phone_aspect_sa.methods.llm_sft.prompts import IGNORE_INDEX, SYSTEM, messages, training_example

TRAIN = [
    Review("train-00000", "máy ngon", aspects={"GENERAL": "positive"}),
    Review("train-00001", "pin yếu", aspects={"BATTERY": "negative"}),
]
DEV = [Review("dev-00000", "pin trâu"), Review("dev-00001", "???")]


class FakeServer:
    def __init__(self, model):
        self.calls = []
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=model)]))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, **options):
        self.calls.append((messages, options))
        content = '{"BATTERY": "positive"}' if "pin" in messages[-1]["content"] else "not json"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")], usage=None
        )


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    """A trained run "demo" with one epoch, and a server for it."""
    folder = tmp_path / "llm-sft" / "demo"
    (folder / "epoch-1").mkdir(parents=True)
    (folder / "epoch-1" / "adapter_model.safetensors").write_bytes(b"weights")
    (folder / "sft.json").write_text(json.dumps({"train_size": len(TRAIN), "seed": 0, "lr": 2e-4}))
    server = FakeServer("demo/epoch-1")
    monkeypatch.setattr(method_module, "CHECKPOINTS_DIR", tmp_path / "llm-sft")
    monkeypatch.setattr(method_module, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(method_module, "ChatClient", lambda model, **kw: ChatClient(model, client=server, **kw))
    return SimpleNamespace(folder=folder, server=server)


def test_registered_and_config():
    assert get_method("llm-sft") is LLMFineTuned
    assert LLMFineTuned(run="demo", epoch=2).get_config() == {"seed": 0, "run": "demo", "epoch": 2}


def test_predict(adapter):
    method = LLMFineTuned(run="demo").fit(TRAIN)
    preds = method.predict(DEV)
    assert preds[0].aspects == {"BATTERY": "positive"}
    assert preds[0].polarity == "positive"  # no GENERAL: the train majority
    assert preds[1].aspects == {}
    sent, options = adapter.server.calls[0]
    assert sent[0] == {"role": "system", "content": SYSTEM}
    assert options["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    info = method.run_info()
    assert info["unreadable_answers"] == 1
    assert info["training"]["lr"] == 2e-4
    json.dumps(info)


def test_cache_is_per_adapter(adapter):
    LLMFineTuned(run="demo").fit(TRAIN).predict(DEV)
    LLMFineTuned(run="demo").fit(TRAIN).predict(DEV)
    assert len(adapter.server.calls) == len(DEV)
    (adapter.folder / "epoch-1" / "adapter_model.safetensors").write_bytes(b"trained again")
    LLMFineTuned(run="demo").fit(TRAIN).predict(DEV)
    assert len(adapter.server.calls) == 2 * len(DEV)


def test_missing_or_mismatched_adapter(adapter):
    with pytest.raises(FileNotFoundError, match="sft_train.py"):
        LLMFineTuned(run="demo", epoch=2).fit(TRAIN)
    with pytest.raises(ValueError, match="train_size=2, not 1"):
        LLMFineTuned(run="demo").fit(TRAIN[:1])
    with pytest.raises(ValueError, match="seed=0, not 1"):
        LLMFineTuned(seed=1, run="demo").fit(TRAIN)


class CharTokenizer:
    """One token per character, with a minimal chat template."""

    eos_token = "$"

    def apply_chat_template(self, chat, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and not enable_thinking
        return "".join(m["content"] for m in chat) + ">"

    def __call__(self, text, add_special_tokens):
        assert not add_special_tokens
        return {"input_ids": [ord(c) for c in text]}


def test_training_example_trains_on_the_answer_only():
    row = training_example(CharTokenizer(), "pin yếu", {"BATTERY": "negative"})
    prompt = "".join(m["content"] for m in messages("pin yếu")) + ">"
    answer = format_labels({"BATTERY": "negative"}) + "$"
    assert "".join(map(chr, row["input_ids"])) == prompt + answer
    assert row["labels"] == [IGNORE_INDEX] * len(prompt) + [ord(c) for c in answer]


def test_prompt_names_every_aspect():
    assert all(aspect in SYSTEM for aspect in ASPECTS)


def test_serve_script_names_the_adapter_as_the_method_does(tmp_path):
    checkpoint = tmp_path / "demo" / "checkpoint-487"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_config.json").write_text("{}")
    (tmp_path / "demo" / "epoch-1").symlink_to("checkpoint-487")
    env = {"PATH": "/usr/bin:/bin", "VLLM": "echo"}
    out = subprocess.run(
        ["bash", ROOT / "scripts" / "serve_llm.sh", "base", tmp_path / "demo" / "epoch-1"],
        env=env, capture_output=True, text=True, check=True,
    ).stdout
    assert f"--lora-modules {LLMFineTuned(run='demo').model}={tmp_path}/demo/epoch-1" in out
    plain = subprocess.run(["bash", ROOT / "scripts" / "serve_llm.sh"], env=env, capture_output=True, text=True, check=True)
    assert "lora" not in plain.stdout
