import json
import time
from types import SimpleNamespace

import pytest

from phone_aspect_sa.methods.llm_prompting import client as client_module
from phone_aspect_sa.methods.llm_prompting.client import ChatClient, request_key, setting

MODEL = "Qwen/Qwen3-14B-AWQ"


class FakeServer:
    """Stands in for openai.OpenAI: replies with the last user message in upper case."""

    def __init__(self, served=(MODEL,), fail_on=None, finish_reason="stop", delay=0.0):
        self.calls = []
        self.fail_on = fail_on
        self.delay = delay
        self.finish_reason = finish_reason
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=m) for m in served]))
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, model, messages, **options):
        self.calls.append((model, messages, options))
        time.sleep(self.delay)
        text = messages[-1]["content"]
        if text == self.fail_on:
            raise ConnectionError("server down")
        message = SimpleNamespace(content=text.upper())
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=self.finish_reason)],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2),
        )


def chats(*texts):
    return [[{"role": "user", "content": text}] for text in texts]


def test_replies_in_order_and_cached_on_disk(tmp_path):
    server = FakeServer()
    client = ChatClient(MODEL, cache_dir=tmp_path, client=server)
    assert client.complete(chats("a", "b", "c"), temperature=0) == ["A", "B", "C"]
    assert (client.sent, client.cached) == (3, 0)
    assert client.cache_path == tmp_path / "Qwen--Qwen3-14B-AWQ.jsonl"
    records = [json.loads(line) for line in client.cache_path.read_text().splitlines()]
    assert sorted(r["text"] for r in records) == ["A", "B", "C"]
    assert records[0]["prompt_tokens"] == 3 and records[0]["finish_reason"] == "stop"
    assert all(options == {"temperature": 0} for _, _, options in server.calls)


def test_cached_run_needs_no_server(tmp_path):
    ChatClient(MODEL, cache_dir=tmp_path, client=FakeServer()).complete(chats("a", "b"), temperature=0)
    again = ChatClient(MODEL, cache_dir=tmp_path)  # no server configured
    assert again.complete(chats("b", "a"), temperature=0) == ["B", "A"]
    assert (again.sent, again.cached) == (0, 2)


def test_options_are_part_of_the_key(tmp_path):
    server = FakeServer()
    client = ChatClient(MODEL, cache_dir=tmp_path, client=server)
    client.complete(chats("a"), temperature=0)
    client.complete(chats("a"), temperature=0, max_tokens=5)
    client.complete(chats("a"), temperature=0)
    assert len(server.calls) == 2
    assert request_key(MODEL, chats("a")[0], {"t": 0}) != request_key("other", chats("a")[0], {"t": 0})


def test_duplicate_requests_are_sent_once(tmp_path):
    server = FakeServer()
    client = ChatClient(MODEL, cache_dir=tmp_path, client=server)
    assert client.complete(chats("a", "a", "b")) == ["A", "A", "B"]
    assert len(server.calls) == 2


def test_failure_stops_sending_and_keeps_received_replies(tmp_path):
    texts = [f"r{i}" for i in range(50)]
    failing = FakeServer(fail_on="r1", delay=0.01)
    client = ChatClient(MODEL, cache_dir=tmp_path, client=failing, concurrency=1)
    with pytest.raises(ConnectionError):
        client.complete(chats(*texts))
    # Requests still queued are cancelled; one already picked up may finish.
    assert len(failing.calls) <= 3
    server = FakeServer()
    resumed = ChatClient(MODEL, cache_dir=tmp_path, client=server)
    assert resumed.complete(chats(*texts)) == [t.upper() for t in texts]
    answered = len(failing.calls) - 1  # every call but the failed one was cached
    assert len(server.calls) == 50 - answered


def test_progress_bar_counts_sent_requests_only(tmp_path, capsys):
    client = ChatClient(MODEL, cache_dir=tmp_path, client=FakeServer())
    client.complete(chats("a", "b"), desc="zero-shot")
    assert "zero-shot" in capsys.readouterr().err
    client.complete(chats("a", "b"), desc="again")  # all cached: no bar
    assert "again" not in capsys.readouterr().err


def test_desc_is_not_part_of_the_key(tmp_path):
    server = FakeServer()
    client = ChatClient(MODEL, cache_dir=tmp_path, client=server)
    client.complete(chats("a"), desc="one", temperature=0)
    client.complete(chats("a"), desc="two", temperature=0)
    assert len(server.calls) == 1


def test_cut_off_cache_line_is_skipped(tmp_path):
    ChatClient(MODEL, cache_dir=tmp_path, client=FakeServer()).complete(chats("a"))
    path = tmp_path / "Qwen--Qwen3-14B-AWQ.jsonl"
    path.write_text(path.read_text() + '{"key": "abc", "te')
    assert ChatClient(MODEL, cache_dir=tmp_path).complete(chats("a")) == ["A"]


def test_counts_truncated_replies(tmp_path):
    client = ChatClient(MODEL, cache_dir=tmp_path, client=FakeServer(finish_reason="length"))
    client.complete(chats("a", "b"))
    assert client.truncated == 2


def test_wrong_model_served(tmp_path):
    client = ChatClient(MODEL, cache_dir=tmp_path, client=FakeServer(served=("Qwen/Qwen3-8B-AWQ",)))
    with pytest.raises(RuntimeError, match="serves"):
        client.complete(chats("a"))


def test_missing_server_settings(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.delenv(client_module.BASE_URL_ENV, raising=False)
    monkeypatch.setattr(client_module, "ENV_FILE", tmp_path / ".env")
    with pytest.raises(RuntimeError, match="LLM_BASE_URL"):
        ChatClient(MODEL, cache_dir=tmp_path).complete(chats("a"))


def test_setting_reads_env_file(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# server\nexport LLM_BASE_URL='http://x:8000/v1'  # local\nLLM_API_KEY=k1\nLLM_X=a#b\n")
    monkeypatch.setattr(client_module, "ENV_FILE", env)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "k2")
    assert setting("LLM_BASE_URL") == "http://x:8000/v1"
    assert setting("LLM_API_KEY") == "k2"  # the environment wins
    assert setting("LLM_X") == "a#b"  # "#" inside a value is kept
    assert setting("NOT_SET") is None
