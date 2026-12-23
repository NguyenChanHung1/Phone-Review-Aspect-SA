"""Calls to a chat model behind an OpenAI-compatible API, with a response cache.

The server is set by environment variables, or the same lines in a .env file
at the repository root:

    LLM_BASE_URL=http://127.0.0.1:8000/v1   # a local vLLM server, no key
    LLM_API_KEY=sk-...                      # only if the server needs a key,
                                            # e.g. https://api.openai.com/v1

Every response is cached on disk under its request: the model, the messages
and the request options. A repeated request is answered from the cache without
contacting the server, so a run can be repeated, or resumed after a crash, and
gives the same answers. The server address is not part of the request, so the
same model served locally or through a tunnel shares one cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_URL_ENV = "LLM_BASE_URL"
API_KEY_ENV = "LLM_API_KEY"
ROOT = Path(__file__).resolve().parents[4]
ENV_FILE = ROOT / ".env"
CACHE_DIR = ROOT / "cache" / "llm"


def setting(name: str) -> str | None:
    """Read a setting from the environment, else from the .env file."""
    if os.environ.get(name):
        return os.environ[name]
    if ENV_FILE.is_file():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip().removeprefix("export ").strip() == name:
                return _COMMENT.split(value, maxsplit=1)[0].strip().strip("\"'")
    return None


_COMMENT = re.compile(r"\s+#")  # a trailing comment, as in "KEY=value  # note"


def request_key(model: str, messages: Sequence[Mapping], options: Mapping) -> str:
    """Hash of a request: the cache key of its response."""
    request = {"model": model, "messages": list(messages), "options": dict(options)}
    return hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class ChatClient:
    """Send chat requests to one model, answering repeated ones from the cache.

    The server is contacted only when a request is not cached, so a fully
    cached run works without a server.

    Attributes:
        model: Model name as the server serves it, e.g. "Qwen/Qwen3-14B-AWQ".
        cache_path: JSONL file of this model's responses.
        sent: Requests sent to the server so far.
        cached: Requests answered from the cache so far.
        truncated: Responses returned so far that hit the token limit.
    """

    def __init__(self, model: str, cache_dir: Path = CACHE_DIR, concurrency: int = 16, client=None) -> None:
        """Load the cache of the model.

        Args:
            model: Model name as the server serves it.
            cache_dir: Folder of the cache files, one per model.
            concurrency: Requests in flight at once; the server batches them.
            client: An `openai.OpenAI` instance, or a stand-in for tests.
                Default: one built from LLM_BASE_URL, and LLM_API_KEY if
                set, when first needed.
        """
        self.model = model
        self.concurrency = concurrency
        self.cache_path = Path(cache_dir) / (model.replace("/", "--") + ".jsonl")
        self.sent = self.cached = self.truncated = 0
        self._client = client
        self._checked = False
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}
        if self.cache_path.is_file():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:  # a line cut short by a crash
                    continue
                self._cache[record["key"]] = record

    def complete(self, conversations: Sequence[Sequence[Mapping]], *, desc: str = "", **options) -> list[str]:
        """Get the model's reply to each conversation.

        Requests not in the cache are sent with a progress bar on stderr. The
        first failed request stops the rest from being sent.

        Args:
            conversations: Message lists in the OpenAI chat format.
            desc: Label of the progress bar.
            **options: Passed to `chat.completions.create`, e.g. temperature,
                max_tokens, response_format, extra_body. Part of the cache key.

        Returns:
            The text of each reply, in order.

        Raises:
            RuntimeError: The server is not configured or does not serve the
                model.
            openai.OpenAIError: A request failed after retries. Replies already
                received stay cached, so running again resumes.
        """
        keys = [request_key(self.model, messages, options) for messages in conversations]
        missing = {key: messages for key, messages in zip(keys, conversations) if key not in self._cache}
        if missing:
            client = self._connect()
            from tqdm import tqdm

            bar = tqdm(total=len(missing), desc=desc or self.model, unit="req", file=sys.stderr, dynamic_ncols=True)
            with ThreadPoolExecutor(self.concurrency) as pool, bar:
                futures = [pool.submit(self._send, client, key, messages, options) for key, messages in missing.items()]
                try:
                    for future in as_completed(futures):
                        future.result()
                        bar.update()
                except BaseException:  # a failed request or Ctrl-C: send nothing more
                    for future in futures:
                        future.cancel()
                    raise
        self.cached += len(keys) - len(missing)
        records = [self._cache[key] for key in keys]
        self.truncated += sum(r.get("finish_reason") == "length" for r in records)
        return [r["text"] for r in records]

    def _connect(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as error:
                raise ImportError("LLM prompting needs the openai package: uv sync --extra llm") from error
            base_url = setting(BASE_URL_ENV)
            if not base_url:
                raise RuntimeError(f"set {BASE_URL_ENV} in the environment or in {ENV_FILE}")
            # The openai package needs a non-empty key; a server without one ignores it.
            api_key = setting(API_KEY_ENV) or "none"
            self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=300, max_retries=3)
        if not self._checked:
            served = [m.id for m in self._client.models.list().data]
            if self.model not in served:
                raise RuntimeError(
                    f"the server serves {served}, not {self.model!r}; stop it and start the right model, "
                    f"e.g. scripts/serve_llm.sh {self.model}"
                )
            self._checked = True
        return self._client

    def _send(self, client, key: str, messages: Sequence[Mapping], options: Mapping) -> None:
        response = client.chat.completions.create(model=self.model, messages=list(messages), **options)
        choice = response.choices[0]
        usage = response.usage
        record = {
            "key": key,
            "text": choice.message.content or "",
            "finish_reason": choice.finish_reason,
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
        }
        with self._lock:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._cache[key] = record
            self.sent += 1
