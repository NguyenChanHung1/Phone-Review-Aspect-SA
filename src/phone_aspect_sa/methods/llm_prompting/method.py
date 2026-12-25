"""LLM prompting: label each review by asking a chat model, with no training."""

from __future__ import annotations

import sys
from collections import Counter

from ...base import BaseMethod
from ...labels import GENERAL
from ...predictions import Prediction
from .client import ChatClient
from .prompts import (
    PROMPT_STYLES,
    PROMPT_VERSION,
    THREE_HOP_STEPS,
    direct_messages,
    label_schema,
    parse_labels,
    select_examples,
    three_hop_messages,
)

DEFAULT_K = 10
JSON_MAX_TOKENS = 256
"""Token limit of a JSON answer; one takes about 80."""
HOP_MAX_TOKENS = 512
"""Token limit of the free-text answer of hops 1 and 2 of the three-hop style."""


class LLMPrompting(BaseMethod):
    """Ask a chat model for the sentiment of every aspect of each review.

    The model is served behind an OpenAI-compatible API (see client.py) and
    answers in JSON (see prompts.py). Sampling is greedy and every response is
    cached, so a run gives the same predictions when repeated.

    - Aspects: those the model marks positive, neutral or negative.
    - Review polarity: the model's GENERAL polarity; when it marks no GENERAL,
      the most common GENERAL polarity in train.

    An answer that cannot be read counts as no aspect; the number of such
    answers is printed after predicting.
    """

    name = "llm-prompting"
    polarity_source = "its own GENERAL prediction, else the most common GENERAL polarity in train"
    smoke_config = None  # needs a model server
    concurrency = 32
    """Requests in flight at once. Not a hyperparameter: it does not change the answers."""

    def __init__(
        self,
        seed: int = 0,
        model: str = "Qwen/Qwen3-14B-AWQ",
        prompt: str = "zero-shot",
        k: int | None = None,
        prompt_version: int = PROMPT_VERSION,
    ) -> None:
        """Store the hyperparameters.

        Args:
            seed: Random seed; chooses the few-shot examples.
            model: Model name as the server serves it.
            prompt: "zero-shot", "few-shot" or "three-hop".
            k: Number of few-shot examples, 10 when None. Only for "few-shot".
            prompt_version: prompts.PROMPT_VERSION, recorded so that results
                of different prompt texts get different run ids. Only the
                current version can run.

        Raises:
            ValueError: Unknown prompt style or old prompt version, k given
                without "few-shot", or k below 1.
        """
        super().__init__(seed)
        if prompt not in PROMPT_STYLES:
            raise ValueError(f"prompt must be one of {PROMPT_STYLES}, not {prompt!r}")
        if prompt_version != PROMPT_VERSION:
            raise ValueError(f"only prompt_version={PROMPT_VERSION} is available, not {prompt_version}")
        if prompt == "few-shot":
            k = DEFAULT_K if k is None else k
            if k < 1:
                raise ValueError(f"k must be at least 1, not {k}")
        elif k is not None:
            raise ValueError(f"k is only for prompt='few-shot', not {prompt!r}")
        self.model = model
        self.prompt = prompt
        self.k = k
        self.prompt_version = prompt_version

    def preprocess(self, text: str) -> str:
        """The raw text: the model reads abbreviations and emoji itself."""
        return text

    def fit(self, train, dev=None):
        """Note the fallback polarity and, for few-shot, choose the examples."""
        general = [r.polarity for r in train if r.polarity is not None]
        if not general:
            raise ValueError("no training review has a GENERAL label")
        self.fallback_polarity_ = Counter(general).most_common(1)[0][0]
        self.examples_ = []
        self.example_ids_ = []
        if self.prompt == "few-shot":
            chosen = select_examples(train, self.k, seed=self.seed)
            self.examples_ = [(self.preprocess(r.text), dict(r.aspects)) for r in chosen]
            self.example_ids_ = [r.id for r in chosen]
        self.client_ = ChatClient(self.model, concurrency=self.concurrency)
        return self

    def predict(self, reviews):
        truncated_before = self.client_.truncated
        answers = self._answers(self.texts(reviews))
        labels = [parse_labels(answer) for answer in answers]
        self.unreadable_ = sum(label is None for label in labels)
        self.truncated_ = self.client_.truncated - truncated_before
        client = self.client_
        print(
            f"{self.model} {self.prompt}: {client.sent} requests sent, {client.cached} from cache, "
            f"{self.truncated_} cut at the token limit, {self.unreadable_} unreadable answers",
            file=sys.stderr,
        )
        predictions = []
        for review, aspects in zip(reviews, labels):
            aspects = aspects or {}
            predictions.append(Prediction(review.id, aspects.get(GENERAL, self.fallback_polarity_), aspects))
        return predictions

    def run_info(self) -> dict:
        """Answers that could not be read or were cut, and the few-shot examples shown.

        `truncated_answers` counts every hop of the three-hop style.
        """
        return {
            "unreadable_answers": self.unreadable_,
            "truncated_answers": self.truncated_,
            "few_shot_examples": self.example_ids_,
        }

    def _answers(self, texts: list[str]) -> list[str]:
        """The model's final JSON answer for each text."""
        if self.prompt == "three-hop":
            return self._three_hop(texts)
        chats = [direct_messages(t, self.examples_) for t in texts]
        return self.client_.complete(chats, desc=self.prompt, **self._options(json=True))

    def _three_hop(self, texts: list[str]) -> list[str]:
        """Ask the three hops in turn, each with the earlier turns; return the last answers."""
        chats = [three_hop_messages(t) for t in texts]
        for hop, step in enumerate(THREE_HOP_STEPS[1:], start=1):
            replies = self.client_.complete(chats, desc=f"three-hop {hop}/3", **self._options(json=False))
            chats = [
                [*chat, {"role": "assistant", "content": reply}, {"role": "user", "content": step}]
                for chat, reply in zip(chats, replies)
            ]
        return self.client_.complete(chats, desc="three-hop 3/3", **self._options(json=True))

    def _options(self, json: bool) -> dict:
        """Request options: greedy sampling, and a JSON schema for JSON answers."""
        options = {"temperature": 0, "max_tokens": JSON_MAX_TOKENS if json else HOP_MAX_TOKENS}
        if json:
            schema = {"name": "aspect_labels", "schema": label_schema(), "strict": True}
            options["response_format"] = {"type": "json_schema", "json_schema": schema}
        if self.model.startswith("Qwen/Qwen3"):
            # Qwen3 thinks before answering unless told not to; a vLLM-only option.
            options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        return options
