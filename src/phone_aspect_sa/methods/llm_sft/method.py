"""Fine-tuned LLM: label each review with a chat model and a trained LoRA adapter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..llm_prompting.client import CACHE_DIR, ROOT, ChatClient
from ..llm_prompting.method import LLMPrompting
from .prompts import messages

CHECKPOINTS_DIR = ROOT / "checkpoints" / "llm-sft"
RUN_FILE = "sft.json"
"""File scripts/sft_train.py writes in a run's folder: its settings and progress."""


class LLMFineTuned(LLMPrompting):
    """Label reviews with a chat model fine-tuned on the train split.

    `fit` does not train: it reads the adapter that scripts/sft_train.py saved
    in checkpoints/llm-sft/<run>/epoch-<epoch>, which scripts/serve_llm.sh
    must be serving. Answers are read as in LLMPrompting, with the same
    fallback polarity, and cached per adapter.
    """

    name = "llm-sft"
    smoke_config = None  # needs a trained adapter and a model server

    def __init__(self, seed: int = 0, run: str = "qwen3-8b-awq-r16", epoch: int = 1) -> None:
        """Store the hyperparameters.

        Args:
            seed: Seed the adapter was trained with.
            run: Name of the training run.
            epoch: Epoch whose adapter to use.
        """
        super().__init__(seed)
        self.run = run
        self.epoch = epoch
        self.model = f"{run}/epoch-{epoch}"  # as serve_llm.sh names it
        self.prompt = "fine-tuned"

    def fit(self, train, dev=None):
        """Read the adapter's training record and note the fallback polarity.

        Raises:
            FileNotFoundError: There is no such adapter.
            ValueError: The adapter was trained on another number of reviews
                or with another seed than this run asks for.
        """
        super().fit(train, dev)
        folder = CHECKPOINTS_DIR / self.run
        weights = folder / f"epoch-{self.epoch}" / "adapter_model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"{weights} not found; train it with scripts/sft_train.py")
        self.training_ = json.loads((folder / RUN_FILE).read_text(encoding="utf-8"))
        for key, value in {"train_size": len(train), "seed": self.seed}.items():
            if self.training_[key] != value:
                raise ValueError(f"{self.run} was trained with {key}={self.training_[key]}, not {value}")
        self.adapter_sha256_ = hashlib.sha256(weights.read_bytes()).hexdigest()
        # Cached per adapter, so training a run again does not reuse old answers.
        cache_dir = CACHE_DIR / "sft" / self.adapter_sha256_[:12]
        self.client_ = ChatClient(self.model, cache_dir=cache_dir, concurrency=self.concurrency)
        return self

    def run_info(self) -> dict:
        """Unreadable and cut answers, the adapter's hash and how it was trained."""
        info = super().run_info()
        del info["few_shot_examples"]
        return {**info, "adapter_sha256": self.adapter_sha256_, "training": self.training_}

    def _answers(self, texts: list[str]) -> list[str]:
        return self.client_.complete([messages(t) for t in texts], desc=self.prompt, **self._options(json=True))

    def _options(self, json: bool) -> dict:
        # The adapter's name does not start with Qwen/Qwen3, but its base model does.
        return {**super()._options(json), "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
