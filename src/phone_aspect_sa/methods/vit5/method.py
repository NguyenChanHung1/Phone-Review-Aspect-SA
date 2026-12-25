"""Fine-tuned ViT5: write the aspects of each review and their polarity as text."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from collections.abc import Sequence

from ...base import BaseMethod
from ...data import Review
from ...labels import GENERAL
from ...predictions import Prediction
from ..llm_prompting.client import ROOT
from .prompts import EXAMPLE_IDS, MAX_REVIEW_TOKENS, PROMPTS, build_input, parse_answer

CHECKPOINTS_DIR = ROOT / "checkpoints" / "vit5"
RUN_FILE = "run.json"
"""File scripts/vit5_train.py writes in a run's folder: its settings and progress."""
WEIGHTS = "best"
"""Folder of a run that holds the model of its best epoch on dev."""
MAX_ANSWER_TOKENS = 128


class ViT5(BaseMethod):
    """Label reviews with a ViT5 fine-tuned on the train split.

    `fit` does not train: it loads the model that scripts/vit5_train.py saved
    in checkpoints/vit5/<prompt>-seed<seed>/best. Decoding is greedy.

    - Aspects: the valid items of the answer.
    - Review polarity: the polarity of GENERAL in the answer; without one, the
      most common GENERAL polarity in train, as for the LLMs.
    """

    name = "vit5"
    polarity_source = "its own GENERAL prediction, else the most common GENERAL polarity in train"
    smoke_config = None  # needs a trained model

    def __init__(self, seed: int = 0, prompt: str = "review") -> None:
        """Store the hyperparameters.

        Args:
            seed: Seed the model was trained with.
            prompt: The input it was trained with, one of prompts.PROMPTS.

        Raises:
            ValueError: Unknown prompt.
        """
        super().__init__(seed)
        if prompt not in PROMPTS:
            raise ValueError(f"prompt must be one of {PROMPTS}, not {prompt!r}")
        self.prompt = prompt

    def preprocess(self, text: str) -> str:
        """Keep the raw text: ViT5 has its own tokenizer."""
        return text

    def fit(self, train, dev=None):
        """Load the trained model, the examples and the fallback polarity.

        Raises:
            FileNotFoundError: No model was trained with this input and seed.
            ValueError: It was trained on another number of reviews.
        """
        folder = run_folder(self.prompt, self.seed)
        weights = folder / WEIGHTS / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"{weights} not found; train it with scripts/vit5_train.py --prompt {self.prompt}")
        self.training_ = json.loads((folder / RUN_FILE).read_text(encoding="utf-8"))
        if self.training_["train_size"] != len(train):
            raise ValueError(f"{folder.name} was trained on {self.training_['train_size']} reviews, not {len(train)}")
        self.fallback_ = fallback_polarity(train)
        self.examples_ = find_examples(train) if self.prompt == "examples" else []
        self.weights_sha256_ = hashlib.sha256(weights.read_bytes()).hexdigest()
        self.model_, self.tokenizer_ = load_model(folder / WEIGHTS)
        return self

    def predict(self, reviews: Sequence[Review]) -> list[Prediction]:
        """Label every review; see the class for how answers are read."""
        answers = write_answers(self.model_, self.tokenizer_, self.prompt, self.texts(reviews), self.examples_)
        preds, self.unreadable_ = read_answers(reviews, answers, self.fallback_)
        print(f"{self.unreadable_} of {len(reviews)} answers could not be read in full", file=sys.stderr)
        return preds

    def run_info(self) -> dict:
        """Answers that could not be read in full, the model's hash and how it was trained."""
        return {
            "unreadable_answers": self.unreadable_,
            "fallback_polarity": self.fallback_,
            "weights_sha256": self.weights_sha256_,
            "training": self.training_,
        }


def run_folder(prompt: str, seed: int):
    """Folder of one training run."""
    return CHECKPOINTS_DIR / f"{prompt}-seed{seed}"


def fallback_polarity(train: Sequence[Review]) -> str:
    """The most common GENERAL polarity in train."""
    return Counter(r.aspects[GENERAL] for r in train if GENERAL in r.aspects).most_common(1)[0][0]


def find_examples(train: Sequence[Review]) -> list[tuple[str, dict]]:
    """Text and labels of the reviews in EXAMPLE_IDS, in that order."""
    by_id = {r.id: r for r in train}
    return [(by_id[i].text, dict(by_id[i].aspects)) for i in EXAMPLE_IDS]


def read_answers(reviews: Sequence[Review], answers: Sequence[str], fallback: str) -> tuple[list[Prediction], int]:
    """Turn answers into predictions; also count the answers that could not be read in full."""
    preds, unreadable = [], 0
    for review, answer in zip(reviews, answers, strict=True):
        aspects, readable = parse_answer(answer)
        unreadable += not readable
        preds.append(Prediction(id=review.id, polarity=aspects.get(GENERAL, fallback), aspects=aspects))
    return preds, unreadable


def load_model(path):
    """Load a model and its tokenizer, on the GPU when there is one."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model = AutoModelForSeq2SeqLM.from_pretrained(path, torch_dtype=torch.float32)
    return model.to("cuda" if torch.cuda.is_available() else "cpu").eval(), AutoTokenizer.from_pretrained(path)


def encode_inputs(tokenizer, prompt: str, texts: Sequence[str], examples) -> list[list[int]]:
    """Token ids of the inputs. A long review is cut, never the instructions after it."""
    inputs = []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) > MAX_REVIEW_TOKENS:
            text = tokenizer.decode(ids[:MAX_REVIEW_TOKENS], skip_special_tokens=True)
        inputs.append(tokenizer(build_input(prompt, text, examples))["input_ids"])
    return inputs


def write_answers(model, tokenizer, prompt: str, texts: Sequence[str], examples, batch_size: int = 32) -> list[str]:
    """Let the model write the answer for each text, greedily."""
    import torch

    inputs = encode_inputs(tokenizer, prompt, texts, examples)
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i]))  # similar lengths together: less padding
    answers = [""] * len(inputs)
    device = model.device
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for start in range(0, len(order), batch_size):
            rows = order[start : start + batch_size]
            batch = tokenizer.pad({"input_ids": [inputs[i] for i in rows]}, return_tensors="pt").to(device)
            output = model.generate(**batch, max_new_tokens=MAX_ANSWER_TOKENS, do_sample=False, num_beams=1)
            for i, answer in zip(rows, tokenizer.batch_decode(output, skip_special_tokens=True)):
                answers[i] = answer
    return answers
