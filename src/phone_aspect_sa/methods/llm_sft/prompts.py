"""The prompt of the fine-tuned model, shared by training and prediction.

It is much shorter than the zero-shot prompt: the model learns the annotation
rules from the training labels, and a short prompt trains faster.
"""

from __future__ import annotations

from collections.abc import Mapping

from ...labels import ASPECTS
from ..llm_prompting.prompts import format_labels

IGNORE_INDEX = -100
"""Label of the tokens the training loss skips."""

SYSTEM = (
    "Label the aspect sentiment of a Vietnamese smartphone review. Answer with a JSON object "
    f'that maps each of {", ".join(ASPECTS)} to "none", "positive", "neutral" or "negative".'
)


def messages(text: str) -> list[dict]:
    """Chat messages that ask for the labels of one review."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Review: {text}"}]


def training_example(tokenizer, text: str, aspects: Mapping[str, str]) -> dict[str, list[int]]:
    """Tokenize a labelled review for training.

    The prompt is built as the server builds it at prediction time (thinking
    off), and the loss covers only the answer and its end-of-turn token.

    Args:
        tokenizer: Tokenizer with a Qwen3 chat template.
        text: The review text.
        aspects: Its gold aspect labels.

    Returns:
        {"input_ids", "labels"}, lists of the same length; labels are
        IGNORE_INDEX over the prompt.
    """
    prompt = tokenizer.apply_chat_template(
        messages(text), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(format_labels(aspects) + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    return {"input_ids": prompt_ids + answer_ids, "labels": [IGNORE_INDEX] * len(prompt_ids) + answer_ids}
