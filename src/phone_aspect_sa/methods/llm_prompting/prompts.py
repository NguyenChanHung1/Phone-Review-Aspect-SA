"""Prompts for labelling aspect sentiment with a chat LLM.

Three prompt styles:

- "zero-shot": instructions, then the review; the model answers in JSON.
- "few-shot": the same, with k labelled train reviews as earlier chat turns.
- "three-hop": chain of thought in three turns, after Fei et al. (2023):
  which aspects are evaluated, what opinion is held on each, then the
  polarities in JSON.

Every style ends with a JSON object that gives each of the 10 aspects one of
"none", "positive", "neutral" or "negative" (see `label_schema`).
Instructions are in English; review text stays in Vietnamese.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np

from ...data import Review
from ...labels import ASPECT_STATES, ASPECTS, NONE, POLARITIES

PROMPT_VERSION = 1
"""Bump when any prompt text changes, so results of different prompts are not mixed."""

PROMPT_STYLES = ("zero-shot", "few-shot", "three-hop")

ASPECT_GUIDE: dict[str, str] = {
    "SCREEN": "display quality, brightness, colours, size, resolution",
    "CAMERA": "photos and videos, front and rear cameras, night shots, zoom",
    "FEATURES": "fingerprint and face unlock, touch response, Wi-Fi, mobile signal, "
    "4G, SIM slots, speakers and sound, stylus, other functions",
    "BATTERY": "battery life and charging",
    "PERFORMANCE": "speed, smoothness, lag, freezing, games, chip, RAM, heating, "
    "operating system and software",
    "STORAGE": "internal storage (ROM), memory card",
    "DESIGN": "look, build, materials, thickness, weight, colour options",
    "PRICE": "price and value for money",
    "GENERAL": "the reviewer's overall opinion of the phone, e.g. 'máy tốt', "
    "'rất hài lòng', 'tạm ổn'",
    "SER&ACC": "the shop and its staff, delivery, warranty, promotions, "
    "accessories such as chargers and earphones",
}

_GUIDE = "\n".join(f"- {aspect}: {ASPECT_GUIDE[aspect]}" for aspect in ASPECTS)

_TASK = f"""You label Vietnamese reviews of smartphones sold by an online shop.

For each aspect below, decide whether the review evaluates it and, if so, \
with which sentiment.

Aspects:
{_GUIDE}

Rules:
- positive or negative: the review expresses that opinion about the aspect.
- neutral: the aspect is mentioned without a clear opinion, or with mixed \
opinions, e.g. a plain mention of the price or 'tiền nào của đó'.
- none: the review does not mention the aspect.
- Mark GENERAL only if the reviewer states an overall opinion of the phone; \
do not infer it from the other aspects.
- A review that only asks a question evaluates no aspect."""

_JSON_FORMAT = (
    "Answer with a JSON object that maps every aspect to one of "
    '"none", "positive", "neutral", "negative".'
)

SYSTEM_DIRECT = f"{_TASK}\n\n{_JSON_FORMAT}"
"""System message of the zero-shot and few-shot styles."""

SYSTEM_THREE_HOP = f"{_TASK}\n\nYou will work in three steps; answer each step when asked."
"""System message of the three-hop style."""

THREE_HOP_STEPS: tuple[str, str, str] = (
    "Step 1: Which of the aspects does the review evaluate? For each one, "
    "quote the words that refer to it.",
    "Step 2: For each of those aspects, what opinion does the reviewer hold? "
    "Explain briefly.",
    f"Step 3: Based on your answers, give the sentiment of every aspect. {_JSON_FORMAT}",
)
"""The question of each hop. The first is sent with the review."""


def label_schema() -> dict:
    """JSON schema of the answer: every aspect, each with one state.

    Servers that support structured output (vLLM, OpenAI) use it to force a
    valid answer.
    """
    return {
        "type": "object",
        "properties": {aspect: {"type": "string", "enum": list(ASPECT_STATES)} for aspect in ASPECTS},
        "required": list(ASPECTS),
        "additionalProperties": False,
    }


def format_labels(aspects: Mapping[str, str]) -> str:
    """Write gold aspect labels as the answer the model should give.

    >>> format_labels({"CAMERA": "negative"})[:47]
    '{"SCREEN": "none", "CAMERA": "negative", "FEATU'
    """
    return json.dumps({aspect: aspects.get(aspect, NONE) for aspect in ASPECTS}, ensure_ascii=False)


def parse_labels(answer: str) -> dict[str, str] | None:
    """Read the model's JSON answer as aspect labels.

    Text around the JSON object, such as a ```json fence or a <think> block,
    is ignored. Aspect names match case-insensitively; unknown aspects, and
    states other than the 3 polarities, count as none.

    >>> parse_labels('```json\\n{"camera": "Negative", "PRICE": "none"}\\n```')
    {'CAMERA': 'negative'}

    Returns:
        The polarity of each aspect the answer marks, or None when the answer
        holds no JSON object.
    """
    answer = _THINK.sub("", answer)
    start, end = answer.find("{"), answer.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data = json.loads(answer[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    labels = {}
    for key, value in data.items():
        aspect = _ASPECT_NAMES.get(str(key).strip().upper())
        state = value.strip().lower() if isinstance(value, str) else None
        if aspect and state in POLARITIES:
            labels[aspect] = state
    return labels


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_ASPECT_NAMES = {aspect.upper(): aspect for aspect in ASPECTS}


def _review(text: str) -> str:
    return f"Review: {text}"


def direct_messages(text: str, examples: Sequence[tuple[str, Mapping[str, str]]] = ()) -> list[dict]:
    """Chat messages of the zero-shot style, or few-shot when examples are given.

    Each example becomes a user turn with its text and an assistant turn with
    its labels, before the review to label.

    Args:
        text: The review to label.
        examples: (text, aspects) pairs of labelled train reviews.

    Returns:
        Messages in the OpenAI chat format.
    """
    messages = [{"role": "system", "content": SYSTEM_DIRECT}]
    for example_text, aspects in examples:
        messages.append({"role": "user", "content": _review(example_text)})
        messages.append({"role": "assistant", "content": format_labels(aspects)})
    messages.append({"role": "user", "content": _review(text)})
    return messages


def three_hop_messages(text: str) -> list[dict]:
    """Chat messages of the first hop of the three-hop style.

    The caller sends these, appends the model's reply as an assistant turn and
    THREE_HOP_STEPS[1] as a user turn, sends again, and does the same with
    THREE_HOP_STEPS[2]. Only the last reply is JSON.
    """
    return [
        {"role": "system", "content": SYSTEM_THREE_HOP},
        {"role": "user", "content": f"{_review(text)}\n\n{THREE_HOP_STEPS[0]}"},
    ]


def select_examples(train: Sequence[Review], k: int, seed: int = 0, max_chars: int = 250) -> list[Review]:
    """Choose k labelled train reviews as few-shot examples.

    How it works:

    1. Keep reviews that have at least one aspect and at most max_chars
       characters, so the prompt stays short.
    2. Shuffle them with the seed.
    3. Take reviews one at a time: find the rarest aspect-polarity pair not
       yet shown (e.g. STORAGE#neutral) and take the earliest review in the
       shuffle that has it. Once no remaining review adds a new pair, take
       the rest in shuffled order.

    Rare pairs are shown early, yet each example is an ordinary review, so
    the examples have about as many aspects as a typical review. Taking the
    review that adds the most new pairs would cover more pairs, but favours
    long reviews with many aspects, which pushes the model to over-label.

    The order does not depend on k, so a smaller k gives the first examples
    of a larger k.

    Args:
        train: Labelled reviews, the pool to choose from.
        k: Number of examples.
        seed: Seed of the shuffle.
        max_chars: Longest review text allowed as an example.

    Returns:
        k reviews, in the order to show them.

    Raises:
        ValueError: k is negative or larger than the pool.
    """
    pool = [r for r in train if r.aspects and len(r.text) <= max_chars]
    if not 0 <= k <= len(pool):
        raise ValueError(f"k must be between 0 and {len(pool)} (reviews with aspects and at most {max_chars} characters), got {k}")
    counts = Counter(pair for r in pool for pair in r.aspects.items())
    # Rarest first; ties broken by aspect and polarity order, not by data order.
    rarest_first = sorted(counts, key=lambda p: (counts[p], ASPECTS.index(p[0]), POLARITIES.index(p[1])))
    order = np.random.RandomState(seed).permutation(len(pool))
    remaining = [pool[i] for i in order]
    shown: set[tuple[str, str]] = set()
    chosen: list[Review] = []
    while len(chosen) < k:
        index = 0  # nothing new left to show: earliest in the shuffle
        for pair in rarest_first:
            if pair in shown:
                continue
            match = next((i for i, r in enumerate(remaining) if pair in r.aspects.items()), None)
            if match is not None:
                index = match
                break
        review = remaining.pop(index)
        shown |= set(review.aspects.items())
        chosen.append(review)
    return chosen
