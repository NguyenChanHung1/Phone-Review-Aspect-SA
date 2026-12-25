"""What ViT5 reads and writes, shared by training and prediction.

The answer lists only the aspects the review evaluates, on one line:

    BATTERY: positive; PRICE: neutral

ViT5's tokenizer limits the format. It has no "=", "{", "|" or "#" (they
become <unk>) and it turns a line break into a space, so a model can never
write an answer that needs them. `check_tokenizer` makes sure of this before
training starts.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Mapping, Sequence

from ...labels import ASPECTS, NONE, POLARITIES

PROMPTS: tuple[str, ...] = ("review", "definition", "examples")
"""The three inputs: the review alone; after the task definition; after the
definition and two labelled examples."""

EXAMPLE_IDS: tuple[str, ...] = ("train-00160", "train-00646")
"""The two training reviews shown by the "examples" input. Together they have
the three polarities, one review with GENERAL and one without."""

MAX_REVIEW_TOKENS = 256
"""Longer reviews are cut, at the same length for the three inputs."""

DEFINITION = (
    "Nhiệm vụ: đọc một đánh giá điện thoại và tìm các khía cạnh được đánh giá, kèm cảm xúc của từng khía cạnh. "
    "Các khía cạnh: SCREEN: màn hình; CAMERA: chụp ảnh, quay phim; "
    "FEATURES: vân tay, khuôn mặt, cảm ứng, wifi, sóng, loa; BATTERY: pin, sạc; "
    "PERFORMANCE: tốc độ, độ mượt, chơi game, nóng máy, phần mềm; STORAGE: bộ nhớ trong, thẻ nhớ; "
    "DESIGN: kiểu dáng, chất liệu, màu sắc; PRICE: giá; GENERAL: nhận xét chung về máy; "
    "SER&ACC: nhân viên, giao hàng, bảo hành, phụ kiện. "
    "Cảm xúc: positive là khen, negative là chê, neutral là nhắc đến mà không khen chê rõ ràng. "
    "Chỉ ghi các khía cạnh được nhắc đến; nếu không có thì ghi none."
)
"""The task definition, in Vietnamese like the reviews ViT5 was pretrained on."""


def format_answer(aspects: Mapping[str, str]) -> str:
    """Write aspect labels as the answer the model learns, aspects in ASPECTS order."""
    return "; ".join(f"{a}: {aspects[a]}" for a in ASPECTS if a in aspects) or NONE


def parse_answer(answer: str) -> tuple[dict[str, str], bool]:
    """Read an answer.

    Args:
        answer: The text the model wrote.

    Returns:
        A pair (aspects, readable). readable is False when any part of the
        answer is not a valid "ASPECT: polarity" item or names an aspect
        twice; aspects then holds the items that are valid, the first one for
        an aspect named twice.
    """
    answer = answer.strip()
    if answer == NONE:
        return {}, True
    aspects: dict[str, str] = {}
    readable = True
    for item in answer.split(";"):
        aspect, _, polarity = (part.strip() for part in item.partition(":"))
        if aspect not in ASPECTS or polarity not in POLARITIES or aspect in aspects:
            readable = False
            continue
        aspects[aspect] = polarity
    return aspects, readable


def build_input(prompt: str, text: str, examples: Sequence[tuple[str, Mapping[str, str]]] = ()) -> str:
    """Build the input for one review.

    Accents typed as separate characters are joined to their letter (Unicode
    NFC). About 3% of the reviews have them, and the tokenizer reads such an
    accent as <unk>.

    Args:
        prompt: One of PROMPTS.
        text: The review text.
        examples: (text, aspects) of the reviews to show; used by "examples".

    Returns:
        The text the encoder reads.

    Raises:
        ValueError: Unknown prompt, or "examples" without any.
    """
    text = unicodedata.normalize("NFC", text)
    if prompt == "review":
        return text
    if prompt == "definition":
        return f"{DEFINITION} Đánh giá: {text} Kết quả:"
    if prompt == "examples":
        if not examples:
            raise ValueError('the "examples" input needs labelled examples')
        shown = " ".join(
            f"Ví dụ {i}: Đánh giá: {unicodedata.normalize('NFC', t)} Kết quả: {format_answer(a)}."
            for i, (t, a) in enumerate(examples, start=1)
        )
        return f"{DEFINITION} {shown} Đánh giá: {text} Kết quả:"
    raise ValueError(f"prompt must be one of {PROMPTS}, not {prompt!r}")


def check_tokenizer(tokenizer, answers: Iterable[str]) -> None:
    """Make sure the model can write every answer.

    Args:
        tokenizer: The model's tokenizer.
        answers: Answers from `format_answer`.

    Raises:
        ValueError: An answer changes when it is tokenized and decoded.
    """
    for answer in sorted(set(answers)):
        ids = tokenizer(answer)["input_ids"]
        back = tokenizer.decode(ids, skip_special_tokens=True)
        if back != answer:
            raise ValueError(f"the tokenizer cannot write {answer!r}: it gives back {back!r}")
