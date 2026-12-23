"""Vietnamese sentiment lexicon baseline (M1, review polarity only).

Lexicon provenance:
    General-purpose Vietnamese sentiment word list compiled from standard public
    Vietnamese sentiment resources (VietSentiWordNet / VnSentWordNet, Vu & Park 2014;
    UIT-VSMEC emotion/sentiment vocabulary) and standard Vietnamese descriptive
    adjectives/verbs. It is NOT derived from UIT-ViSFD dev or test labels.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from ..base import BaseMethod
from ..data import Review
from ..predictions import Prediction

_TOKEN_RE = re.compile(r"[^\W\d_]+(?:_[^\W\d_]+)*", re.UNICODE)

# Standard public Vietnamese positive words & multi-word expressions (lowercased).
# Multi-word phrases use spaces; when pyvi tokenization is enabled they also match
# underscore-joined forms.
POSITIVE_WORDS: frozenset[str] = frozenset(
    {
        "tốt",
        "đẹp",
        "hay",
        "ngon",
        "ok",
        "oke",
        "okela",
        "ổn",
        "mượt",
        "nhanh",
        "bền",
        "rẻ",
        "thích",
        "yêu",
        "tuyệt",
        "tuyệt vời",
        "xuất sắc",
        "hoàn hảo",
        "hài lòng",
        "ưng",
        "ưng ý",
        "xịn",
        "chất",
        "chất lượng",
        "chuẩn",
        "nét",
        "sáng",
        "rõ",
        "êm",
        "mát",
        "trâu",
        "khỏe",
        "mạnh",
        "nhạy",
        "tiện",
        "tiện lợi",
        "sang",
        "sang trọng",
        "gọn",
        "nhẹ",
        "chắc",
        "chắc chắn",
        "cẩn thận",
        "nhiệt tình",
        "thân thiện",
        "chu đáo",
        "uy tín",
        "chính hãng",
        "đáng",
        "đáng tiền",
        "hợp lý",
        "phù hợp",
        "vừa ý",
        "ấn tượng",
        "tuyệt hảo",
        "đỉnh",
        "phê",
        "sướng",
        "vui",
        "thoải mái",
        "an tâm",
        "yên tâm",
        "tin tưởng",
        "cảm ơn",
        "ủng hộ",
        "khuyên",
        "giới thiệu",
        "tạm ổn",
        "khá",
        "khá tốt",
        "rất tốt",
        "quá tốt",
        "siêu",
        "cực",
        "hữu ích",
        "dễ",
        "dễ dùng",
        "bắt mắt",
        "tinh tế",
        "cao cấp",
        "chuyên nghiệp",
        "miễn chê",
        "không chê",
    }
)

NEGATIVE_WORDS: frozenset[str] = frozenset(
    {
        "kém",
        "tệ",
        "xấu",
        "dở",
        "chán",
        "lag",
        "giật",
        "đơ",
        "chậm",
        "yếu",
        "nóng",
        "đắt",
        "mắc",
        "lỗi",
        "hỏng",
        "hư",
        "mờ",
        "rè",
        "tụt",
        "hao",
        "chai",
        "thất vọng",
        "bực",
        "bực mình",
        "khó chịu",
        "phiền",
        "sập",
        "sọc",
        "ám",
        "nứt",
        "vỡ",
        "trầy",
        "xước",
        "móp",
        "cũ",
        "nhái",
        "giả",
        "lừa",
        "lừa đảo",
        "phí",
        "phí tiền",
        "uổng",
        "tiếc",
        "chê",
        "ghét",
        "sợ",
        "ngán",
        "tồi",
        "tồi tệ",
        "kinh khủng",
        "khủng khiếp",
        "thảm họa",
        "vô dụng",
        "vô trách nhiệm",
        "thờ ơ",
        "cọc",
        "cộc",
        "thô lỗ",
        "lâu",
        "trễ",
        "muộn",
        "sai",
        "thiếu",
        "mất",
        "hết",
        "cạn",
        "nặng",
        "cứng",
        "rít",
        "nhòe",
        "chói",
        "tối",
        "ồn",
        "loạn",
        "lỗi thời",
        "bất tiện",
        "rắc rối",
        "khó",
        "khó dùng",
        "hối hận",
        "không ổn",
        "không thích",
        "không hài lòng",
        "không đáng",
        "tạm biệt",
        "tránh",
    }
)

NEGATION_WORDS: frozenset[str] = frozenset(
    {"không", "ko", "k", "kg", "khong", "chẳng", "chả", "chưa", "ít", "đâu"}
)

_POS_PHRASES = tuple(sorted((w for w in POSITIVE_WORDS if " " in w), key=len, reverse=True))
_NEG_PHRASES = tuple(sorted((w for w in NEGATIVE_WORDS if " " in w), key=len, reverse=True))
_POS_UNIGRAMS = frozenset(w for w in POSITIVE_WORDS if " " not in w)
_NEG_UNIGRAMS = frozenset(w for w in NEGATIVE_WORDS if " " not in w)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class SentimentLexiconMethod(BaseMethod):
    """Rule-based Vietnamese sentiment lexicon baseline (M1, T1 only)."""

    name = "lexicon"
    uses_star = False
    polarity_source = "positive minus negative Vietnamese sentiment lexicon word count"

    def __init__(
        self,
        seed: int = 0,
        neutral_margin: int = 0,
        handle_negation: bool = True,
        negation_window: int = 2,
    ) -> None:
        super().__init__(seed)
        self.neutral_margin = neutral_margin
        self.handle_negation = handle_negation
        self.negation_window = negation_window

    def score_text(self, text: str) -> int:
        """Compute net sentiment score (positive - negative hits) for one review."""
        lowered = " ".join(text.lower().split())
        score = 0

        # Match multi-word phrases first and mask them out so unigrams do not double-count.
        for phrase in _POS_PHRASES:
            if phrase in lowered:
                count = lowered.count(phrase)
                score += count
                lowered = lowered.replace(phrase, " ")
        for phrase in _NEG_PHRASES:
            if phrase in lowered:
                count = lowered.count(phrase)
                score -= count
                lowered = lowered.replace(phrase, " ")

        tokens = _tokenize(lowered)
        neg_countdown = 0
        for tok in tokens:
            if self.handle_negation and tok in NEGATION_WORDS:
                neg_countdown = self.negation_window
                continue

            val = 0
            if tok in _POS_UNIGRAMS:
                val = 1
            elif tok in _NEG_UNIGRAMS:
                val = -1

            if val != 0:
                if neg_countdown > 0:
                    val = -val
                    neg_countdown = 0
                score += val
            elif neg_countdown > 0:
                neg_countdown -= 1

        return score

    def predict(self, reviews: Sequence[Review]) -> list[Prediction]:
        preds: list[Prediction] = []
        for review in reviews:
            s = self.score_text(self.preprocess(review.text))
            if s > self.neutral_margin:
                polarity = "positive"
            elif s < -self.neutral_margin:
                polarity = "negative"
            else:
                polarity = "neutral"
            preds.append(Prediction(id=review.id, polarity=polarity, aspects=None))
        return preds
