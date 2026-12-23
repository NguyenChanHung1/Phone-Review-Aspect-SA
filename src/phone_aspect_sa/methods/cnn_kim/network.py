"""The PyTorch part of KimCNN: the network and its loss. Needs the `cnn` extra."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from ...labels import ASPECT_STATES, ASPECTS, POLARITIES


class Network(nn.Module):
    """Kim (2014) CNN with one polarity head and one 4-state head per aspect.

    tokens -> embedding -> for each filter size: convolution, ReLU, max over
    time -> concatenate -> dropout -> two linear heads. Both heads share the
    convolution features, so the review polarity and the aspects train one
    network together.
    """

    def __init__(
        self, vocab_size: int, emb_dim: int, filter_sizes: Sequence[int], n_filters: int, dropout: float
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(emb_dim, n_filters, k) for k in filter_sizes)
        self.dropout = nn.Dropout(dropout)
        features = n_filters * len(filter_sizes)
        self.polarity = nn.Linear(features, len(POLARITIES))
        self.aspects = nn.Linear(features, len(ASPECTS) * len(ASPECT_STATES))

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return logits: polarity (batch, 3) and aspects (batch, 10, 4)."""
        x = self.embedding(ids).transpose(1, 2)  # (batch, emb_dim, max_len)
        h = torch.cat([F.relu(conv(x)).amax(dim=2) for conv in self.convs], dim=1)
        h = self.dropout(h)
        return self.polarity(h), self.aspects(h).view(-1, len(ASPECTS), len(ASPECT_STATES))


def weighted_nll(logits: torch.Tensor, y: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Weighted cross-entropy, averaged by the weights; targets of -1 are skipped.

    Args:
        logits: (..., C) scores.
        y: (...) class codes, or -1 for no label (a review without GENERAL).
        weight: (..., C) weight of each class, broadcast against logits, e.g.
            (C,) for the polarity or (10, C) for one row per aspect.

    Returns:
        A scalar: sum of weight * negative log-likelihood over the labelled
        targets, divided by the sum of their weights; 0 if there are none.
    """
    keep = y >= 0
    w = weight.expand_as(logits).gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1) * keep
    nll = -F.log_softmax(logits, dim=-1).gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    total = w.sum()
    return (w * nll).sum() / total if total > 0 else logits.sum() * 0.0
