"""CNN for sentence classification (Kim, 2014), the neural supervised baseline (M4).

The CNN-rand variant: word embeddings start random and are learned with the
rest of the network, as no Vietnamese word vectors are used. One network
predicts both tasks (see network.py):

- the review polarity, 3 classes, trained on the reviews with a GENERAL label;
- each of the 10 aspects, 4 states, "none" and the 3 polarities, trained on
  all reviews, as in tfidf-logreg.

Training stops early on the dev pair macro-F1, the tuning metric, and keeps
the weights of the best epoch. `predict` returns probabilities, so the runner
also scores PR-AUC.

PyTorch is imported inside the methods only, so the package and every other
method work without the `cnn` extra (`uv sync --extra cnn`).
"""

from __future__ import annotations

import importlib.util
import math
import re
import time
from collections import Counter
from collections.abc import Sequence

import numpy as np

from ...base import BaseMethod
from ...data import Review
from ...labels import ASPECT_STATES, POLARITIES, encode_aspects, encode_polarity
from ...metrics import score
from ...predictions import to_predictions

PAD, UNK = 0, 1
"""Token ids of padding and of words not in the vocabulary."""

_TOKEN = re.compile(r"\w+|[^\w\s]+")


def tokenize(text: str) -> list[str]:
    """Split a normalized text into words and runs of punctuation.

    "máy ok,pin trâu :((" gives ["máy", "ok", ",", "pin", "trâu", ":(("], so
    emoticons, which `preprocess.normalize` has spaced out, stay one token.
    Vietnamese is not word-segmented here: each syllable is a token.
    """
    return _TOKEN.findall(text)


def class_weights(y: np.ndarray, n_classes: int, balanced: bool) -> np.ndarray:
    """Weight of each class in the loss, per column of y.

    Args:
        y: (n,) or (n, k) class codes; -1 means no label and is not counted.
        n_classes: Number of classes.
        balanced: Weight classes inversely to their frequency, as scikit-learn's
            class_weight="balanced": n / (classes present * count). Otherwise 1.

    Returns:
        (n_classes,) for 1-D y, else (k, n_classes). A class absent from a
        column gets weight 0; it has no targets to weigh.
    """
    columns = y[:, None] if y.ndim == 1 else y
    out = np.zeros((columns.shape[1], n_classes))
    for j in range(columns.shape[1]):
        codes = columns[:, j][columns[:, j] >= 0]
        counts = np.bincount(codes, minlength=n_classes).astype(float)
        present = counts > 0
        out[j, present] = len(codes) / (present.sum() * counts[present]) if balanced else 1.0
    return out[0] if y.ndim == 1 else out


class KimCNN(BaseMethod):
    """Convolutions over word embeddings with max-over-time pooling (Kim, 2014).

    Args:
        seed: Random seed of the initial weights, the batch order and dropout.
        emb_dim: Size of the word embeddings.
        filter_sizes: Window widths of the convolutions, in tokens.
        n_filters: Filters per window width.
        dropout: Dropout rate on the pooled features.
        lr: Learning rate of Adam.
        batch_size: Reviews per training step.
        max_epochs: Most passes over the training split.
        patience: Stop after this many epochs without a better dev pair
            macro-F1. Not used without dev, which trains for max_epochs.
        min_freq: Words found fewer times in train become the unknown token.
        max_len: Tokens kept per review; 99% of training reviews have at most
            123. Every review is padded to this length, so a prediction does
            not depend on the other reviews in its batch.
        balanced: Weight classes inversely to their frequency in the loss, so
            that rare ones such as neutral are not ignored.
    """

    name = "cnn-kim"
    polarity_source = "polarity head of the shared CNN, trained on the reviews with a GENERAL label"
    smoke_config = (
        {"emb_dim": 8, "filter_sizes": [2, 3], "n_filters": 2, "max_epochs": 2, "min_freq": 1}
        if importlib.util.find_spec("torch")
        else None  # needs the cnn extra
    )
    predict_batch_size = 256
    """Reviews per forward pass when predicting. Not a hyperparameter: it does not change the outputs."""

    def __init__(
        self,
        seed: int = 0,
        emb_dim: int = 300,
        filter_sizes: Sequence[int] = (3, 4, 5),
        n_filters: int = 100,
        dropout: float = 0.5,
        lr: float = 1e-3,
        batch_size: int = 50,
        max_epochs: int = 30,
        patience: int = 5,
        min_freq: int = 2,
        max_len: int = 128,
        balanced: bool = True,
    ) -> None:
        super().__init__(seed)
        self.emb_dim = emb_dim
        self.filter_sizes = filter_sizes
        self.n_filters = n_filters
        self.dropout = dropout
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.min_freq = min_freq
        self.max_len = max_len
        self.balanced = balanced

    def fit(self, train: Sequence[Review], dev: Sequence[Review] | None = None) -> KimCNN:
        import torch

        from .network import Network, weighted_nll

        if self.max_len < max(self.filter_sizes):
            raise ValueError(f"max_len {self.max_len} is shorter than the widest filter {max(self.filter_sizes)}")
        start = time.perf_counter()
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        tokens = [tokenize(t) for t in self.texts(train)]
        counts = Counter(tok for toks in tokens for tok in toks)
        words = sorted(w for w, c in counts.items() if c >= self.min_freq)
        self.vocab_ = {w: i for i, w in enumerate(words, start=2)}

        X = torch.as_tensor(self._ids(tokens))
        y_pol = encode_polarity(train)
        y_asp = encode_aspects(train)
        w_pol = torch.tensor(class_weights(y_pol, len(POLARITIES), self.balanced), dtype=torch.float32)
        w_asp = torch.tensor(class_weights(y_asp, len(ASPECT_STATES), self.balanced), dtype=torch.float32)
        w_pol, w_asp = w_pol.to(self.device_), w_asp.to(self.device_)
        y_pol, y_asp = torch.as_tensor(y_pol), torch.as_tensor(y_asp)
        if dev is not None:
            X_dev = self._ids([tokenize(t) for t in self.texts(dev)])
            y_pol_dev = torch.as_tensor(encode_polarity(dev)).to(self.device_)
            y_asp_dev = torch.as_tensor(encode_aspects(dev)).to(self.device_)

        torch.manual_seed(self.seed)
        order = torch.Generator().manual_seed(self.seed)
        self.net_ = Network(len(self.vocab_) + 2, self.emb_dim, self.filter_sizes, self.n_filters, self.dropout)
        self.net_.to(self.device_)
        optimizer = torch.optim.Adam(self.net_.parameters(), lr=self.lr)

        self.history_: list[dict] = []
        best_f1, best_state, self.best_epoch_, waited = -math.inf, None, None, 0
        for epoch in range(1, self.max_epochs + 1):
            epoch_start = time.perf_counter()
            self.net_.train()
            total = 0.0
            for idx in torch.randperm(len(X), generator=order).split(self.batch_size):
                pol, asp = self.net_(X[idx].to(self.device_))
                loss = weighted_nll(pol, y_pol[idx].to(self.device_), w_pol)
                loss = loss + weighted_nll(asp, y_asp[idx].to(self.device_), w_asp)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(idx)
            row = {"epoch": epoch, "train_loss": round(total / len(X), 5)}

            if dev is not None:
                pol, asp = self._logits(X_dev)
                dev_loss = weighted_nll(pol, y_pol_dev, w_pol) + weighted_nll(asp, y_asp_dev, w_asp)
                headline = score(dev, to_predictions(dev, *self._proba(pol, asp)))["headline"]
                f1 = headline["pair_macro_f1"] or 0.0
                row["dev_loss"] = round(dev_loss.item(), 5)
                for key in ("polarity_macro_f1", "aspect_macro_f1", "pair_macro_f1"):
                    row[f"dev_{key}"] = None if headline[key] is None else round(headline[key], 5)
                if f1 > best_f1:
                    best_f1, self.best_epoch_, waited = f1, epoch, 0
                    best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
                else:
                    waited += 1
            row["seconds"] = round(time.perf_counter() - epoch_start, 2)
            self.history_.append(row)
            if dev is not None and waited >= self.patience:
                break

        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.train_seconds_ = round(time.perf_counter() - start, 1)
        return self

    def predict(self, reviews: Sequence[Review]) -> dict:
        ids = self._ids([tokenize(t) for t in self.texts(reviews)])
        P_pol, labels, P_asp = self._proba(*self._logits(ids))
        return {"polarity": P_pol, "polarity_labels": labels, "aspects": P_asp}

    def run_info(self) -> dict:
        return {
            "best_epoch": self.best_epoch_,
            "epochs_run": len(self.history_),
            "vocab_size": len(self.vocab_) + 2,
            "n_parameters": sum(p.numel() for p in self.net_.parameters()),
            "device": str(self.device_),
            "train_seconds": self.train_seconds_,
            "history": self.history_,
        }

    def _ids(self, tokens: Sequence[Sequence[str]]) -> np.ndarray:
        """Token ids, (n, max_len): cut to max_len, padded with PAD."""
        ids = np.full((len(tokens), self.max_len), PAD, dtype=np.int64)
        for i, toks in enumerate(tokens):
            row = [self.vocab_.get(t, UNK) for t in toks[: self.max_len]]
            ids[i, : len(row)] = row
        return ids

    def _logits(self, ids):
        """Logits of the network in eval mode, batch by batch, on the CPU."""
        import torch

        self.net_.eval()
        ids = torch.as_tensor(ids)
        pol, asp = [], []
        with torch.no_grad():
            for batch in ids.split(self.predict_batch_size):
                p, a = self.net_(batch.to(self.device_))
                pol.append(p)
                asp.append(a)
        return torch.cat(pol), torch.cat(asp)

    @staticmethod
    def _proba(pol, asp) -> tuple[np.ndarray, tuple[str, ...], np.ndarray]:
        """Softmax in float64, so every row sums to 1 within to_predictions' check."""
        P_pol = pol.double().softmax(dim=-1).cpu().numpy()
        P_asp = asp.double().softmax(dim=-1).cpu().numpy()
        return P_pol, POLARITIES, P_asp
