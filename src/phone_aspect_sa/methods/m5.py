"""M5. One contextual encoder and ten aspect-specific attention pools."""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

from ..base import BaseMethod
from ..labels import ASPECTS, GENERAL, POLARITIES
from ..predictions import Prediction

GENERAL_INDEX = ASPECTS.index(GENERAL)
METRICS = ("polarity_macro_f1", "aspect_macro_f1", "pair_macro_f1")


def targets(review):
    if review.aspects is None:
        raise ValueError("Training requires aspect labels")
    return [1 + POLARITIES.index(review.aspects[a]) if a in review.aspects else 0 for a in ASPECTS]


def decode(review_id, logits):
    """T1 conditions on GENERAL being present. T2 must predict presence too."""
    labels = [max(range(4), key=row.__getitem__) for row in logits]
    polarity = max(range(1, 4), key=logits[GENERAL_INDEX].__getitem__)
    return Prediction(review_id, POLARITIES[polarity - 1],
                      {a: POLARITIES[i - 1] for a, i in zip(ASPECTS, labels) if i})


def build_model(encoder):
    import torch
    from torch import nn

    class AspectModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            hidden = encoder.config.hidden_size
            self.attention = nn.Linear(hidden, len(ASPECTS))
            self.dropout = nn.Dropout(0.15)
            self.weights = nn.Parameter(torch.empty(len(ASPECTS), hidden, 4))
            nn.init.normal_(self.weights, std=0.02)
            self.bias = nn.Parameter(torch.zeros(len(ASPECTS), 4))

        def forward(self, ids, mask):
            states = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            scores = self.attention(states).transpose(1, 2)
            alpha = scores.masked_fill(~mask[:, None, :], -torch.inf).softmax(-1)
            pooled = self.dropout(alpha @ states)
            return torch.einsum("bah,ahc->bac", pooled, self.weights) + self.bias

    return AspectModel()


class M5(BaseMethod):
    smoke_config = None  # Offline tests use a tiny encoder instead.
    polarity_source = "Highest-scoring non-absent GENERAL class"
    model_id: str
    revision: str

    def __init__(self, seed=0, epochs=5, batch_size=32, max_length=128,
                 lr=3e-5, head_lr=1e-3, checkpoint=None, restore=False):
        super().__init__(seed)
        if min(batch_size, epochs, lr, head_lr) <= 0 or not 4 <= max_length <= 256:
            raise ValueError("Invalid M5 training parameters")
        if restore and not checkpoint:
            raise ValueError("restore needs a checkpoint")
        self.epochs = epochs
        self.batch_size = batch_size
        self.max_length = max_length
        self.lr = lr
        self.head_lr = head_lr
        self.checkpoint = checkpoint
        self.restore = restore

    def _encode(self, reviews):
        return self.tokenizer(self.texts(reviews), truncation=True, max_length=self.max_length,
                              return_attention_mask=False, return_token_type_ids=False)["input_ids"]

    def _batch(self, rows, indices):
        import torch

        width = max(len(rows[i]) for i in indices)
        pad = self.tokenizer.pad_token_id
        ids = torch.tensor([rows[i] + [pad] * (width - len(rows[i])) for i in indices],
                           device=self.device)
        return ids, ids.ne(pad)

    def fit(self, train, dev=None):
        import torch
        from transformers import AutoModel, PhobertTokenizer, XLMRobertaTokenizer

        from ..metrics import score

        local = Path(".cache") / self.model_id
        source = local if local.is_dir() else self.model_id
        options = {} if local.is_dir() else {"revision": self.revision}
        tokenizer = PhobertTokenizer if self.name == "phobert" else XLMRobertaTokenizer
        self.tokenizer = tokenizer.from_pretrained(source, **options)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        encoder = AutoModel.from_pretrained(source, add_pooling_layer=False, **options)
        self.model = build_model(encoder).to(self.device)
        digest = hashlib.sha256()
        for r in train:
            digest.update(json.dumps([r.id, r.text, targets(r)]).encode())
        self.training_info = dict(model=self.model_id, revision=self.revision,
                                  train_sha256=digest.hexdigest(), device=self.device)
        config = {k: v for k, v in self.get_config().items() if k not in ("checkpoint", "restore")}
        path = Path(self.checkpoint) if self.checkpoint else None
        if self.restore:
            metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            if metadata["config"] != config or metadata["source"] != self.training_info:
                raise ValueError("Checkpoint and training configuration differ")
            self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            self.training_info["selected_epoch"] = metadata["epoch"]
            return self

        rows = self._encode(train)
        labels = torch.tensor([targets(r) for r in train], device=self.device)
        dev_rows = self._encode(dev) if dev else None
        head = [p for n, p in self.model.named_parameters() if not n.startswith("encoder.")]
        optimizer = torch.optim.AdamW([{"params": encoder.parameters(), "lr": self.lr},
                                       {"params": head, "lr": self.head_lr}],
                                      fused=self.device == "cuda")
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([0.23, 1., 2., 1.], device=self.device))
        rng = random.Random(self.seed)
        best, best_state = -1, None
        history = []
        for epoch in range(1, self.epochs + 1):
            start = time.perf_counter()
            self.model.train()
            order = list(range(len(train)))
            rng.shuffle(order)
            # Locally bucket similar lengths to reduce padding, then shuffle batches.
            batches = []
            size = self.batch_size
            for start_idx in range(0, len(order), size * 20):
                block = sorted(order[start_idx:start_idx + size * 20], key=lambda i: len(rows[i]))
                batches.extend(block[i:i + size] for i in range(0, len(block), size))
            rng.shuffle(batches)
            for indices in batches:
                optimizer.zero_grad(set_to_none=True)
                ids, mask = self._batch(rows, indices)
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=self.device == "cuda" and torch.cuda.is_bf16_supported()):
                    logits = self.model(ids, mask)
                    loss = loss_fn(logits.flatten(0, 1), labels[indices].flatten())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
            if self.device == "cuda":
                torch.cuda.synchronize()
            info = dict(epoch=epoch, seconds=round(time.perf_counter() - start, 2))
            if self.device == "cuda":
                info["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
            history.append(info)
            # Compare at most three checkpoints on dev. Never inspect test here.
            if epoch not in (1, 3, self.epochs) or (not dev and epoch != self.epochs):
                print(info, flush=True)
                continue
            value = 0
            if dev:
                metrics = score(dev, self._predict_rows(dev, dev_rows))["headline"]
                info["dev"] = {key: metrics[key] for key in METRICS}
                value = metrics["pair_macro_f1"]
            print(info, flush=True)
            if value > best:
                best, selected = value, epoch
                if path:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(self.model.state_dict(), path)
                    metadata = dict(config=config, source=self.training_info, epoch=epoch)
                    path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
                else:
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
        if path:
            self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        else:
            self.model.load_state_dict(best_state)
        self.training_info.update(selected_epoch=selected, history=history)
        return self

    def _predict_rows(self, reviews, rows):
        import torch

        self.model.eval()
        predictions = []
        with torch.inference_mode():
            for i in range(0, len(rows), self.batch_size):
                indices = range(i, min(i + self.batch_size, len(rows)))
                logits = self.model(*self._batch(rows, indices)).tolist()
                predictions.extend(decode(reviews[j].id, row) for j, row in zip(indices, logits))
        return predictions

    def predict(self, reviews):
        return self._predict_rows(reviews, self._encode(reviews)) if reviews else []

    def run_info(self):
        return getattr(self, "training_info", {})


class ViSoBERT(M5):
    name = "visobert"
    model_id = "uitnlp/visobert"
    revision = "80164d176be1df83c1c6ded102ae222efa10d6fb"

    def preprocess(self, text):
        return text


class PhoBERT(M5):
    name = "phobert"
    model_id = "vinai/phobert-base"
    revision = "ce23bbd954438fd5299906435183a8f9c93d009a"

    def preprocess(self, text):
        from pyvi import ViTokenizer
        return ViTokenizer.tokenize(super().preprocess(text))
