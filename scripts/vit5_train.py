"""Fine-tune ViT5-base to write the labels of a review, with one of three inputs (RQ6).

The inputs are the review alone, the review after a task definition, and the
review after the definition and two examples; see methods/vit5/prompts.py.
Everything else is the same for the three: data, settings and seed. After
each epoch the model labels dev, and the epoch with the best aspect and
polarity macro-F1 is kept. Test is never read.

    uv run --extra wp2 python scripts/vit5_train.py --prompt examples --max-steps 50   # speed test, saves nothing
    uv run --extra wp2 python scripts/vit5_train.py --prompt review
    uv run --extra wp2 python scripts/vit5_train.py --prompt definition
    uv run --extra wp2 python scripts/vit5_train.py --prompt examples

Then score a trained model with scripts/run.py:

    uv run --extra wp2 python scripts/run.py --method vit5 --set prompt=review

Each run is a folder checkpoints/vit5/<prompt>-seed<seed>/ (not in git):

    run.json   settings, versions, train size, git commit, loss and dev scores of each epoch
    best/      model and tokenizer of the best epoch

HF_HOME and HF_HUB_OFFLINE are read from the environment or .env.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time

from phone_aspect_sa.data import load_split
from phone_aspect_sa.methods.llm_prompting.client import setting
from phone_aspect_sa.methods.vit5.method import (
    RUN_FILE,
    WEIGHTS,
    encode_inputs,
    fallback_polarity,
    find_examples,
    load_model,
    read_answers,
    run_folder,
    write_answers,
)
from phone_aspect_sa.methods.vit5.prompts import PROMPTS, check_tokenizer, format_answer
from phone_aspect_sa.metrics import score
from phone_aspect_sa.runner import git_state, set_seed

for _name in ("HF_HOME", "HF_HUB_OFFLINE"):  # before transformers reads them
    if setting(_name):
        os.environ[_name] = setting(_name)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import transformers
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

HEADLINE = ("polarity_macro_f1", "aspect_macro_f1", "pair_macro_f1", "pair_micro_f1")
SELECT = "pair_macro_f1"
WARMUP = 0.05  # share of all steps
MAX_UNREADABLE = 0.05
MICRO_BATCH = 8  # rows on the GPU at once; 16 of the longest "examples" inputs do not fit in 16 GB


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt", required=True, choices=PROMPTS)
    parser.add_argument("--max-steps", type=int, help="speed test: stop after this many steps and save nothing")
    parser.add_argument("--overwrite", action="store_true", help="train again over a finished run")
    parser.add_argument("--model", default="VietAI/vit5-base")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def batches(lengths: list[int], size: int, rng: random.Random) -> list[list[int]]:
    """Shuffled batches of rows with similar lengths, which need less padding."""
    order = list(range(len(lengths)))
    rng.shuffle(order)
    pool = size * 50
    rows = []
    for start in range(0, len(order), pool):
        rows += sorted(order[start : start + pool], key=lengths.__getitem__)
    out = [rows[i : i + size] for i in range(0, len(rows), size)]
    rng.shuffle(out)
    return out


def collate(inputs: list[list[int]], labels: list[list[int]], pad_id: int, device) -> dict[str, torch.Tensor]:
    """Pad a batch; the loss skips padded labels."""

    def pad(rows: list[list[int]], value: int) -> torch.Tensor:
        width = max(map(len, rows))
        return torch.tensor([r + [value] * (width - len(r)) for r in rows], device=device)

    ids = pad(inputs, pad_id)
    return {"input_ids": ids, "attention_mask": (ids != pad_id).long(), "labels": pad(labels, -100)}


def backward(model, inputs: list[list[int]], labels: list[list[int]], pad_id: int) -> float:
    """Add up the gradients of one batch, MICRO_BATCH rows at a time.

    Each part counts by its share of the label tokens, so the sum is the
    gradient of the mean loss over the whole batch.

    Returns:
        The mean loss over the batch.
    """
    tokens = sum(map(len, labels))
    total = 0.0
    for i in range(0, len(inputs), MICRO_BATCH):
        part = labels[i : i + MICRO_BATCH]
        batch = collate(inputs[i : i + MICRO_BATCH], part, pad_id, model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss * (sum(map(len, part)) / tokens)
        loss.backward()
        total += loss.item()
    return total


def write_json(path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    folder = run_folder(args.prompt, args.seed)
    if not args.max_steps and (folder / RUN_FILE).is_file() and not args.overwrite:
        print(f"error: {folder} exists; add --overwrite to train it again", file=sys.stderr)
        return 2
    if args.max_steps is not None and args.max_steps < 10:
        print("error: --max-steps must be at least 10 to measure the speed", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("error: no GPU found", file=sys.stderr)
        return 2

    train, dev = load_split("train"), load_split("dev")
    set_seed(args.seed)
    model, tokenizer = load_model(args.model)
    answers = [format_answer(r.aspects) for r in train]
    check_tokenizer(tokenizer, answers)
    examples = find_examples(train) if args.prompt == "examples" else []
    inputs = encode_inputs(tokenizer, args.prompt, [r.text for r in train], examples)
    labels = tokenizer(answers)["input_ids"]
    print(f"{args.prompt}: the first input and answer\n  {tokenizer.decode(inputs[0])}\n  {answers[0]}", file=sys.stderr)

    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    steps = args.epochs * steps_per_epoch
    decay = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": plain, "weight_decay": 0.0}], lr=args.lr, fused=True
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP * steps), steps)
    fallback = fallback_polarity(train)
    rng = random.Random(args.seed)
    lengths = [len(i) for i in inputs]

    info = {k: v for k, v in vars(args).items() if k not in ("max_steps", "overwrite")}
    info |= {"torch": torch.__version__, "transformers": transformers.__version__}
    info |= {"train_size": len(train), "steps_per_epoch": steps_per_epoch, "git": git_state(), "best_epoch": None, "history": []}
    if not args.max_steps:
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / RUN_FILE, info)

    def dev_scores(reviews) -> tuple[dict, int, list[str]]:
        model.eval()
        texts = write_answers(model, tokenizer, args.prompt, [r.text for r in reviews], examples)
        preds, unreadable = read_answers(reviews, texts, fallback)
        return score(reviews, preds)["headline"], unreadable, texts

    torch.cuda.reset_peak_memory_stats()
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        started = time.time()
        total = 0.0
        plan = batches(lengths, args.batch_size, rng)
        if args.max_steps:
            plan = plan[: args.max_steps]
        bar = tqdm(plan, desc=f"{args.prompt} epoch {epoch}/{args.epochs}", unit="step", dynamic_ncols=True)
        for step, rows in enumerate(bar, start=1):
            if args.max_steps and step == args.max_steps // 5 + 1:  # the first steps are slower
                torch.cuda.synchronize()
                warm = time.time()
            loss = backward(model, [inputs[i] for i in rows], [labels[i] for i in rows], tokenizer.pad_token_id)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            if not (math.isfinite(loss) and torch.isfinite(norm)):
                print(f"error: loss {loss}, gradient norm {norm.item()} at step {step}; stopped", file=sys.stderr)
                return 1
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            total += loss
            if step % 10 == 0:
                bar.set_postfix(loss=f"{loss:.3f}", mean=f"{total / step:.3f}")

        if args.max_steps:
            torch.cuda.synchronize()
            per_step = (time.time() - warm) / (args.max_steps - args.max_steps // 5)
            started = time.time()
            dev_scores(dev[:128])
            label = (time.time() - started) / 128 * len(dev)
            minutes = args.epochs * (per_step * steps_per_epoch + label) / 60
            print(
                f"{per_step:.3f} s per step, about {label:.0f} s to label dev (an upper bound: an untrained model writes on)\n"
                f"peak GPU memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB\n"
                f"about {minutes:.0f} minutes for {args.epochs} epochs of --prompt {args.prompt}",
                file=sys.stderr,
            )
            return 0

        train_seconds = time.time() - started
        headline, unreadable, texts = dev_scores(dev)
        row = {"epoch": epoch, "train_loss": total / len(plan), **{k: headline[k] for k in HEADLINE}}
        row |= {"unreadable": unreadable, "train_seconds": round(train_seconds), "dev_seconds": round(time.time() - started - train_seconds)}
        info["history"].append(row)
        if headline[SELECT] > best:
            best = headline[SELECT]
            info["best_epoch"] = epoch
            model.save_pretrained(folder / WEIGHTS)
            tokenizer.save_pretrained(folder / WEIGHTS)
        write_json(folder / RUN_FILE, info)
        print(
            f"epoch {epoch}: loss {row['train_loss']:.4f} | dev T1 {row['polarity_macro_f1']:.3f} "
            f"T2a {row['aspect_macro_f1']:.3f} T2b {row['pair_macro_f1']:.3f} | {unreadable} of {len(dev)} answers unreadable"
            f"\n  for example: {texts[0]!r}",
            file=sys.stderr,
        )
        if unreadable > MAX_UNREADABLE * len(dev):
            print(f"warning: more than {MAX_UNREADABLE:.0%} of the answers are unreadable", file=sys.stderr)

    print(
        f"best epoch {info['best_epoch']}, dev T2b {best:.3f}; peak GPU memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB\n"
        f"next: uv run --extra wp2 python scripts/run.py --method vit5 --set prompt={args.prompt}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
