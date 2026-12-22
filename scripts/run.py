"""Run a method: fit on train, predict a split, score it, save the results.

Usage:
    uv run python scripts/run.py --list
    uv run python scripts/run.py --method majority
    uv run python scripts/run.py --method tfidf-logreg --set C=4 --seed 0 1 2
    uv run python scripts/run.py --method tfidf-logreg --fraction 0.1
    uv run python scripts/run.py --method tfidf-logreg --config configs/best.json --split test --final

Hyperparameters come from --config (a JSON object) and then --set KEY=VALUE,
which wins. VALUE is read as JSON when it parses (4, 0.1, true, "x", [1, 2]),
otherwise as a plain string.

Predictions go to outputs/<method>/<run_id>/ and scores to
results/<method>/<run_id>/. Scoring the test split needs --final and is
recorded in results/test_log.jsonl. --fraction fits on a stratified share of
the training split, the same reviews for every method (see
phone_aspect_sa.data.train_subset).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from phone_aspect_sa.base import available_methods, get_method
from phone_aspect_sa.metrics import format_summary
from phone_aspect_sa.predictions import PredictionError
from phone_aspect_sa.runner import SplitLockedError, load_methods, run


def parse_set(items: list[str]) -> dict:
    config = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            sys.exit(f"error: --set expects KEY=VALUE, got {item!r}")
        try:
            config[key] = json.loads(value)
        except json.JSONDecodeError:
            config[key] = value
    return config


def fraction_arg(value: str) -> float:
    try:
        fraction = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from None
    if not 0 < fraction <= 1:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {value}")
    return fraction


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", help="registered method name; see --list")
    parser.add_argument("--list", action="store_true", help="list the registered methods and exit")
    parser.add_argument("--split", choices=["dev", "test"], default="dev", help="split to score (default: dev)")
    parser.add_argument("--seed", type=int, nargs="+", default=[0], help="one or more seeds; one run per seed")
    parser.add_argument("--config", type=Path, help="JSON file with hyperparameters")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="hyperparameter, repeatable")
    parser.add_argument("--final", action="store_true", help="required to score the test split")
    parser.add_argument("--fraction", type=fraction_arg, default=1.0, help="share of train to fit on (default: 1)")
    parser.add_argument("--run-id", help="folder name for this run (default: config hash and seed)")
    args = parser.parse_args()

    load_methods()
    if args.list:
        print("\n".join(available_methods()) or "No methods registered.")
        return
    if not args.method:
        parser.error("--method is required")
    if args.run_id and len(args.seed) > 1:
        parser.error("--run-id needs a single --seed")
    try:
        get_method(args.method)
    except KeyError as err:
        sys.exit(f"error: {err.args[0]}")

    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    config.update(parse_set(args.set))

    for seed in args.seed:
        try:
            result = run(
                args.method,
                split=args.split,
                seed=seed,
                config=config,
                final=args.final,
                fraction=args.fraction,
                run_id=args.run_id,
            )
        except (SplitLockedError, PredictionError, FileNotFoundError) as err:
            sys.exit(f"error: {err}")
        print(f"{result['method']} {result['run_id']} on {result['split']}, trained on {result['train_size']} reviews")
        print(format_summary(result["scores"]))
        print(f"  fit {result['seconds']['fit']}s, predict {result['seconds']['predict']}s")
        print(f"  results: results/{result['method']}/{result['run_id']}/{result['split']}.json\n")


if __name__ == "__main__":
    main()
