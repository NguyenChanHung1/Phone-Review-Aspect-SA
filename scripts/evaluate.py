"""Score a prediction file against the gold labels of one split.

Usage:
    uv run python scripts/evaluate.py --pred outputs/run/dev.jsonl --split dev
    uv run python scripts/evaluate.py --pred outputs/run/dev.jsonl --split dev --out scores.json

The prediction file has one JSON object per review; see
src/phone_aspect_sa/predictions.py for the format. The full scores, with
per-class, per-aspect and per-label figures, go to --out as JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from phone_aspect_sa.data import load_split
from phone_aspect_sa.metrics import score
from phone_aspect_sa.predictions import PredictionError, read_jsonl


def format_summary(result: dict) -> str:
    def fmt(value):
        return "  n/a" if value is None else f"{value:.3f}"

    h = result["headline"]
    return "\n".join(
        [
            f"Reviews scored: {result['n_reviews']} ({result['polarity']['n']} with a gold review polarity)",
            f"  Review polarity      macro-F1 {fmt(h['polarity_macro_f1'])}   accuracy {fmt(h['polarity_accuracy'])}",
            f"  Aspect detection     macro-F1 {fmt(h['aspect_macro_f1'])}",
            f"  Aspect and polarity  macro-F1 {fmt(h['pair_macro_f1'])}   micro-F1 {fmt(h['pair_micro_f1'])}",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", type=Path, required=True, help="prediction file, one JSON object per review")
    parser.add_argument("--split", choices=["dev", "test"], required=True, help="split the predictions are for")
    parser.add_argument("--out", type=Path, help="where to write the full scores as JSON")
    args = parser.parse_args()

    try:
        result = score(load_split(args.split), read_jsonl(args.pred))
    except (FileNotFoundError, PredictionError) as err:
        sys.exit(f"error: {err}")

    print(format_summary(result))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
