"""Score a prediction file against the gold labels of one split.

Usage:
    uv run python scripts/evaluate.py --pred outputs/run/dev.jsonl --split dev
    uv run python scripts/evaluate.py --pred outputs/run/dev.jsonl --split dev --out scores.json
    uv run python scripts/evaluate.py --pred final.jsonl --split test --final

Use scripts/run.py to run a method; this script is for prediction files made
some other way. The file has one JSON object per review; see
src/phone_aspect_sa/predictions.py for the format. The full scores, with
per-class, per-aspect and per-label figures, go to --out as JSON.

Scoring the test split needs --final and is recorded in results/test_log.jsonl,
as with scripts/run.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from phone_aspect_sa.data import load_split
from phone_aspect_sa.metrics import format_summary, score
from phone_aspect_sa.predictions import PredictionError, read_jsonl
from phone_aspect_sa.runner import git_state, record_test_scoring


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", type=Path, required=True, help="prediction file, one JSON object per review")
    parser.add_argument("--split", choices=["dev", "test"], required=True, help="split the predictions are for")
    parser.add_argument("--out", type=Path, help="where to write the full scores as JSON")
    parser.add_argument("--final", action="store_true", help="required to score the test split; use once per final model")
    args = parser.parse_args()

    if args.split == "test" and not args.final:
        sys.exit("error: the test split is scored once per final model; add --final to do it")

    try:
        result = score(load_split(args.split), read_jsonl(args.pred))
    except (FileNotFoundError, PredictionError) as err:
        sys.exit(f"error: {err}")

    print(format_summary(result))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")
    if args.split == "test":
        record_test_scoring(
            {
                "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "method": f"file:{args.pred}",
                "run_id": None,
                "config": None,
                "git": git_state(),
                "headline": result["headline"],
            }
        )
        print("Recorded in results/test_log.jsonl")


if __name__ == "__main__":
    main()
