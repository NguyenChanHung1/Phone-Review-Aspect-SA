"""Score a prediction file against the gold labels of one split.

Not implemented yet: the scoring belongs to the shared infrastructure, which
also fixes the prediction format. Only the command line is in place.

Planned usage:
    uv run python scripts/evaluate.py --pred <predictions.jsonl> --split dev

Planned output: macro-F1 and accuracy for T1 (review polarity), macro-F1 for
T2a (aspect detection), macro-F1 and micro-F1 for T2b (aspect and polarity),
plus per-class and per-aspect scores.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pred", type=Path, required=True, help="prediction file, one JSON object per review")
    parser.add_argument("--split", choices=["dev", "test"], required=True, help="split the predictions are for")
    parser.add_argument("--out", type=Path, help="where to write the scores as JSON")
    parser.parse_args()

    sys.exit("scripts/evaluate.py is not implemented yet.")


if __name__ == "__main__":
    main()
