"""Compare two runs on one split by paired bootstrap: is B better than A beyond chance?

Usage:
    uv run python scripts/compare.py --split dev \\
        --a results/llm-prompting/4c83992a-seed0/dev.json \\
        --b results/llm-prompting/891d6ecd-seed0/dev.json
    uv run python scripts/compare.py --split test --final --a A.jsonl --b B.jsonl --out cmp.json

--a and --b take a result file of scripts/run.py (its predictions file is
read; it must exist on this machine) or a prediction file. Comparing on the
test split needs --final and should only compare final runs; it does not
score anything new, so it is not recorded in results/test_log.jsonl.

For each F1 score the output gives A, B, B - A, a 95% confidence interval of
B - A, and the p-value of "no difference" (see metrics.paired_bootstrap).
"""

import argparse
import json
import sys
from pathlib import Path

from phone_aspect_sa.data import load_split
from phone_aspect_sa.metrics import paired_bootstrap
from phone_aspect_sa.predictions import PredictionError, read_jsonl


def predictions_file(path: Path) -> Path:
    """The prediction file of a result file, or the path itself."""
    if path.suffix == ".json":
        return Path(json.loads(path.read_text(encoding="utf-8"))["predictions_file"])
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", type=Path, required=True, help="result or prediction file of the first run")
    parser.add_argument("--b", type=Path, required=True, help="result or prediction file of the second run")
    parser.add_argument("--split", choices=["dev", "test"], required=True, help="split the predictions are for")
    parser.add_argument("--final", action="store_true", help="required for the test split")
    parser.add_argument("--resamples", type=int, default=1000, help="bootstrap samples (default: 1000)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the sampling (default: 0)")
    parser.add_argument("--out", type=Path, help="where to write the comparison as JSON")
    args = parser.parse_args()

    if args.split == "test" and not args.final:
        sys.exit("error: comparing on the test split needs --final; compare final runs only")

    try:
        files = {"a": predictions_file(args.a), "b": predictions_file(args.b)}
        gold = load_split(args.split)
        result = paired_bootstrap(
            gold, read_jsonl(files["a"]), read_jsonl(files["b"]), n_resamples=args.resamples, seed=args.seed
        )
    except (FileNotFoundError, KeyError, PredictionError) as err:
        sys.exit(f"error: {err}")

    print(f"A: {args.a}\nB: {args.b}")
    print(f"{len(gold)} {args.split} reviews, {args.resamples} paired bootstrap samples\n")
    print(f"{'':20s} {'A':>6s} {'B':>6s} {'B - A':>7s}   {'95% CI of B - A':>17s}  {'p':>6s}")
    floor = 1 / args.resamples
    for name, r in result.items():
        p = f"<{floor:g}" if r["p"] == 0 else f"{r['p']:.3f}"
        ci = f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
        print(f"{name:20s} {r['a']:6.3f} {r['b']:6.3f} {r['diff']:+7.3f}   {ci:>17s}  {p:>6s}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        record = {"a": str(args.a), "b": str(args.b), "split": args.split, "resamples": args.resamples,
                  "seed": args.seed, "scores": result}
        args.out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
