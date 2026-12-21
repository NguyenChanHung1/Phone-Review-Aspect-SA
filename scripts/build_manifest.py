"""Build or check the manifest of the UIT-ViSFD files in data/raw/.

data/raw/ is not in git, so data/manifest.json is what the team shares:
the checksum, size and label statistics of each official split. Everyone
checks their local copy against it before running experiments.

Usage:
    uv run python scripts/build_manifest.py           # write data/manifest.json
    uv run python scripts/build_manifest.py --check   # compare data/raw/ with it
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest.json"

SOURCE = "https://github.com/LuongPhan/UIT-ViSFD"
SPLIT_FILES = {"train": "Train.csv", "dev": "Dev.csv", "test": "Test.csv"}

# One label is "{ASPECT#Polarity}" or "{OTHERS}", each followed by ";".
LABEL_RE = re.compile(r"\{([^#{}]+)(?:#([^#{}]+))?\}")
FULL_LABEL_RE = re.compile(r"^(?:\{[^{}]+\};?)*$")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sorted_counts(counter: Counter) -> dict:
    return {str(k): counter[k] for k in sorted(counter)}


def describe_split(path: Path) -> dict:
    df = pd.read_csv(path)

    aspect_reviews: Counter = Counter()  # reviews that mention the aspect
    polarity_pairs: Counter = Counter()  # aspect and polarity pairs, by polarity
    general_polarity: Counter = Counter()  # polarity of GENERAL, the T1 label
    n_pairs = n_others = n_unparsed = 0

    for label in df["label"].fillna("").astype(str):
        label = label.strip()
        if not FULL_LABEL_RE.match(label):
            n_unparsed += 1
        labels = LABEL_RE.findall(label)
        aspects = set()
        for aspect, polarity in labels:
            if aspect == "OTHERS":
                continue
            n_pairs += 1
            aspects.add(aspect)
            polarity_pairs[polarity] += 1
            if aspect == "GENERAL":
                general_polarity[polarity] += 1
        aspect_reviews.update(aspects)
        n_others += any(aspect == "OTHERS" for aspect, _ in labels)

    return {
        "file": path.relative_to(DATA_DIR).as_posix(),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "rows": len(df),
        "columns": list(df.columns),
        "pairs": n_pairs,
        "reviews_with_general": sum(general_polarity.values()),
        "reviews_with_others": n_others,
        "rows_with_unparsed_label": n_unparsed,
        "general_polarity": sorted_counts(general_polarity),
        "pair_polarity": sorted_counts(polarity_pairs),
        "aspect_reviews": sorted_counts(aspect_reviews),
        "n_star": sorted_counts(Counter(df["n_star"].tolist())),
    }


def build() -> dict:
    missing = [name for name in SPLIT_FILES.values() if not (RAW_DIR / name).is_file()]
    if missing:
        sys.exit(
            f"Missing in {RAW_DIR}: {', '.join(missing)}. "
            "Run scripts/download_data.py first."
        )
    return {
        "dataset": "UIT-ViSFD",
        "source": SOURCE,
        "splits": {split: describe_split(RAW_DIR / name) for split, name in SPLIT_FILES.items()},
    }


def diff(expected: dict, actual: dict, prefix: str = "") -> list[str]:
    """Return the keys whose values differ, as dotted paths."""
    if not isinstance(expected, dict) or not isinstance(actual, dict):
        return [] if expected == actual else [f"{prefix}: expected {expected!r}, got {actual!r}"]
    lines = []
    for key in sorted(set(expected) | set(actual)):
        path = f"{prefix}.{key}" if prefix else key
        if key not in actual:
            lines.append(f"{path}: missing locally")
        elif key not in expected:
            lines.append(f"{path}: not in manifest")
        else:
            lines.extend(diff(expected[key], actual[key], path))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare data/raw/ with data/manifest.json instead of writing it")
    args = parser.parse_args()

    manifest = build()

    if args.check:
        if not MANIFEST_PATH.is_file():
            sys.exit(f"{MANIFEST_PATH} not found.")
        problems = diff(json.loads(MANIFEST_PATH.read_text(encoding="utf-8")), manifest)
        if problems:
            print("data/raw/ does not match data/manifest.json:", *problems, sep="\n  ")
            sys.exit(1)
        print("data/raw/ matches data/manifest.json.")
        return

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for split, info in manifest["splits"].items():
        print(f"{split:5}  {info['rows']:5} rows  {info['pairs']:5} pairs  {info['reviews_with_general']:5} with GENERAL")
    print(f"Wrote {MANIFEST_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
