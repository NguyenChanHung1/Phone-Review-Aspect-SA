"""The committed manifest describes the official split, and data/raw/ matches it."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))

# Counts of the official split, computed from the released files.
EXPECTED = {
    "train": {"rows": 7786, "pairs": 23872, "general": {"Positive": 3627, "Negative": 949, "Neutral": 290}},
    "dev": {"rows": 1112, "pairs": 3316, "general": {"Positive": 528, "Negative": 127, "Neutral": 34}},
    "test": {"rows": 2224, "pairs": 6722, "general": {"Positive": 1004, "Negative": 294, "Neutral": 83}},
}


@pytest.mark.parametrize("split", EXPECTED)
def test_manifest_matches_official_split(split):
    info = MANIFEST["splits"][split]
    expected = EXPECTED[split]
    assert info["rows"] == expected["rows"]
    assert info["pairs"] == expected["pairs"]
    assert info["general_polarity"] == expected["general"]
    assert info["rows_with_unparsed_label"] == 0


def test_local_data_matches_manifest():
    if not all((ROOT / "data" / s["file"]).is_file() for s in MANIFEST["splits"].values()):
        pytest.skip("data/raw/ is empty; run scripts/download_data.py")
    check = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_manifest.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stdout + check.stderr
