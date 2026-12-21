"""Download UIT-ViSFD into data/raw/ and check it against data/manifest.json.

Usage:
    uv run python scripts/download_data.py           # skip if the files are there
    uv run python scripts/download_data.py --force   # download again
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
URL = "https://github.com/LuongPhan/UIT-ViSFD/raw/main/UIT-ViSFD.zip"
FILES = ("Train.csv", "Dev.csv", "Test.csv")


def download() -> None:
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))

    names = set(archive.namelist())
    missing = [name for name in FILES if name not in names]
    if missing:
        sys.exit(f"The archive has no {', '.join(missing)}; its layout may have changed.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:  # extract only the expected files, by name
        (RAW_DIR / name).write_bytes(archive.read(name))
        print(f"  wrote data/raw/{name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="download even if the files exist")
    args = parser.parse_args()

    if args.force or not all((RAW_DIR / name).is_file() for name in FILES):
        download()
    else:
        print("data/raw/ already has the three files; use --force to download again.")

    check = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_manifest.py"), "--check"])
    sys.exit(check.returncode)


if __name__ == "__main__":
    main()
