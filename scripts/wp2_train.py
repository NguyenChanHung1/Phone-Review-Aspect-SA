"""Select M5 on dev, then score the frozen experiment plan via scripts/run.py."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METHODS = ("phobert", "visobert")
LEVELS = (1, 10, 25, 50, 100)


def result_path(method, percent, split):
    return RESULTS / method / f"wp2-{percent}" / f"{split}.json"


def read_dev(method, percent):
    result = json.loads(result_path(method, percent, "dev").read_text(encoding="utf-8"))
    info = result["method_info"]
    best = max((row for row in info["history"] if "dev" in row),
               key=lambda row: row["dev"]["pair_macro_f1"])
    if (result["split"] != "dev" or result["method"] != method
            or result["train_fraction"] != percent / 100 or result["seed"] != 0
            or info["selected_epoch"] != best["epoch"]
            or result["scores"]["headline"]["pair_macro_f1"] != best["dev"]["pair_macro_f1"]):
        raise ValueError(f"Check dev result for {method} at {percent}%")
    return result


def winner():
    return max(METHODS, key=lambda m: read_dev(m, 100)["scores"]["headline"]["pair_macro_f1"])


def execute(method, percent, final):
    run_id = f"wp2-{percent}"
    checkpoint = f"checkpoints/{method}-{percent}.pt"
    cmd = [sys.executable, "-u", "scripts/run.py", "--method", method,
           "--fraction", str(percent / 100), "--run-id", run_id]
    if percent == 100:
        cmd.extend(["--set", f"checkpoint={checkpoint}"])
    test = result_path(method, percent, "test")
    if final:
        if test.exists():
            print(f"Already scored {method} {percent}%, skipping")
            return
        log = RESULTS / "test_log.jsonl"
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                if entry["method"] == method and entry["train_fraction"] == percent / 100:
                    raise ValueError(f"{method} {percent}% already in test log. Recover its results.")
        if percent == 100:
            dev = read_dev(method, percent)
            if dev["config"]["checkpoint"] != checkpoint or not (ROOT / checkpoint).is_file():
                raise FileNotFoundError(f"Missing matching checkpoint for {method} {percent}%")
            cmd.extend(["--set", "restore=true"])
        cmd.extend(["--split", "test", "--final"])
    elif result_path(method, percent, "dev").exists():
        read_dev(method, percent)
        print(f"Reusing dev result for {method} {percent}%")
        return
    elif test.exists():
        raise ValueError("Cannot refit a finalized model")
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="score both checkpoints and train/score four subsets")
    args = parser.parse_args()
    if not args.final:
        for method in METHODS:
            execute(method, 100, False)
    selected = winner()
    print(f"Best dev T2b macro-F1 at 100%: {selected}", flush=True)
    if args.final:
        for method in METHODS:
            execute(method, 100, True)
        for percent in LEVELS[:-1]:
            execute(selected, percent, True)


if __name__ == "__main__":
    main()
