"""Plot the learning curves of a trained method, one line per seed.

Reads `method_info.history` from result files of scripts/run.py, as written by
methods that train by epochs (e.g. cnn-kim), and draws train loss, dev loss,
dev review polarity macro-F1 and dev pair macro-F1 against the epoch. The
epoch kept by early stopping is marked on each line. Reference runs, e.g. the
best TF-IDF run, are drawn as dashed horizontal lines on the F1 panels.

Usage:
    uv run --with matplotlib python scripts/plot_curves.py \\
        --runs results/cnn-kim/66e5c623-seed*/dev.json \\
        --ref "TF-IDF" results/tfidf-logreg/48318447-seed0/dev.json \\
        --out outputs/figures/cnn-kim-curves.png

matplotlib is not a dependency of the package; `--with` adds it for this
command only.
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]
"""Categorical slots 1-3: they stay apart for colour-blind readers in all pairs."""
TEXT, TEXT_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
PANELS = [
    ("train_loss", "Train loss"),
    ("dev_loss", "Dev loss"),
    ("dev_polarity_macro_f1", "Dev review polarity macro-F1"),
    ("dev_pair_macro_f1", "Dev aspect-polarity pair macro-F1"),
]
REF_KEYS = {"dev_polarity_macro_f1": "polarity_macro_f1", "dev_pair_macro_f1": "pair_macro_f1"}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def style_axes(ax) -> None:
    """Recessive grid and axes, shared by every figure of the report."""
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def draw(runs: list[dict], refs: list[tuple[str, dict]], title: str | None, out: Path) -> None:
    """Draw the four learning-curve panels and save them to `out`.

    Args:
        runs: Result records (parsed JSON) of one method, one per seed, at most 3.
        refs: (label, scores headline) of reference runs for the F1 panels.
        title: Figure title; None uses the method name.
        out: Image file to write; its suffix picks the format.
    """
    if len(runs) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} runs: more seeds would need colours that cannot be told apart")
    runs = sorted(runs, key=lambda r: r["config"]["seed"])
    method = runs[0]["method"]

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2,
                         "xtick.color": TEXT_2, "ytick.color": TEXT_2})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    loss_axes = axes[0]
    loss_axes[0].sharey(loss_axes[1])  # both losses on one scale, to compare train with dev

    for ax, (key, panel_title) in zip(axes.flat, PANELS):
        for colour, run in zip(SERIES, runs):
            history = run["method_info"]["history"]
            epochs = [row["epoch"] for row in history]
            values = [row[key] for row in history]
            ax.plot(epochs, values, color=colour, linewidth=2, label=f"seed {run['config']['seed']}")
            best = run["method_info"]["best_epoch"]
            if best is not None:
                ax.plot(best, history[best - 1][key], "o", markersize=8, color=colour,
                        markeredgecolor="white", markeredgewidth=2, zorder=3)
        for label, headline in refs if key in REF_KEYS else []:
            value = headline[REF_KEYS[key]]
            ax.axhline(value, color=REF, linewidth=1.5, linestyle=(0, (5, 3)), zorder=1)
            ax.annotate(f"{label} {value:.3f}", (1, value), xycoords=("axes fraction", "data"),
                        xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom",
                        color=TEXT_2, fontsize=9)
        ax.set_title(panel_title, loc="left", fontsize=11, color=TEXT)
        ax.set_xlabel("Epoch")
        style_axes(ax)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    marker = Line2D([], [], marker="o", linestyle="", markersize=8, color=TEXT_2,
                    markeredgecolor="white", markeredgewidth=2)
    # Title on the first row, legend on its own row below it, so a long title never runs into it.
    fig.suptitle(title or f"{method}: learning curves on dev", x=0.01, y=0.995, ha="left", fontsize=13)
    fig.legend([*handles, marker], [*labels, "epoch kept by early stopping"], loc="upper left",
               ncol=len(handles) + 1, frameon=False, bbox_to_anchor=(0.005, 0.955))
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Wrote {os.path.relpath(out)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="result files, one per seed (at most 3)")
    parser.add_argument("--ref", nargs=2, action="append", default=[], metavar=("LABEL", "FILE"),
                        help="a reference run drawn as a dashed line on the F1 panels; repeatable")
    parser.add_argument("--title", help="figure title (default: the method name)")
    parser.add_argument("--out", type=Path, required=True, help="image file to write, e.g. .png or .svg")
    args = parser.parse_args()

    runs = [load(p) for p in args.runs]
    refs = [(label, load(Path(f))["scores"]["headline"]) for label, f in args.ref]
    draw(runs, refs, args.title, args.out)


if __name__ == "__main__":
    main()
