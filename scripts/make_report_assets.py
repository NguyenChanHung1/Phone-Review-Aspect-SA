"""Build every LaTeX table and figure of the report from the saved result files.

What goes into each table and figure is listed in report/assets.json: for
every row, the run it comes from. Every number is read from
results/<method>/<run_id>/<split>.json or results/compare/*.json, so the
report and the slides always match the result files. Rerun after any new
result:

    uv run --with matplotlib python scripts/make_report_assets.py
    uv run python scripts/make_report_assets.py --no-figures        # tables only
    uv run --with matplotlib python scripts/make_report_assets.py --out ../report/generated

Writes, under --out (default outputs/report/):
    tables/<name>.tex   a booktabs table, \\input it in the report
    tables/<name>.md    the same table in Markdown, for the slides
    figures/<name>.pdf  for the report;  figures/<name>.png  for the slides

A row whose result file does not exist yet, e.g. a method still running, is
left out with a warning, so the command works at any stage. A result for the
wrong split or with missing reviews stops it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT_SIZES = {"dev": 1112, "test": 2224}
"""Reviews in each split; a result that scored fewer is incomplete."""

COLUMNS = {
    # key: (group header, column header, headline key)
    "t1_f1": ("T1", "Macro-F1", "polarity_macro_f1"),
    "t1_acc": ("T1", "Acc.", "polarity_accuracy"),
    "t2a_f1": ("T2a", "Macro-F1", "aspect_macro_f1"),
    "t2b_f1": ("T2b", "Macro-F1", "pair_macro_f1"),
    "t2b_micro": ("T2b", "Micro-F1", "pair_micro_f1"),
    "t1_prauc": ("PR-AUC", "T1", "polarity_pr_auc"),
    "t2a_prauc": ("PR-AUC", "T2a", "aspect_pr_auc"),
    "train_size": ("Train", "Reviews", None),
}
DEFAULT_COLUMNS = ["t1_f1", "t1_acc", "t2a_f1", "t2b_f1", "t2b_micro"]
METRIC_NAMES = {
    "polarity_macro_f1": "T1 macro-F1",
    "polarity_accuracy": "T1 accuracy",
    "aspect_macro_f1": "T2a macro-F1",
    "pair_macro_f1": "T2b macro-F1",
    "pair_micro_f1": "T2b micro-F1",
}
TASKS = [("polarity_macro_f1", "T1 review polarity"), ("aspect_macro_f1", "T2a aspect detection"),
         ("pair_macro_f1", "T2b aspect and polarity")]
POLARITY_COLOURS = {"positive": "#257de0", "neutral": "#9c9c9c", "negative": "#ec4647"}
"""Diverging poles (blue, red) with a gray midpoint for neutral."""

LATEX_SPECIAL = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
                 "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}


class AssetError(ValueError):
    """A result file that cannot be used as it is, e.g. scored on the wrong split."""


def tex(text: str) -> str:
    """Escape plain text for LaTeX."""
    return "".join(LATEX_SPECIAL.get(c, c) for c in text)


def result_file(run: str, split: str) -> Path:
    """The result file of a run: `run` is a run folder, or a .json file."""
    path = ROOT / run
    return path if path.suffix == ".json" else path / f"{split}.json"


def load_result(run: str, split: str, warnings: list[str], what: str) -> dict | None:
    """Read a run's result for one split, or None with a warning if it does not exist yet.

    Raises:
        AssetError: The file is for another split or scored fewer reviews than
            the split has.
    """
    path = result_file(run, split)
    if not path.is_file():
        warnings.append(f"{what}: no {path.relative_to(ROOT).as_posix()} yet, left out")
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("split") != split:
        raise AssetError(f"{path}: scored on {record.get('split')!r}, but this asset shows {split!r}")
    if record["scores"]["n_reviews"] != SPLIT_SIZES[split]:
        raise AssetError(f"{path}: scored {record['scores']['n_reviews']} reviews, {split} has {SPLIT_SIZES[split]}")
    return record


def shown_path(path: Path) -> str:
    """The path relative to the repository when inside it, for short output."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def fmt(value: float | int | None, key: str) -> str:
    if value is None:
        return "--"
    if key == "train_size":
        return f"{value:,}"
    return f"{value:.3f}"


def cell(record: dict, key: str):
    if key == "train_size":
        return record.get("train_size")
    return record["scores"]["headline"].get(COLUMNS[key][2])


# ----------------------------------------------------------------------------- tables


def build_table(spec: dict, warnings: list[str]) -> tuple[str, str] | None:
    """Return the (LaTeX, Markdown) text of one score table, or None if no row has a result."""
    split = spec["split"]
    keys = spec.get("columns", DEFAULT_COLUMNS)
    rows = []
    for row in spec["rows"]:
        record = load_result(row["run"], split, warnings, f"table {spec['name']}, {row['label']}") if row.get("run") else None
        if row.get("run") is None:
            warnings.append(f"table {spec['name']}, {row['label']}: no run listed yet, left out")
        if record is not None:
            rows.append((row, [cell(record, k) for k in keys]))
    if not rows:
        warnings.append(f"table {spec['name']}: no row has a result, table not written")
        return None

    best = {}
    if spec.get("bold_best", True):
        for j, key in enumerate(keys):
            values = [v[j] for _, v in rows if v[j] is not None]
            if key != "train_size" and values:
                best[j] = max(round(v, 3) for v in values)

    def shown(j: int, value, bold: str) -> str:
        text = fmt(value, keys[j])
        is_best = j in best and value is not None and round(value, 3) == best[j]
        return bold.format(text) if is_best else text

    with_id = any(r.get("id") for r, _ in rows)
    lead = ["ID", "Method"] if with_id else [spec.get("label_header", "Method")]

    # LaTeX: grouped headers over runs of columns with the same group name.
    groups: list[tuple[str, int]] = []
    for key in keys:
        name = COLUMNS[key][0]
        if groups and groups[-1][0] == name:
            groups[-1] = (name, groups[-1][1] + 1)
        else:
            groups.append((name, 1))
    lines = [r"\begin{table}[t]", r"  \centering", f"  \\caption{{{tex(spec['caption'])}}}",
             f"  \\label{{tab:{spec['name']}}}", f"  \\begin{{tabular}}{{{'l' * len(lead)}{'r' * len(keys)}}}",
             r"    \toprule"]
    top, rules, col = [""] * len(lead), [], len(lead) + 1
    for name, width in groups:
        top.append(tex(name) if width == 1 else f"\\multicolumn{{{width}}}{{c}}{{{tex(name)}}}")
        rules.append(f"\\cmidrule(lr){{{col}-{col + width - 1}}}")
        col += width
    lines.append("    " + " & ".join(top) + r" \\")
    lines.append("    " + " ".join(rules))
    lines.append("    " + " & ".join(lead + [tex(COLUMNS[k][1]) for k in keys]) + r" \\")
    lines.append(r"    \midrule")
    previous_id = None
    for row, values in rows:
        head = [tex(row["label"])]
        if with_id:
            head.insert(0, tex(row.get("id", "")) if row.get("id") != previous_id else "")
            previous_id = row.get("id")
        body = [shown(j, v, r"\textbf{{{}}}") for j, v in enumerate(values)]
        lines.append("    " + " & ".join(head + body) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]

    md_head = lead + [f"{COLUMNS[k][0]} {COLUMNS[k][1]}" for k in keys]
    md = [f"**{spec['caption']}**", "", "| " + " | ".join(md_head) + " |",
          "| " + " | ".join(["---"] * len(lead) + ["---:"] * len(keys)) + " |"]
    for row, values in rows:
        head = ([row.get("id", "")] if with_id else []) + [row["label"]]
        md.append("| " + " | ".join(head + [shown(j, v, "**{}**") for j, v in enumerate(values)]) + " |")
    return "\n".join(lines), "\n".join(md) + "\n"


def build_comparisons(spec: dict, warnings: list[str]) -> tuple[str, str] | None:
    """Return the (LaTeX, Markdown) table of paired bootstrap comparisons, from scripts/compare.py --out files."""
    rows = []
    for item in spec["rows"]:
        path = ROOT / item["file"]
        if not path.is_file():
            warnings.append(f"table {spec['name']}, {item['label']}: no {item['file']} yet, left out")
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["split"] != spec["split"]:
            raise AssetError(f"{path}: compares the {record['split']} split, this table shows {spec['split']}")
        for metric in item["metrics"]:
            r = record["scores"][metric]
            floor = 1 / record["resamples"]
            p = f"<{floor:g}" if r["p"] == 0 else f"{r['p']:.3f}"
            rows.append((item["label"], METRIC_NAMES[metric], r["a"], r["b"], r["diff"], r["ci95"], p))
    if not rows:
        warnings.append(f"table {spec['name']}: no comparison file yet, table not written")
        return None

    lines = [r"\begin{table}[t]", r"  \centering", f"  \\caption{{{tex(spec['caption'])}}}",
             f"  \\label{{tab:{spec['name']}}}", r"  \begin{tabular}{llrrrcr}", r"    \toprule",
             r"    Comparison (A vs B) & Metric & A & B & B $-$ A & 95\% CI of B $-$ A & $p$ \\", r"    \midrule"]
    md = [f"**{spec['caption']}**", "", "| Comparison (A vs B) | Metric | A | B | B - A | 95% CI | p |",
          "| --- | --- | ---: | ---: | ---: | :---: | ---: |"]
    previous = None
    for label, metric, a, b, diff, ci, p in rows:
        shown = tex(label) if label != previous else ""
        previous = label
        interval = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"
        lines.append(f"    {shown} & {metric} & {a:.3f} & {b:.3f} & {diff:+.3f} & {interval} & {p.replace('<', '$<$')} \\\\")
        md.append(f"| {shown} | {metric} | {a:.3f} | {b:.3f} | {diff:+.3f} | {interval} | {p} |")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    return "\n".join(lines), "\n".join(md) + "\n"


# ----------------------------------------------------------------------------- figures


def figure_learning_curve(spec: dict, warnings: list[str], out: Path) -> bool:
    """Macro-F1 against the number of training reviews, one panel per task, one line per method."""
    import matplotlib.pyplot as plt
    from plot_curves import REF, SERIES, TEXT, TEXT_2, style_axes

    split = spec["split"]
    series = []
    for s in spec["series"]:
        points = []
        for run in s["runs"]:
            record = load_result(run, split, warnings, f"figure {spec['name']}, {s['label']}")
            if record is not None:
                points.append(record)
        if points:
            series.append((s["label"], sorted(points, key=lambda r: r["train_size"])))
    refs = [(r["label"], load_result(r["run"], split, warnings, f"figure {spec['name']}, {r['label']}"))
            for r in spec.get("references", [])]
    refs = [(label, record) for label, record in refs if record is not None]
    if not series:
        warnings.append(f"figure {spec['name']}: no point has a result, figure not written")
        return False
    if len(series) > len(SERIES):
        raise AssetError(f"figure {spec['name']}: at most {len(SERIES)} methods can be told apart by colour")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True)
    sizes = sorted({r["train_size"] for _, pts in series for r in pts})
    for ax, (key, title) in zip(axes, TASKS):
        for colour, (label, points) in zip(SERIES, series):
            xs = [r["train_size"] for r in points]
            ys = [r["scores"]["headline"][key] for r in points]
            if all(y is None for y in ys):
                continue
            ax.plot(xs, ys, color=colour, linewidth=2, marker="o", markersize=8,
                    markeredgecolor="white", markeredgewidth=2, label=label)
        for i, (label, record) in enumerate(refs):
            value = record["scores"]["headline"][key]
            if value is None:
                continue
            ax.axhline(value, color=REF, linewidth=1.5, linestyle=[(0, (5, 3)), (0, (1, 2))][i % 2], zorder=1)
            ax.annotate(f"{label} {value:.3f}", (0.02, value), xycoords=("axes fraction", "data"),
                        xytext=(0, 4), textcoords="offset points", ha="left", va="bottom", color=TEXT_2, fontsize=9)
        ax.set_xscale("log")
        ax.set_xticks(sizes, [f"{s:,}" for s in sizes], rotation=0, fontsize=8)
        ax.minorticks_off()
        ax.set_title(title, loc="left", fontsize=11, color=TEXT)
        ax.set_xlabel("Training reviews (log scale)")
        style_axes(ax)
    axes[0].set_ylabel(f"Macro-F1 on {split}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(spec.get("title", f"Macro-F1 on {split} against training-set size"), x=0.01, y=0.995,
                 ha="left", fontsize=13)
    fig.legend(handles, labels, loc="upper left", ncol=len(handles), frameon=False, bbox_to_anchor=(0.005, 0.93))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, out)
    return True


def figure_polarity_f1(spec: dict, warnings: list[str], out: Path) -> bool:
    """Mean F1 of the positive, neutral and negative pair labels (T2b) for each method."""
    import matplotlib.pyplot as plt
    import numpy as np
    from plot_curves import TEXT, TEXT_2, style_axes

    rows = []
    for row in spec["rows"]:
        record = load_result(row["run"], spec["split"], warnings, f"figure {spec['name']}, {row['label']}")
        if record is None or record["scores"].get("aspect_polarity") is None:
            continue
        per_label = record["scores"]["aspect_polarity"]["per_label"]
        means = {p: float(np.mean([v["f1"] for k, v in per_label.items() if k.lower().endswith("#" + p)]))
                 for p in POLARITY_COLOURS}
        rows.append((row["label"], means))
    if not rows:
        warnings.append(f"figure {spec['name']}: no method with T2b results, figure not written")
        return False

    fig, ax = plt.subplots(figsize=(max(6, 1.5 * len(rows) + 2), 4.2))
    width = 0.26
    x = np.arange(len(rows))
    for i, (polarity, colour) in enumerate(POLARITY_COLOURS.items()):
        values = [means[polarity] for _, means in rows]
        bars = ax.bar(x + (i - 1) * width, values, width - 0.03, color=colour, label=polarity,
                      edgecolor="white", linewidth=1)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=2, fontsize=8, color=TEXT_2)
    ax.set_xticks(x, [label for label, _ in rows], fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel(f"Mean F1 of the 10 pair labels ({spec['split']})")
    ax.set_title(spec.get("title", "T2b: F1 by polarity of the aspect and polarity pairs"),
                 loc="left", fontsize=12, color=TEXT, pad=28)
    ax.legend(loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(0, 1.1))
    style_axes(ax)
    fig.tight_layout()
    save(fig, out)
    return True


def figure_training_curves(spec: dict, warnings: list[str], out: Path) -> bool:
    """Per-epoch learning curves of one method, via plot_curves.draw."""
    from plot_curves import draw

    split = spec.get("split", "dev")
    runs = [r for r in (load_result(run, split, warnings, f"figure {spec['name']}") for run in spec["runs"]) if r]
    runs = [r for r in runs if r.get("method_info", {}).get("history")]
    if not runs:
        warnings.append(f"figure {spec['name']}: no run with a per-epoch history, figure not written")
        return False
    refs = []
    for ref in spec.get("references", []):
        record = load_result(ref["run"], split, warnings, f"figure {spec['name']}, {ref['label']}")
        if record is not None:
            refs.append((ref["label"], record["scores"]["headline"]))
    for suffix in (".pdf", ".png"):
        draw(runs, refs, spec.get("title"), out.with_suffix(suffix))
    return True


def save(fig, out: Path) -> None:
    import matplotlib.pyplot as plt

    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(out.with_suffix(suffix), dpi=160, facecolor="white")
        print(f"Wrote {shown_path(out.with_suffix(suffix))}")
    plt.close(fig)


FIGURES = {"learning_curve": figure_learning_curve, "polarity_f1": figure_polarity_f1,
           "training_curves": figure_training_curves}


# ----------------------------------------------------------------------------- main


def build(spec: dict, out: Path, figures: bool = True) -> list[str]:
    """Write every table and, if asked, every figure of `spec` under `out`; return the warnings."""
    warnings: list[str] = []
    for table in spec.get("tables", []):
        kind = table.get("kind", "scores")
        built = build_comparisons(table, warnings) if kind == "comparisons" else build_table(table, warnings)
        if built is None:
            continue
        for text, suffix in zip(built, (".tex", ".md")):
            path = out / "tables" / f"{table['name']}{suffix}"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"Wrote {shown_path(path)}")
    if figures:
        import matplotlib

        matplotlib.use("Agg")
        for figure in spec.get("figures", []):
            FIGURES[figure["kind"]](figure, warnings, out / "figures" / figure["name"])
    return warnings


def main() -> None:
    # Windows consoles default to a code page without Vietnamese letters, which the repository path may contain.
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", type=Path, default=ROOT / "report" / "assets.json",
                        help="what each table and figure shows (default: report/assets.json)")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "report", help="output folder")
    parser.add_argument("--no-figures", action="store_true", help="tables only; needs no matplotlib")
    args = parser.parse_args()

    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    try:
        warnings = build(spec, args.out, figures=not args.no_figures)
    except AssetError as err:
        sys.exit(f"error: {err}")
    except ModuleNotFoundError as err:
        sys.exit(f"error: {err}. Figures need matplotlib: uv run --with matplotlib ..., or pass --no-figures")
    for warning in warnings:
        print(f"warning: {warning}")
    print(f"{len(warnings)} warning(s)" if warnings else "No warnings.")


if __name__ == "__main__":
    main()
