"""Build the WP2 report, figure and two slide drafts from saved scores only."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean

from wp2_train import LEVELS, METHODS, ROOT, read_dev, result_path, winner

KEYS = ("polarity_macro_f1", "aspect_macro_f1", "pair_macro_f1")
TASKS = ("T1", "T2a", "T2b")
NAMES = {"phobert": "PhoBERT", "visobert": "ViSoBERT"}
OUT = ROOT / "docs" / "wp2"


def read_test(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["split"] != "test" or record["scores"]["n_reviews"] != 2224:
        raise ValueError(f"Expected a complete UIT-ViSFD test result in {path}")
    values = tuple(record["scores"]["headline"][key] for key in KEYS)
    if not all(isinstance(v, (float, int)) and 0 <= v <= 1 for v in values):
        raise ValueError(f"Incomplete scores in {path}")
    return record, values


def curve(paths):
    data, sizes, methods = {}, {}, set()
    for path in paths:
        row, values = read_test(path)
        methods.add(row["method"])
        p = row["train_fraction"] * 100
        if p not in LEVELS or p in data:
            raise ValueError(f"Unexpected or duplicate training fraction in {path}")
        data[p] = values
        sizes[p] = row["train_size"]
    if len(methods) != 1 or set(data) != set(LEVELS):
        raise ValueError("Provide one method with all five fractions")
    return data, sizes


def crossings(m5, m7):
    """First strictly better sampled point per task, then on all three at once."""
    return [next((p for p in LEVELS if all(m5[p][j] > m7[j] for j in group)), None)
            for group in [(0,), (1,), (2,), (0, 1, 2)]]


def shortfalls(method, baseline):
    """Localize a missed target to the class with the largest F1 gap."""
    current, scores = read_test(result_path(method, 100, "test"))
    reference = baseline["scores"]
    parts = [("polarity", "per_class"), ("aspect_detection", "per_aspect"),
             ("aspect_polarity", "per_label")]
    notes = []
    for task, key, value, (section, group) in zip(TASKS, KEYS, scores, parts):
        if value > reference["headline"][key]:
            continue
        ours = current["scores"][section][group]
        theirs = reference[section][group]
        label = min(ours, key=lambda k: ours[k]["f1"] - theirs[k]["f1"])
        row = ours[label]
        notes.append(f"On {task}, {NAMES[method]} had its lowest F1 relative to M3 on "
                     f"{label} ({row['f1']:.3f} vs {theirs[label]['f1']:.3f}, "
                     f"{row['support']} gold examples).")
    return notes


def draw(name, m5, m3, m7):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
    os.environ.setdefault("MPL_IGNORE_SYSTEM_FONTS", "1")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    titles = ["T1   Review polarity", "T2a   Aspect detection", "T2b   Aspect and polarity"]
    for i, ax in enumerate(axes):
        ax.set_title(titles[i], loc="left", weight="bold", color="#182e43", pad=14)
        for data, label, color, marker in [(m5, f"M5   {name}", "#006b69", "o"),
                                           (m3, "M3   TF-IDF + LR", "#bb4d17", "s")]:
            if data:
                ax.plot(LEVELS, [data[p][i] for p in LEVELS], marker=marker, lw=2.3,
                        color=color, label=label)
        if m7:
            ax.axhline(m7[i], linestyle="--", color="#675191", label="M7   10-shot")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#d7dfe3")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.set_xticks(LEVELS, [f"{p}%" for p in LEVELS])
        ax.get_xticklabels()[0].set_horizontalalignment("right")
        ax.set_xlim(-6, 105)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Test macro-F1")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.supxlabel("Share of labeled training reviews", y=0.04, fontsize=11)
    fig.subplots_adjust(top=0.76, bottom=0.21, left=0.065, right=0.98, wspace=0.14)
    fig.savefig(OUT / "learning_curve.png", dpi=180)
    plt.close(fig)


def table(rows):
    return "\n".join(["| Model or sample | T1 | T2a | T2b |", "|---|---:|---:|---:|"] +
                     [f"| {label} | " + " | ".join(f"{x:.3f}" for x in scores) + " |"
                      for label, scores in rows])


def compare(name, full, m3, m7, m5):
    rq3 = "The comparison with M3 is pending WP4’s test results."
    if m3:
        lines = []
        for method, scores in full.items():
            delta = [x - y for x, y in zip(scores, m3[100])]
            wins = sum(d > 0 for d in delta)
            detail = ", ".join(f"{task} {d:+.3f}" for task, d in zip(TASKS, delta))
            lines.append(f"{NAMES[method]} beat M3 on {wins} of 3 tasks ({detail} macro-F1).")
        rq3 = " ".join(lines)
    rq4 = "The crossover with M7 is pending WP1’s 10-shot test results."
    if m7:
        points = crossings(m5, m7)
        detail = ", ".join(f"{task} {p}%" if p else f"{task} never"
                           for task, p in zip(TASKS, points))
        together = (f"{points[3]}% was the first share that beat M7 on all three tasks."
                    if points[3] else "No tested share beat M7 on all three tasks.")
        rq4 = f"First sampled share where {name} beat M7 by task — {detail}. {together}"
    return rq3, rq4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m3", nargs=5, type=Path, help="WP4 test JSONs, any order")
    parser.add_argument("--m7", type=Path, help="WP1 10-shot test JSON",
                        default=ROOT / "results/llm-prompting/5c850c1c-seed0/test.json")
    args = parser.parse_args()
    selected = winner()
    name = NAMES[selected]
    results = {m: read_test(result_path(m, 100, "test")) for m in METHODS}
    full = {m: results[m][1] for m in METHODS}
    by_polarity = {}
    for m, (record, _) in results.items():
        pairs = record["scores"]["aspect_polarity"]["per_label"]
        by_polarity[m] = [mean(v["f1"] for k, v in pairs.items() if k.endswith("#" + p))
                          for p in ("positive", "neutral", "negative")]
    lead = full["phobert"][2] - full["visobert"][2]
    m5, sizes = curve(result_path(selected, p, "test") for p in LEVELS)
    m3 = m7 = None
    notes = []
    if args.m3:
        m3, other_sizes = curve(args.m3)
        if sizes != other_sizes:
            raise ValueError("M3 and M5 training sizes differ")
        baseline = next(row for row, _ in map(read_test, args.m3) if row["train_fraction"] == 1)
        for method in METHODS:
            notes.extend(shortfalls(method, baseline))
    if args.m7:
        prompt, m7 = read_test(args.m7)
        if prompt["config"].get("k") != 10 or prompt["config"].get("prompt") != "few-shot":
            raise ValueError("Expected M7 with 10 examples")
    OUT.mkdir(parents=True, exist_ok=True)
    draw(name, m5, m3, m7)
    rq3, rq4 = compare(name, full, m3, m7, m5)
    rows = [(NAMES[m], full[m]) for m in METHODS]
    if m3:
        rows.append(("M3", m3[100]))
    if m7:
        rows.append((f"M7 ({prompt['config']['model'].split('/')[-1]}, 10-shot)", m7))
    summary = table(rows)
    points = table([(f"{p}% ({sizes[p]:,})", m5[p]) for p in LEVELS])
    audit = []
    for m in METHODS:
        dev = read_dev(m, 100)
        info = dev["method_info"]
        first = info["history"][0]
        audit.append(f"| {NAMES[m]} | {first['seconds']:.2f} | {first['peak_allocated_mib']:,} | "
                     f"{info['selected_epoch']} | {dev['scores']['headline']['pair_macro_f1']:.4f} |")
    gap = m5[100][2] - m5[50][2]
    trend = f"With half the labels, {name} scored {m5[50][2]:.3f} on T2b, compared with {m5[100][2]:.3f} on the full set."
    report = f"""# M5 and sample efficiency

## Two Vietnamese encoders

We fine-tuned PhoBERT on normalized reviews segmented with PyVi and ViSoBERT on the original text.
Neither model used star ratings. Each encoder learned ten attention distributions over the tokens,
one for each aspect. A four-class classifier per aspect predicted absence, positive, neutral or negative.
For T2a, any sentiment counted as a mention. T2b also required the matching sentiment.
For T1, we chose the highest-scoring sentiment for GENERAL even if absence ranked first.
The evaluator scored T1 only on reviews with a gold GENERAL label.

We used AdamW with learning rates of 0.00003 for the encoder and 0.001 for the new layers,
batches of 32, at most 128 tokens and dropout of 0.15 on the pooled features.
Cross-entropy weights were 0.23 for absence, 1 for positive and negative, and 2 for neutral.
We selected among epochs 1, 3 and 5 by dev T2b macro-F1. Each run used seed 0.

| Encoder | First epoch (s) | Peak allocated GPU memory (MiB) | Epoch selected | Dev T2b |
|---|---:|---:|---:|---:|
{chr(10).join(audit)}

First-epoch measurements cover training on 7,786 reviews on an RTX 3060. They exclude tokenization and dev scoring.

## RQ3 · Full training set

Test macro-F1 on UIT-ViSFD, with 2,224 reviews for T2 and 1,381 for T1.

{summary}

ViSoBERT scored higher on review polarity and aspect detection. PhoBERT led by {lead:.3f}
on aspect and polarity. The largest gap was on neutral pairs. Averaging F1 across
the ten aspects separately for each polarity gave the following breakdown of T2b.

| Encoder | Positive | Neutral | Negative |
|---|---:|---:|---:|
{chr(10).join(f"| {NAMES[m]} | " + " | ".join(f"{v:.3f}" for v in by_polarity[m]) + " |" for m in METHODS)}

The encoder and input preprocessing changed together, so these scores cannot isolate
the effect of word segmentation.

{rq3}{' ' + ' '.join(notes) if notes else ''}

## RQ4 · Sample efficiency

We selected {name} using full-data dev T2b and trained it from the same pretrained weights
on each nested subset. WP1 stratified these subsets by GENERAL polarity, with a separate
group for reviews without GENERAL. All points use the same test split.

{points}

![Test macro-F1 by share of labeled training reviews](learning_curve.png)

{trend} Doubling the labeled set from 50% to 100% changed T2b by {gap:+.3f}
macro-F1 and T1 by {m5[100][0] - m5[50][0]:+.3f}. Review polarity was already
within {m5[100][0] - m5[25][0]:.3f} of its full-data score at 25%.
{rq4}

The five sampled shares give a discrete comparison. A single seed cannot establish
how much the scores vary with initialization or the choice of training examples.
"""
    slides = f"""# Slide 1 · PhoBERT led on aspect sentiment by {lead:.3f} macro-F1

PhoBERT used segmented text. ViSoBERT used raw text. Both predicted a sentiment or absence for each of ten aspects.

{summary}

T1 measures review polarity, T2a measures aspect detection and T2b requires the correct aspect and sentiment.
All scores are test macro-F1.

{rq3}

**Speaker notes** — ViSoBERT led on T1 and T2a. For neutral aspect labels, PhoBERT averaged {by_polarity["phobert"][1]:.3f} F1 versus {by_polarity["visobert"][1]:.3f} for ViSoBERT. We selected {name} for the curve using dev T2b. Each model used seed 0.

---

# Slide 2 · {name} gained {gap:.3f} on T2b when the training set doubled from 50% to 100%

![Macro-F1 on the same test reviews at five training sizes](learning_curve.png)

{trend}

{rq4}

**Speaker notes** — Each larger subset contains the smaller ones. A crossover means a strictly higher score at a measured training size.
"""
    (OUT / "report.md").write_text(report, encoding="utf-8")
    (OUT / "slides.md").write_text(slides, encoding="utf-8")


if __name__ == "__main__":
    main()
