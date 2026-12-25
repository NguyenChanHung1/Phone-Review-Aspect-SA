"""Plug-and-play error analysis script for Phone-Review-Aspect-SA.

Scans `outputs/<method>/<run_id>/<split>.jsonl` paired with
`results/<method>/<run_id>/<split>.json` (with optional WP4 reference fallback
via `--wp4-ref-dir` or `git show origin/star-tfidf-cnn:<path>` and optional
`--fallback-outputs-dir` for backup inspection).

Priority target methods (T2-capable official models):
    phobert, visobert, llm-prompting, vit5, tfidf-logreg, cnn-kim

If none of the priority T2 models have `<split>.jsonl` predictions in
`outputs/` yet, falls back gracefully to any available official non-majority
runs (e.g., WP5 `lexicon` and `pmi`) and clearly annotates in the generated
table captions which methods were analyzed and which remain pending.

Outputs:
  - outputs/error_analysis/error_samples.csv
  - outputs/error_analysis/error_summary.json
  - report/tables/error_analysis.md
  - report/tables/error_analysis.tex
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from phone_aspect_sa.data import Review, load_split
from phone_aspect_sa.predictions import Prediction, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUTPUTS_DIR = ROOT / "outputs"
EA_OUT_DIR = OUTPUTS_DIR / "error_analysis"
TABLES_DIR = ROOT / "report" / "tables"

PRIORITY_METHODS: tuple[str, ...] = (
    "phobert",
    "visobert",
    "llm-prompting",
    "vit5",
    "tfidf-logreg",
    "cnn-kim",
)

EXPECTED_RUNS: tuple[tuple[str, str | None, str], ...] = (
    ("phobert", "wp2-100", "WP2 PhoBERT (100%)"),
    ("visobert", "wp2-100", "WP2 ViSoBERT (100%)"),
    ("llm-prompting", "5c850c1c-seed0", "WP1 Qwen3-14B few-shot k=10 (Hung)"),
    ("vit5", None, "WP3 ViT5 InstructABSA"),
    ("tfidf-logreg", "48318447-seed0", "WP4 TF-IDF+LogReg (100%)"),
    ("cnn-kim", "66e5c623-seed0", "WP4 Kim-CNN (100%)"),
)

FALLBACK_OFFICIAL_RUNS: tuple[tuple[str, str, str], ...] = (
    ("lexicon", "7b5797e6-seed0", "WP5 M1 Lexicon (T1-only)"),
    ("pmi", "71909649-seed0", "WP5 M2 PMI (T1-only)"),
)

NEGATION_RE = re.compile(
    r"\b(không|ko|k|kg|khong|chẳng|chả|chưa|đâu|ít)\b", re.IGNORECASE | re.UNICODE
)
TEENCODE_RE = re.compile(
    r"\b(ko|k|kg|dc|đc|vs|ntn|sp|ad|ok|oke|okela|ib|rep|đt|dt|tl|mk|mn|ng|cx|j|z|r|nc|qc|tks|bh|sd|bt|bth|wa|qá|nt|ak|lun|zậy|ae|thik|sz|đc)\b",
    re.IGNORECASE | re.UNICODE,
)
RARE_ASPECTS = frozenset({"STORAGE", "SCREEN", "DESIGN"})

CATEGORY_ORDER: tuple[str, ...] = (
    "rare_aspects",
    "neutral_class",
    "negation",
    "abbreviations_teencode",
    "implicit_sentiment",
)

CATEGORY_LABELS: dict[str, str] = {
    "negation": "Negation (Phủ định)",
    "abbreviations_teencode": "Abbreviations / Teencode (Viết tắt)",
    "neutral_class": "Neutral Class (Lớp trung tính)",
    "rare_aspects": "Rare Aspects (Khía cạnh hiếm)",
    "implicit_sentiment": "Implicit Sentiment (Cảm xúc ngầm)",
}

WP4_METHODS = frozenset({"star-rule", "tfidf-logreg", "cnn-kim"})


def escape_tex(text: str) -> str:
    """Escape LaTeX special characters in plain text."""
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
        .replace("$", "\\$")
    )


def _git_show_json(ref: str, rel_path: str) -> dict[str, Any] | None:
    """Load a JSON file from a git ref without checking out the branch."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{ref}:{rel_path}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        return json.loads(proc.stdout)
    except (OSError, json.JSONDecodeError):
        return None


def _load_result_json(
    method: str,
    run_id: str,
    split: str,
    wp4_ref_dir: Path | None = None,
    fallback_results_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Read result JSON from official results/, optional WP4 ref, or git branch."""
    rel = f"results/{method}/{run_id}/{split}.json"
    direct = ROOT / rel
    if direct.is_file():
        return json.loads(direct.read_text(encoding="utf-8"))

    if method in WP4_METHODS:
        if wp4_ref_dir is not None:
            cand = wp4_ref_dir / "results" / method / run_id / f"{split}.json"
            if not cand.is_file():
                cand = wp4_ref_dir / method / run_id / f"{split}.json"
            if cand.is_file():
                return json.loads(cand.read_text(encoding="utf-8"))
        git_data = _git_show_json("origin/star-tfidf-cnn", rel)
        if git_data is not None:
            return git_data

    if fallback_results_dir is not None:
        cand = fallback_results_dir / method / run_id / f"{split}.json"
        if cand.is_file():
            return json.loads(cand.read_text(encoding="utf-8"))

    return None


def _score_key(data: dict[str, Any] | None) -> float:
    """Ranking score for selecting the best run_id of a method."""
    if not data:
        return -1.0
    h = data.get("scores", {}).get("headline", {})
    val = h.get("pair_macro_f1")
    if val is None:
        val = h.get("polarity_macro_f1")
    return float(val) if isinstance(val, (int, float)) else -1.0


def find_best_run(
    method: str,
    split: str = "test",
    outputs_dir: Path = OUTPUTS_DIR,
    wp4_ref_dir: Path | None = None,
    fallback_results_dir: Path | None = None,
    require_full_train: bool = True,
) -> tuple[str, Path, float] | None:
    """Find the best run_id with an available `<split>.jsonl` prediction file."""
    pred_method_dir = outputs_dir / method
    if not pred_method_dir.is_dir():
        return None

    best: tuple[str, Path, float] | None = None
    candidates: list[tuple[str, Path, float]] = []

    for run_dir in sorted(pred_method_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        pred_file = run_dir / f"{split}.jsonl"
        if not pred_file.is_file():
            continue
        res_data = _load_result_json(
            method,
            run_dir.name,
            split,
            wp4_ref_dir=wp4_ref_dir,
            fallback_results_dir=fallback_results_dir,
        )
        if require_full_train and res_data is not None:
            frac = res_data.get("train_fraction", 1.0)
            if isinstance(frac, (int, float)) and frac < 0.999:
                continue
        score_val = _score_key(res_data)
        candidates.append((run_dir.name, pred_file, score_val))

    if not candidates and require_full_train:
        return find_best_run(
            method,
            split=split,
            outputs_dir=outputs_dir,
            wp4_ref_dir=wp4_ref_dir,
            fallback_results_dir=fallback_results_dir,
            require_full_train=False,
        )

    for cand in candidates:
        if best is None or cand[2] > best[2]:
            best = cand
    return best


def collect_status(
    split: str = "test",
    outputs_dir: Path = OUTPUTS_DIR,
    wp4_ref_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Inspect expected official target outputs and fallback WP5 outputs."""
    target_rows: list[dict[str, Any]] = []
    for method, expected_run, label in EXPECTED_RUNS:
        if expected_run is not None:
            pred_path = outputs_dir / method / expected_run / f"{split}.jsonl"
            available = pred_path.is_file()
            run_id = expected_run
            rel_path = f"outputs/{method}/{expected_run}/{split}.jsonl"
        else:
            found = find_best_run(method, split=split, outputs_dir=outputs_dir, wp4_ref_dir=wp4_ref_dir)
            if found is not None:
                run_id, pred_path, _ = found
                available = True
                rel_path = f"outputs/{method}/{run_id}/{split}.jsonl"
            else:
                run_id = "<run_id>"
                available = False
                rel_path = f"outputs/{method}/<run_id>/{split}.jsonl"
        target_rows.append(
            {
                "method": method,
                "run_id": run_id,
                "label": label,
                "expected_path": rel_path,
                "status": "AVAILABLE" if available else "PENDING",
            }
        )

    fallback_rows: list[dict[str, Any]] = []
    for method, run_id, label in FALLBACK_OFFICIAL_RUNS:
        pred_path = outputs_dir / method / run_id / f"{split}.jsonl"
        fallback_rows.append(
            {
                "method": method,
                "run_id": run_id,
                "label": label,
                "expected_path": f"outputs/{method}/{run_id}/{split}.jsonl",
                "status": "AVAILABLE" if pred_path.is_file() else "PENDING",
            }
        )
    return target_rows, fallback_rows


def print_status_table(
    target_rows: list[dict[str, Any]],
    fallback_rows: list[dict[str, Any]],
    split: str,
) -> None:
    """Print a readable status table of available vs pending prediction files."""
    print(f"\n=== Error Analysis Prediction File Status ({split} split) ===")
    print(f"{'Status':<10} {'Method':<14} {'Expected Path':<48} {'Note'}")
    print("-" * 106)
    for row in target_rows:
        print(f"{row['status']:<10} {row['method']:<14} {row['expected_path']:<48} {row['label']}")
    print("-" * 106)
    for row in fallback_rows:
        print(f"{row['status']:<10} {row['method']:<14} {row['expected_path']:<48} {row['label']}")
    print()


def categorize_error(review: Review, pred: Prediction) -> tuple[str, list[str]]:
    """Assign primary category and all matching tags for an erroneous prediction."""
    tags: list[str] = []
    text = review.text

    if NEGATION_RE.search(text):
        tags.append("negation")
    if TEENCODE_RE.search(text):
        tags.append("abbreviations_teencode")

    gold_pol = review.polarity
    has_neutral = (
        gold_pol == "neutral"
        or pred.polarity == "neutral"
        or (review.aspects is not None and "neutral" in review.aspects.values())
        or (pred.aspects is not None and "neutral" in pred.aspects.values())
    )
    if has_neutral:
        tags.append("neutral_class")

    gold_aspects = set(review.aspects.keys()) if review.aspects else set()
    pred_aspects = set(pred.aspects.keys()) if pred.aspects else set()
    if (gold_aspects | pred_aspects) & RARE_ASPECTS:
        tags.append("rare_aspects")

    if not tags:
        tags.append("implicit_sentiment")
    elif any(m in text.lower() for m in ("nhưng", "tuy", "mặc dù", "tạm", "bình thường")):
        tags.append("implicit_sentiment")

    # Verified priority hierarchy: objective label-level categories first.
    primary = next((c for c in CATEGORY_ORDER if c in tags), "implicit_sentiment")
    return primary, tags


def is_error(review: Review, pred: Prediction) -> tuple[bool, str]:
    """Return (True, error_type) if prediction disagrees with gold on T1 or T2."""
    t1_err = review.polarity is not None and pred.polarity != review.polarity
    t2_err = False
    if pred.aspects is not None and review.aspects is not None:
        t2_err = dict(pred.aspects) != dict(review.aspects)
    if t1_err and t2_err:
        return True, "both_t1_t2"
    if t1_err:
        return True, "t1_polarity"
    if t2_err:
        return True, "t2_aspect"
    return False, ""


def run_error_analysis(
    split: str = "test",
    sample_size: int = 100,
    seed: int = 0,
    methods: list[str] | None = None,
    wp4_ref_dir: Path | None = None,
    fallback_outputs_dir: Path | None = None,
) -> dict[str, Any]:
    reviews = load_split(split)
    by_id = {r.id: r for r in reviews}

    target_rows, fallback_rows = collect_status(
        split=split, outputs_dir=OUTPUTS_DIR, wp4_ref_dir=wp4_ref_dir
    )
    print_status_table(target_rows, fallback_rows, split=split)

    used_fallback = False
    source_outputs_dir = OUTPUTS_DIR
    source_results_dir: Path | None = None
    source_note = "official outputs/"

    if methods is not None:
        selected_methods = list(methods)
    else:
        available_priority = [
            m
            for m in PRIORITY_METHODS
            if find_best_run(m, split=split, outputs_dir=OUTPUTS_DIR, wp4_ref_dir=wp4_ref_dir)
            is not None
        ]
        if available_priority:
            selected_methods = available_priority
        else:
            # Check any other non-majority official outputs/ (e.g., WP5 lexicon, pmi)
            other_official = sorted(
                d.name
                for d in OUTPUTS_DIR.iterdir()
                if d.is_dir()
                and d.name not in ("majority", "error_analysis")
                and find_best_run(d.name, split=split, outputs_dir=OUTPUTS_DIR, wp4_ref_dir=wp4_ref_dir)
                is not None
            ) if OUTPUTS_DIR.is_dir() else []
            if other_official:
                selected_methods = other_official
                used_fallback = True
                source_note = "official WP5 T1-only fallback outputs/"
            elif fallback_outputs_dir is not None and fallback_outputs_dir.is_dir():
                backup_out = fallback_outputs_dir / "outputs" if (fallback_outputs_dir / "outputs").is_dir() else fallback_outputs_dir
                backup_res = fallback_outputs_dir / "results" if (fallback_outputs_dir / "results").is_dir() else None
                backup_avail = [
                    m
                    for m in PRIORITY_METHODS
                    if find_best_run(
                        m,
                        split=split,
                        outputs_dir=backup_out,
                        wp4_ref_dir=wp4_ref_dir,
                        fallback_results_dir=backup_res,
                    )
                    is not None
                ]
                selected_methods = backup_avail
                source_outputs_dir = backup_out
                source_results_dir = backup_res
                used_fallback = True
                source_note = f"backup directory ({fallback_outputs_dir.name})"
            else:
                selected_methods = []

    rng = random.Random(seed)
    all_errors: list[dict[str, Any]] = []
    per_method_stats: dict[str, dict[str, Any]] = {}

    for method in selected_methods:
        found = find_best_run(
            method,
            split=split,
            outputs_dir=source_outputs_dir,
            wp4_ref_dir=wp4_ref_dir,
            fallback_results_dir=source_results_dir,
        )
        if found is None:
            continue
        run_id, pred_path, _ = found
        preds = read_jsonl(pred_path)
        method_errors: list[dict[str, Any]] = []
        for pred in preds:
            rev = by_id[pred.id]
            err, err_type = is_error(rev, pred)
            if not err:
                continue
            primary, tags = categorize_error(rev, pred)
            method_errors.append(
                {
                    "method": method,
                    "run_id": run_id,
                    "split": split,
                    "review_id": rev.id,
                    "error_type": err_type,
                    "primary_category": primary,
                    "tags": ";".join(tags),
                    "gold_polarity": rev.polarity or "",
                    "pred_polarity": pred.polarity,
                    "gold_aspects": json.dumps(dict(rev.aspects or {}), ensure_ascii=False),
                    "pred_aspects": (
                        json.dumps(dict(pred.aspects or {}), ensure_ascii=False)
                        if pred.aspects is not None
                        else "null"
                    ),
                    "text": rev.text.replace("\n", " ").strip(),
                }
            )
        per_method_stats[method] = {
            "run_id": run_id,
            "total_reviews": len(preds),
            "total_errors": len(method_errors),
            "error_rate": round(len(method_errors) / max(len(preds), 1), 4),
            "prediction_path": str(pred_path.relative_to(ROOT))
            if pred_path.is_relative_to(ROOT)
            else str(pred_path),
        }
        all_errors.extend(method_errors)

    # Stratified sample evenly across analyzed methods
    sampled: list[dict[str, Any]] = []
    if len(all_errors) <= sample_size:
        sampled = list(all_errors)
    else:
        by_method: dict[str, list[dict[str, Any]]] = {}
        for item in all_errors:
            by_method.setdefault(item["method"], []).append(item)
        per_m = max(1, sample_size // max(len(by_method), 1))
        leftover: list[dict[str, Any]] = []
        for _, items in sorted(by_method.items()):
            rng.shuffle(items)
            sampled.extend(items[:per_m])
            leftover.extend(items[per_m:])
        if len(sampled) < sample_size and leftover:
            rng.shuffle(leftover)
            sampled.extend(leftover[: sample_size - len(sampled)])
        sampled = sampled[:sample_size]

    primary_counts = Counter(e["primary_category"] for e in sampled)
    tag_counts = Counter(t for e in sampled for t in e["tags"].split(";") if t)

    analyzed_list = sorted(per_method_stats.keys())
    pending_list = [r["method"] for r in target_rows if r["method"] not in per_method_stats]

    summary: dict[str, Any] = {
        "split": split,
        "seed": seed,
        "sample_size": len(sampled),
        "used_fallback": used_fallback,
        "source_note": source_note,
        "methods_analyzed": per_method_stats,
        "methods_pending": pending_list,
        "priority_hierarchy": list(CATEGORY_ORDER),
        "expected_status": target_rows,
        "fallback_status": fallback_rows,
        "primary_category_counts": {c: int(primary_counts[c]) for c in CATEGORY_ORDER},
        "multi_label_tag_counts": {c: int(tag_counts[c]) for c in CATEGORY_ORDER},
    }

    EA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Write CSV
    csv_path = EA_OUT_DIR / "error_samples.csv"
    fieldnames = [
        "method",
        "run_id",
        "split",
        "review_id",
        "error_type",
        "primary_category",
        "tags",
        "gold_polarity",
        "pred_polarity",
        "gold_aspects",
        "pred_aspects",
        "text",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sampled)

    # Write JSON summary
    json_path = EA_OUT_DIR / "error_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build annotation string for analyzed vs pending methods
    analyzed_str = ", ".join(analyzed_list) if analyzed_list else "none"
    pending_str = ", ".join(pending_list) if pending_list else "none"
    fallback_note_md = (
        f" (fallback: {source_note}; T2 target models pending)"
        if used_fallback
        else ""
    )

    total_s = max(len(sampled), 1)
    # Write Markdown summary table
    md_lines = [
        f"# Error Analysis Summary ({split} split, n={len(sampled)} sampled errors){fallback_note_md}",
        "",
        f"- **Methods analyzed:** {analyzed_str}",
        f"- **Target T2 models pending `test.jsonl`:** {pending_str}",
        f"- **Primary priority hierarchy:** `{' > '.join(CATEGORY_ORDER)}`",
        "",
        "| Error Category | Multi-label Tag Hits | Tag Share (%) | Primary Count | Primary Share (%) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cat in CATEGORY_ORDER:
        c = primary_counts[cat]
        tc = tag_counts[cat]
        md_lines.append(
            f"| {CATEGORY_LABELS[cat]} | {tc} | {100.0 * tc / total_s:.1f}% | {c} | {100.0 * c / total_s:.1f}% |"
        )
    (TABLES_DIR / "error_analysis.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Write LaTeX table (strictly escaped)
    if used_fallback:
        caption_detail = (
            f"Analyzed available fallback runs ({escape_tex(analyzed_str)}); "
            f"target T2 prediction files pending for {escape_tex(pending_str)}."
        )
    elif pending_list:
        caption_detail = (
            f"Analyzed: {escape_tex(analyzed_str)}; pending: {escape_tex(pending_str)}."
        )
    else:
        caption_detail = f"Analyzed all target models: {escape_tex(analyzed_str)}."

    caption = (
        f"Distribution of sampled error categories ($n={len(sampled)}$) on the "
        f"{escape_tex(split)} split, reporting multi-label tag hits (\\%) alongside "
        f"mutually exclusive primary counts. {caption_detail}"
    )

    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{" + caption + "}",
        "\\label{tab:error-analysis}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Error Category & Tag Hits & Tag (\\%) & Primary & Primary (\\%) \\\\",
        "\\midrule",
    ]
    for cat in CATEGORY_ORDER:
        c = primary_counts[cat]
        tc = tag_counts[cat]
        label = escape_tex(CATEGORY_LABELS[cat])
        tex_lines.append(
            f"{label} & {tc} & {100.0 * tc / total_s:.1f}\\% & {c} & {100.0 * c / total_s:.1f}\\% \\\\"
        )
    tex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )
    (TABLES_DIR / "error_analysis.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    print(
        f"Error analysis complete: n={len(sampled)} sampled errors from [{analyzed_str}] "
        f"(pending: [{pending_str}])."
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--wp4-ref-dir", type=Path, default=None)
    parser.add_argument("--fallback-outputs-dir", type=Path, default=None)
    args = parser.parse_args()

    summary = run_error_analysis(
        split=args.split,
        sample_size=args.sample_size,
        seed=args.seed,
        methods=args.methods,
        wp4_ref_dir=args.wp4_ref_dir,
        fallback_outputs_dir=args.fallback_outputs_dir,
    )
    print(
        json.dumps(
            {
                "split": summary["split"],
                "sample_size": summary["sample_size"],
                "used_fallback": summary["used_fallback"],
                "methods_analyzed": summary["methods_analyzed"],
                "primary_category_counts": summary["primary_category_counts"],
                "multi_label_tag_counts": summary["multi_label_tag_counts"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
