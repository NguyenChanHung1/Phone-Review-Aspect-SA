"""Build all WP5 report tables, figures, and error analysis outputs in one command.

Usage:
    uv run --with matplotlib python scripts/build_wp5_report_assets.py

Optional flags:
    --skip-error-analysis       Skip invoking scripts/error_analysis.py.
    --fallback-vit5-backup DIR  Ingest ViT5 JSONs from a backup dir (default: off).
    --wp4-ref-dir DIR           Optional fallback directory for WP4 JSONs.
    --fallback-outputs-dir DIR  Passed through to error_analysis.py if desired.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phone_aspect_sa.labels import ASPECTS

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "report"
TABLES_DIR = REPORT_DIR / "tables"
FIGURES_DIR = REPORT_DIR / "figures"

# Exact official test reference for Majority baseline (only dev.json is on main).
MAJORITY_TEST_REF = {
    "polarity_macro_f1": 0.281,
    "polarity_accuracy": 0.727,
    "aspect_macro_f1": 0.146,
    "pair_macro_f1": 0.035,
    "pair_micro_f1": 0.288,
}

# Exact nested stratified train subset sizes (seed=0, N_train=7,786).
SUBSET_COUNTS = {
    0.01: 77,
    0.10: 779,
    0.25: 1946,
    0.50: 3893,
    1.00: 7786,
}

# Publication palette (colorblind-safe Okabe-Ito inspired).
PALETTE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "slate": "#5C6B73",
    "dark": "#222222",
}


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


def fmt_score(val: float | None, digits: int = 3, bold: bool = False) -> str:
    if val is None:
        return "---"
    s = f"{val:.{digits}f}"
    return f"\\textbf{{{s}}}" if bold else s


def _git_show_json(ref: str, rel_path: str) -> dict[str, Any] | None:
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


def load_json(rel_path: str, wp4_ref_dir: Path | None = None) -> dict[str, Any]:
    """Load official JSON from results/, falling back to wp4_ref_dir or git ref."""
    direct = ROOT / rel_path
    if direct.is_file():
        return json.loads(direct.read_text(encoding="utf-8"))

    if wp4_ref_dir is not None:
        for cand in (wp4_ref_dir / rel_path, wp4_ref_dir / Path(rel_path).relative_to("results")):
            if cand.is_file():
                return json.loads(cand.read_text(encoding="utf-8"))

    git_data = _git_show_json("origin/star-tfidf-cnn", rel_path)
    if git_data is not None:
        return git_data

    raise FileNotFoundError(f"Could not find required official JSON: {rel_path}")


def load_optional_json(rel_path: str) -> dict[str, Any] | None:
    p = ROOT / rel_path
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def load_vit5_runs(fallback_vit5_backup: Path | None = None) -> list[dict[str, Any]]:
    """Auto-load official results/vit5/*/*.json, or optional backup if flagged."""
    search_root: Path | None = None
    is_backup = False
    official = RESULTS_DIR / "vit5"
    if official.is_dir() and any(official.rglob("*.json")):
        search_root = official
    elif fallback_vit5_backup is not None:
        cand = fallback_vit5_backup
        if (cand / "results" / "vit5").is_dir():
            cand = cand / "results" / "vit5"
        elif (cand / "vit5").is_dir():
            cand = cand / "vit5"
        if cand.is_dir() and any(cand.rglob("*.json")):
            search_root = cand
            is_backup = True

    if search_root is None:
        return []

    by_variant: dict[str, dict[str, Any]] = {}
    for run_dir in sorted(search_root.iterdir()):
        if not run_dir.is_dir():
            continue
        dev_p = run_dir / "dev.json"
        test_p = run_dir / "test.json"
        dev_d = json.loads(dev_p.read_text(encoding="utf-8")) if dev_p.is_file() else None
        test_d = json.loads(test_p.read_text(encoding="utf-8")) if test_p.is_file() else None
        ref = test_d or dev_d
        if ref is None:
            continue
        cfg = ref.get("config", {})
        variant = str(cfg.get("prompt_style") or cfg.get("instruction") or cfg.get("prompt") or run_dir.name)
        by_variant[variant] = {
            "variant": variant,
            "run_id": run_dir.name,
            "dev": dev_d,
            "test": test_d,
            "is_backup": is_backup,
        }

    order = {"none": 0, "task_def": 1, "task_def_2shot": 2}
    return sorted(by_variant.values(), key=lambda r: (order.get(r["variant"], 9), r["variant"]))


def save_figure(fig: plt.Figure, stem: str) -> None:
    """Save both deterministic PDF and PNG figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    png_path = FIGURES_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(png_path, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def setup_mpl_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#dddddd",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def collect_all_data(
    wp4_ref_dir: Path | None = None,
    fallback_vit5_backup: Path | None = None,
) -> dict[str, Any]:
    """Load all official JSON records needed for tables and figures."""
    maj_test = load_optional_json("results/majority/44136fa3-seed0/test.json")
    maj_dev = load_json("results/majority/44136fa3-seed0/dev.json")

    star_test = load_json("results/star-rule/44136fa3-seed0/test.json", wp4_ref_dir)
    lex_dev = load_json("results/lexicon/7b5797e6-seed0/dev.json")
    lex_test = load_json("results/lexicon/7b5797e6-seed0/test.json")
    pmi_dev = load_json("results/pmi/71909649-seed0/dev.json")
    pmi_test = load_json("results/pmi/71909649-seed0/test.json")

    tfidf_test = load_json("results/tfidf-logreg/48318447-seed0/test.json", wp4_ref_dir)
    tfidf_curve = {
        0.01: load_json("results/tfidf-logreg/48318447-f0.01-seed0/dev.json", wp4_ref_dir),
        0.10: load_json("results/tfidf-logreg/48318447-f0.1-seed0/dev.json", wp4_ref_dir),
        0.25: load_json("results/tfidf-logreg/48318447-f0.25-seed0/dev.json", wp4_ref_dir),
        0.50: load_json("results/tfidf-logreg/48318447-f0.5-seed0/dev.json", wp4_ref_dir),
        1.00: load_json("results/tfidf-logreg/48318447-seed0/dev.json", wp4_ref_dir),
    }
    cnn_test = load_json("results/cnn-kim/66e5c623-seed0/test.json", wp4_ref_dir)

    phobert_test = load_json("results/phobert/wp2-100/test.json")
    phobert_dev = load_json("results/phobert/wp2-100/dev.json")
    phobert_curve = {
        0.01: load_json("results/phobert/wp2-1/test.json"),
        0.10: load_json("results/phobert/wp2-10/test.json"),
        0.25: load_json("results/phobert/wp2-25/test.json"),
        0.50: load_json("results/phobert/wp2-50/test.json"),
        1.00: phobert_test,
    }
    visobert_test = load_json("results/visobert/wp2-100/test.json")
    visobert_dev = load_json("results/visobert/wp2-100/dev.json")

    llm_runs = {
        ("Qwen3-8B-AWQ", "zero-shot"): (
            load_json("results/llm-prompting/3002ee76-seed0/dev.json"),
            load_json("results/llm-prompting/3002ee76-seed0/test.json"),
        ),
        ("Qwen3-8B-AWQ", "few-shot"): (
            load_json("results/llm-prompting/5a31cb11-seed0/dev.json"),
            load_json("results/llm-prompting/5a31cb11-seed0/test.json"),
        ),
        ("Qwen3-8B-AWQ", "three-hop"): (
            load_json("results/llm-prompting/4438380c-seed0/dev.json"),
            load_json("results/llm-prompting/4438380c-seed0/test.json"),
        ),
        ("Qwen3-14B-AWQ", "zero-shot"): (
            load_json("results/llm-prompting/4c83992a-seed0/dev.json"),
            load_json("results/llm-prompting/4c83992a-seed0/test.json"),
        ),
        ("Qwen3-14B-AWQ", "few-shot"): (
            load_json("results/llm-prompting/5c850c1c-seed0/dev.json"),
            load_json("results/llm-prompting/5c850c1c-seed0/test.json"),
        ),
        ("Qwen3-14B-AWQ", "three-hop"): (
            load_json("results/llm-prompting/891d6ecd-seed0/dev.json"),
            load_json("results/llm-prompting/891d6ecd-seed0/test.json"),
        ),
    }

    k_ablation_dev = {
        1: load_json("results/llm-prompting/62402f2f-seed0/dev.json"),
        3: load_json("results/llm-prompting/dca25223-seed0/dev.json"),
        5: load_json("results/llm-prompting/e88bc259-seed0/dev.json"),
        10: load_json("results/llm-prompting/5c850c1c-seed0/dev.json"),
        20: load_json("results/llm-prompting/cf3a72c1-seed0/dev.json"),
    }

    cmp_rq1 = load_json("results/compare/rq1-star-vs-tfidf-test.json", wp4_ref_dir)
    cmp_m3_m4 = load_json("results/compare/m3-vs-m4-test.json", wp4_ref_dir)

    vit5_runs = load_vit5_runs(fallback_vit5_backup=fallback_vit5_backup)

    return {
        "maj_test": maj_test,
        "maj_dev": maj_dev,
        "star_test": star_test,
        "lex_dev": lex_dev,
        "lex_test": lex_test,
        "pmi_dev": pmi_dev,
        "pmi_test": pmi_test,
        "tfidf_test": tfidf_test,
        "tfidf_curve": tfidf_curve,
        "cnn_test": cnn_test,
        "phobert_dev": phobert_dev,
        "phobert_test": phobert_test,
        "phobert_curve": phobert_curve,
        "visobert_dev": visobert_dev,
        "visobert_test": visobert_test,
        "llm_runs": llm_runs,
        "k_ablation_dev": k_ablation_dev,
        "cmp_rq1": cmp_rq1,
        "cmp_m3_m4": cmp_m3_m4,
        "vit5_runs": vit5_runs,
    }


def _hl(d: dict[str, Any]) -> dict[str, Any]:
    return d["scores"]["headline"]


def write_main_results_table(data: dict[str, Any]) -> None:
    if data["maj_test"] is not None:
        maj_h = _hl(data["maj_test"])
        maj_label = "M0: Majority class"
        maj_note = ""
    else:
        maj_h = MAJORITY_TEST_REF
        maj_label = "M0: Majority class$^{\\dagger}$"
        maj_note = (
            " $^{\\dagger}$Only \\texttt{dev.json} is committed under "
            "\\texttt{results/majority/44136fa3-seed0/} "
            f"(dev: {_hl(data['maj_dev'])['polarity_macro_f1']:.3f} / "
            f"{_hl(data['maj_dev'])['polarity_accuracy']:.3f} / "
            f"{_hl(data['maj_dev'])['aspect_macro_f1']:.3f} / "
            f"{_hl(data['maj_dev'])['pair_macro_f1']:.3f} / "
            f"{_hl(data['maj_dev'])['pair_micro_f1']:.3f}); "
            "test values shown are the official reference."
        )

    rows: list[tuple[str, str, dict[str, Any]]] = [
        (maj_label, "None", maj_h),
        ("M0: Star-rating rule$^{\\ast}$", "None", _hl(data["star_test"])),
        ("M1: Lexicon (WP5)", "None", _hl(data["lex_test"])),
        ("M2: Turney PMI (WP5)", "Unlab.", _hl(data["pmi_test"])),
        ("M3: TF-IDF + LogReg (WP4)", "100\\%", _hl(data["tfidf_test"])),
        ("M4: CNN-Kim (WP4)", "100\\%", _hl(data["cnn_test"])),
        ("M5a: PhoBERT (WP2)", "100\\%", _hl(data["phobert_test"])),
        ("M5b: ViSoBERT (WP2)", "100\\%", _hl(data["visobert_test"])),
    ]

    vit5_runs = data["vit5_runs"]
    if vit5_runs:
        best_v = max(
            (r for r in vit5_runs if r["test"] is not None),
            key=lambda r: (_hl(r["test"]).get("pair_macro_f1") or -1.0),
            default=None,
        )
        if best_v is not None:
            tag = "backup" if best_v["is_backup"] else "WP3"
            label = f"M6: ViT5 ({escape_tex(best_v['variant'])}, {tag})"
            rows.append((label, "100\\%", _hl(best_v["test"])))
        else:
            rows.append(("M6: ViT5 InstructABSA (WP3)", "100\\%", {}))
    else:
        rows.append(("M6: ViT5 InstructABSA (WP3, pending)", "100\\%", {}))

    q8_h = _hl(data["llm_runs"][("Qwen3-8B-AWQ", "few-shot")][1])
    q14_h = _hl(data["llm_runs"][("Qwen3-14B-AWQ", "few-shot")][1])
    rows.append(("M7: Qwen3-8B-AWQ ($k=10$)", "10 ex.", q8_h))
    rows.append(("M7: Qwen3-14B-AWQ ($k=10$)", "10 ex.", q14_h))

    # Determine column maxima among evaluated models
    keys = (
        "polarity_macro_f1",
        "polarity_accuracy",
        "aspect_macro_f1",
        "pair_macro_f1",
        "pair_micro_f1",
    )
    maxima: dict[str, float] = {}
    for k in keys:
        vals = [h[k] for _, _, h in rows if isinstance(h.get(k), (int, float))]
        if vals:
            maxima[k] = max(vals)

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        (
            "\\caption{Official test-split results on UIT-ViSFD "
            "($n=2{,}224$ reviews for T2; $n=1{,}381$ with \\texttt{GENERAL} for T1; seed 0). "
            "Best value per column is bolded. "
            "$^{\\ast}$Uses star rating (\\texttt{n\\_star}); all other methods read text only."
            + maj_note
            + "}"
        ),
        "\\label{tab:main-results}",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Method & Train Data & T1 F1 & T1 Acc & T2a F1 & T2b Mac & T2b Mic \\\\",
        "\\midrule",
    ]
    for label, train_info, h in rows:
        if not h:
            lines.append(f"{label} & {train_info} & Pending & Pending & Pending & Pending & Pending \\\\")
            continue
        cells = []
        for k in keys:
            v = h.get(k)
            is_best = isinstance(v, (int, float)) and abs(v - maxima.get(k, -999.0)) < 1e-6
            cells.append(fmt_score(v, digits=3, bold=is_best))
        lines.append(f"{label} & {train_info} & " + " & ".join(cells) + " \\\\")
        if label.startswith("M2:"):
            lines.append("\\midrule")
        elif label.startswith("M5b:"):
            lines.append("\\midrule")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TABLES_DIR / "main_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_llm_prompting_table(data: dict[str, Any]) -> None:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        (
            "\\caption{WP1 M7 LLM prompting results (\\texttt{Qwen3-8B-AWQ} and "
            "\\texttt{Qwen3-14B-AWQ} via vLLM, greedy decoding, seed 0). "
            "Top block: official dev and test comparison across prompt styles. "
            "Bottom block: \\texttt{Qwen3-14B-AWQ} few-shot $k$-ablation on dev.}"
        ),
        "\\label{tab:llm-prompting}",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Model / Setting & Split & T1 F1 & T1 Acc & T2a F1 & T2b Mac & T2b Mic \\\\",
        "\\midrule",
    ]

    specs = [
        ("Qwen3-8B-AWQ", "zero-shot", "Zero-shot"),
        ("Qwen3-8B-AWQ", "few-shot", "Few-shot ($k=10$)"),
        ("Qwen3-8B-AWQ", "three-hop", "Three-hop CoT"),
        ("Qwen3-14B-AWQ", "zero-shot", "Zero-shot"),
        ("Qwen3-14B-AWQ", "few-shot", "Few-shot ($k=10$)"),
        ("Qwen3-14B-AWQ", "three-hop", "Three-hop CoT"),
    ]
    best_test_t2b = max(
        _hl(data["llm_runs"][(m, p)][1])["pair_macro_f1"] for m, p, _ in specs
    )
    best_test_t1 = max(
        _hl(data["llm_runs"][(m, p)][1])["polarity_macro_f1"] for m, p, _ in specs
    )
    best_test_t2a = max(
        _hl(data["llm_runs"][(m, p)][1])["aspect_macro_f1"] for m, p, _ in specs
    )

    for idx, (m, p, p_lbl) in enumerate(specs):
        dev_h = _hl(data["llm_runs"][(m, p)][0])
        test_h = _hl(data["llm_runs"][(m, p)][1])
        short_m = "8B" if "8B" in m else "14B"
        lines.append(
            f"Qwen3-{short_m} {p_lbl} & Dev & "
            f"{fmt_score(dev_h['polarity_macro_f1'])} & "
            f"{fmt_score(dev_h['polarity_accuracy'])} & "
            f"{fmt_score(dev_h['aspect_macro_f1'])} & "
            f"{fmt_score(dev_h['pair_macro_f1'])} & "
            f"{fmt_score(dev_h['pair_micro_f1'])} \\\\"
        )
        lines.append(
            f"Qwen3-{short_m} {p_lbl} & Test & "
            f"{fmt_score(test_h['polarity_macro_f1'], bold=abs(test_h['polarity_macro_f1'] - best_test_t1) < 1e-6)} & "
            f"{fmt_score(test_h['polarity_accuracy'])} & "
            f"{fmt_score(test_h['aspect_macro_f1'], bold=abs(test_h['aspect_macro_f1'] - best_test_t2a) < 1e-6)} & "
            f"{fmt_score(test_h['pair_macro_f1'], bold=abs(test_h['pair_macro_f1'] - best_test_t2b) < 1e-6)} & "
            f"{fmt_score(test_h['pair_micro_f1'])} \\\\"
        )
        if idx == 2:
            lines.append("\\midrule")

    lines.extend(
        [
            "\\midrule",
            "\\multicolumn{7}{l}{\\textit{Dev ablation: Qwen3-14B-AWQ few-shot $k \\in \\{1, 3, 5, 10, 20\\}$}} \\\\",
            "\\midrule",
        ]
    )
    k_best_t2b = max(_hl(d)["pair_macro_f1"] for d in data["k_ablation_dev"].values())
    for k in (1, 3, 5, 10, 20):
        h = _hl(data["k_ablation_dev"][k])
        lines.append(
            f"Qwen3-14B Few-shot ($k={k}$) & Dev & "
            f"{fmt_score(h['polarity_macro_f1'])} & "
            f"{fmt_score(h['polarity_accuracy'])} & "
            f"{fmt_score(h['aspect_macro_f1'])} & "
            f"{fmt_score(h['pair_macro_f1'], bold=abs(h['pair_macro_f1'] - k_best_t2b) < 1e-6)} & "
            f"{fmt_score(h['pair_micro_f1'])} \\\\"
        )

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TABLES_DIR / "llm_prompting.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_per_aspect_table(data: dict[str, Any]) -> None:
    models = [
        ("TF-IDF", data["tfidf_test"]),
        ("CNN-Kim", data["cnn_test"]),
        ("PhoBERT", data["phobert_test"]),
        ("ViSoBERT", data["visobert_test"]),
        ("Q3-14B", data["llm_runs"][("Qwen3-14B-AWQ", "few-shot")][1]),
        ("Q3-8B", data["llm_runs"][("Qwen3-8B-AWQ", "few-shot")][1]),
    ]

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        (
            "\\caption{Per-aspect detection F1 (T2a) on the UIT-ViSFD test split "
            "($n=2{,}224$). \\texttt{Q3-14B} and \\texttt{Q3-8B} denote "
            "\\texttt{Qwen3-14B-AWQ} and \\texttt{Qwen3-8B-AWQ} few-shot ($k=10$). "
            "Support indicates the number of test reviews mentioning each aspect.}"
        ),
        "\\label{tab:per-aspect}",
        "\\begin{tabular}{lr" + "c" * len(models) + "}",
        "\\toprule",
        "Aspect & Support & " + " & ".join(lbl for lbl, _ in models) + " \\\\",
        "\\midrule",
    ]
    for aspect in ASPECTS:
        sup = data["phobert_test"]["scores"]["aspect_detection"]["per_aspect"][aspect]["support"]
        vals = [d["scores"]["aspect_detection"]["per_aspect"][aspect]["f1"] for _, d in models]
        mx = max(vals)
        cells = [fmt_score(v, digits=3, bold=abs(v - mx) < 1e-6) for v in vals]
        lines.append(f"{escape_tex(aspect)} & {sup} & " + " & ".join(cells) + " \\\\")

    lines.append("\\midrule")
    macs = [_hl(d)["aspect_macro_f1"] for _, d in models]
    mx_mac = max(macs)
    lines.append(
        "\\textbf{Macro-F1} & --- & "
        + " & ".join(fmt_score(v, digits=3, bold=abs(v - mx_mac) < 1e-6) for v in macs)
        + " \\\\"
    )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TABLES_DIR / "per_aspect_f1.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_learning_curve_table(data: dict[str, Any]) -> None:
    q14 = _hl(data["llm_runs"][("Qwen3-14B-AWQ", "few-shot")][1])
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        (
            "\\caption{Sample-efficiency learning curves across nested stratified training subsets "
            "(seed 0). Top: WP2 PhoBERT evaluated on the official \\textbf{test} split compared "
            "against the WP1 M7 \\texttt{Qwen3-14B-AWQ} 10-shot test threshold. "
            "Bottom: WP4 TF-IDF+LogReg evaluated on the \\textbf{dev} split.}"
        ),
        "\\label{tab:learning-curve}",
        "\\begin{tabular}{lrcccc}",
        "\\toprule",
        "Model / Split & Train $N$ & T1 F1 & T2a F1 & T2b Mac & T2b Mic \\\\",
        "\\midrule",
        "\\multicolumn{6}{l}{\\textit{WP2 PhoBERT (test split; $n=2{,}224$ T2 / $1{,}381$ T1)}} \\\\",
        "\\midrule",
    ]
    for frac in (0.01, 0.10, 0.25, 0.50, 1.00):
        h = _hl(data["phobert_curve"][frac])
        pct = f"{int(round(frac * 100))}\\%"
        lines.append(
            f"PhoBERT ({pct}) & {SUBSET_COUNTS[frac]:,} & "
            f"{fmt_score(h['polarity_macro_f1'], bold=h['polarity_macro_f1'] > q14['polarity_macro_f1'])} & "
            f"{fmt_score(h['aspect_macro_f1'], bold=h['aspect_macro_f1'] > q14['aspect_macro_f1'])} & "
            f"{fmt_score(h['pair_macro_f1'], bold=h['pair_macro_f1'] > q14['pair_macro_f1'])} & "
            f"{fmt_score(h['pair_micro_f1'], bold=h['pair_micro_f1'] > q14['pair_micro_f1'])} \\\\"
        )
    lines.extend(
        [
            "\\midrule",
            (
                f"M7 Qwen3-14B ($k=10$) & 10 ex. & "
                f"{fmt_score(q14['polarity_macro_f1'])} & "
                f"{fmt_score(q14['aspect_macro_f1'])} & "
                f"{fmt_score(q14['pair_macro_f1'])} & "
                f"{fmt_score(q14['pair_micro_f1'])} \\\\"
            ),
            "\\midrule",
            "\\multicolumn{6}{l}{\\textit{WP4 TF-IDF + LogReg (dev split; $n=1{,}112$ T2 / $689$ T1)}} \\\\",
            "\\midrule",
        ]
    )
    for frac in (0.01, 0.10, 0.25, 0.50, 1.00):
        h = _hl(data["tfidf_curve"][frac])
        pct = f"{int(round(frac * 100))}\\%"
        lines.append(
            f"TF-IDF+LogReg ({pct}) & {SUBSET_COUNTS[frac]:,} & "
            f"{fmt_score(h['polarity_macro_f1'])} & "
            f"{fmt_score(h['aspect_macro_f1'])} & "
            f"{fmt_score(h['pair_macro_f1'])} & "
            f"{fmt_score(h['pair_micro_f1'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TABLES_DIR / "learning_curve.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_bootstrap_table(data: dict[str, Any]) -> None:
    metric_labels = {
        "polarity_macro_f1": "T1 Polarity Macro-F1",
        "polarity_accuracy": "T1 Polarity Accuracy",
        "aspect_macro_f1": "T2a Aspect Macro-F1",
        "pair_macro_f1": "T2b Pair Macro-F1",
        "pair_micro_f1": "T2b Pair Micro-F1",
    }
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        (
            "\\caption{WP4 paired bootstrap significance tests on the official test split "
            "($B=1{,}000$ resamples, seed 0). Positive $\\Delta = B - A$ favors model $B$; "
            "negative $\\Delta$ favors model $A$.}"
        ),
        "\\label{tab:bootstrap-compare}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Comparison ($A \\to B$) & Metric & $A$ & $B$ & $\\Delta$ (95\\% CI) & $p$-value \\\\",
        "\\midrule",
    ]
    comparisons = [
        ("Star $\\to$ TF-IDF", data["cmp_rq1"]),
        ("TF-IDF $\\to$ CNN-Kim", data["cmp_m3_m4"]),
    ]
    for idx, (comp_lbl, cmp_d) in enumerate(comparisons):
        for m_key, m_vals in cmp_d["scores"].items():
            lo, hi = m_vals["ci95"]
            diff = m_vals["diff"]
            pval = m_vals["p"]
            p_str = "$<0.001$" if pval == 0.0 else f"{pval:.3f}"
            lines.append(
                f"{comp_lbl} & {metric_labels.get(m_key, escape_tex(m_key))} & "
                f"{m_vals['a']:.3f} & {m_vals['b']:.3f} & "
                f"{diff:+.3f} [{lo:+.3f}, {hi:+.3f}] & {p_str} \\\\"
            )
        if idx == 0:
            lines.append("\\midrule")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TABLES_DIR / "bootstrap_compare.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_vit5_table(data: dict[str, Any]) -> None:
    vit5_runs = data["vit5_runs"]
    if not vit5_runs:
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\small",
            (
                "\\caption{Plug-and-play slot for WP3 M6 (ViT5 InstructABSA-style) instruction "
                "ablation (1 seed per variant, target unparseable rate $\\le 2\\%$). "
                "Populate \\texttt{results/vit5/<run\\_id>/\\{dev,test\\}.json} and re-run "
                "\\texttt{scripts/build\\_wp5\\_report\\_assets.py} to fill automatically.}"
            ),
            "\\label{tab:vit5-ablation}",
            "\\begin{tabular}{llcccccc}",
            "\\toprule",
            "Prompt Variant & Split & Unparseable & T1 F1 & T1 Acc & T2a F1 & T2b Mac & T2b Mic \\\\",
            "\\midrule",
            "\\texttt{none} & Test & Pending & Pending & Pending & Pending & Pending & Pending \\\\",
            "\\texttt{task\\_def} & Test & Pending & Pending & Pending & Pending & Pending & Pending \\\\",
            "\\texttt{task\\_def\\_2shot} & Test & Pending & Pending & Pending & Pending & Pending & Pending \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
        (TABLES_DIR / "vit5_instructions.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    is_backup = vit5_runs[0]["is_backup"]
    note = (
        "Loaded from optional backup directory (not yet committed to official \\texttt{results/vit5/})."
        if is_backup
        else "Loaded from official \\texttt{results/vit5/}."
    )
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        (
            "\\caption{WP3 M6 (ViT5 InstructABSA-style) instruction ablation "
            "(1 seed per variant; target unparseable rate $\\le 2\\%$). "
            + note
            + "}"
        ),
        "\\label{tab:vit5-ablation}",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "Prompt Variant & Split & Unparseable & T1 F1 & T1 Acc & T2a F1 & T2b Mac & T2b Mic \\\\",
        "\\midrule",
    ]
    for r in vit5_runs:
        v_lbl = f"\\texttt{{{escape_tex(r['variant'])}}}"
        for sp_name, d in (("Dev", r["dev"]), ("Test", r["test"])):
            if d is None:
                continue
            h = _hl(d)
            mi = d.get("method_info", {})
            unp = mi.get("unparseable_rate")
            unp_str = f"{100.0 * unp:.2f}\\%" if isinstance(unp, (int, float)) else "---"
            lines.append(
                f"{v_lbl} & {sp_name} & {unp_str} & "
                f"{fmt_score(h.get('polarity_macro_f1'))} & "
                f"{fmt_score(h.get('polarity_accuracy'))} & "
                f"{fmt_score(h.get('aspect_macro_f1'))} & "
                f"{fmt_score(h.get('pair_macro_f1'))} & "
                f"{fmt_score(h.get('pair_micro_f1'))} \\\\"
            )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (TABLES_DIR / "vit5_instructions.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_model_comparison(data: dict[str, Any]) -> None:
    setup_mpl_style()
    models = [
        ("Majority*", MAJORITY_TEST_REF if data["maj_test"] is None else _hl(data["maj_test"])),
        ("Star\nRule", _hl(data["star_test"])),
        ("M1\nLexicon", _hl(data["lex_test"])),
        ("M2\nPMI", _hl(data["pmi_test"])),
        ("M3\nTF-IDF", _hl(data["tfidf_test"])),
        ("M4\nCNN-Kim", _hl(data["cnn_test"])),
        ("M7 Q3-8B\n(k=10)", _hl(data["llm_runs"][("Qwen3-8B-AWQ", "few-shot")][1])),
        ("M7 Q3-14B\n(k=10)", _hl(data["llm_runs"][("Qwen3-14B-AWQ", "few-shot")][1])),
        ("M5b\nViSoBERT", _hl(data["visobert_test"])),
        ("M5a\nPhoBERT", _hl(data["phobert_test"])),
    ]
    labels = [m[0] for m in models]
    x = np.arange(len(labels))
    w = 0.26

    t1 = [m[1].get("polarity_macro_f1") or 0.0 for m in models]
    t2a = [m[1].get("aspect_macro_f1") or 0.0 for m in models]
    t2b = [m[1].get("pair_macro_f1") or 0.0 for m in models]

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    b1 = ax.bar(x - w, t1, width=w, label="T1 Polarity Macro-F1", color=PALETTE["blue"])
    b2 = ax.bar(x, t2a, width=w, label="T2a Aspect Macro-F1", color=PALETTE["green"])
    b3 = ax.bar(x + w, t2b, width=w, label="T2b Pair Macro-F1", color=PALETTE["orange"])

    # Highlight missing T2 bars for T1-only baselines with subtle hatch/no label
    for i, m in enumerate(models):
        if m[1].get("aspect_macro_f1") is None:
            b2[i].set_visible(False)
            b3[i].set_visible(False)
        ax.text(x[i] - w, t1[i] + 0.012, f"{t1[i]:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        if m[1].get("aspect_macro_f1") is not None:
            ax.text(x[i], t2a[i] + 0.012, f"{t2a[i]:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
            ax.text(x[i] + w, t2b[i] + 0.012, f"{t2b[i]:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Macro-F1 (Official Test Split)")
    ax.set_ylim(0, 1.04)
    ax.set_title("UIT-ViSFD Test-Split Macro-F1 Comparison Across Model Families (seed 0)", pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    save_figure(fig, "model_comparison")


def plot_learning_curve(data: dict[str, Any]) -> None:
    setup_mpl_style()
    fracs = [0.01, 0.10, 0.25, 0.50, 1.00]
    pcts = [1, 10, 25, 50, 100]
    x = np.arange(len(fracs))
    q14 = _hl(data["llm_runs"][("Qwen3-14B-AWQ", "few-shot")][1])

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), sharey=True)

    # Panel A: WP2 PhoBERT on TEST vs Qwen3-14B 10-shot TEST line
    ax = axes[0]
    for key, lbl, col, mk in (
        ("polarity_macro_f1", "T1 Polarity", PALETTE["blue"], "o"),
        ("aspect_macro_f1", "T2a Aspect", PALETTE["green"], "s"),
        ("pair_macro_f1", "T2b Pair", PALETTE["orange"], "^"),
    ):
        ys = [_hl(data["phobert_curve"][f])[key] for f in fracs]
        ax.plot(x, ys, marker=mk, linewidth=2.0, markersize=6, color=col, label=lbl)
        ax.axhline(q14[key], color=col, linestyle="--", linewidth=1.2, alpha=0.8)
    ax.plot([], [], color="#555555", linestyle="--", linewidth=1.2, label="Qwen3-14B (k=10, test)")
    ax.set_title("A. WP2 PhoBERT Sample Efficiency (Test)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p}%\n({SUBSET_COUNTS[f]})" for p, f in zip(pcts, fracs)], fontsize=8)
    ax.set_xlabel("Training Data Share (reviews)")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.08, 0.96)
    ax.legend(loc="lower right", fontsize=8)

    # Panel B: WP4 TF-IDF+LogReg on DEV
    ax = axes[1]
    for key, lbl, col, mk in (
        ("polarity_macro_f1", "T1 Polarity", PALETTE["blue"], "o"),
        ("aspect_macro_f1", "T2a Aspect", PALETTE["green"], "s"),
        ("pair_macro_f1", "T2b Pair", PALETTE["orange"], "^"),
    ):
        ys = [_hl(data["tfidf_curve"][f])[key] for f in fracs]
        ax.plot(x, ys, marker=mk, linewidth=2.0, markersize=6, color=col, label=lbl)
    ax.set_title("B. WP4 TF-IDF + LogReg Curve (Dev)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p}%\n({SUBSET_COUNTS[f]})" for p, f in zip(pcts, fracs)], fontsize=8)
    ax.set_xlabel("Training Data Share (reviews)")
    ax.legend(loc="lower right", fontsize=8)

    fig.suptitle(
        "Sample Efficiency Across Nested Stratified Subsets (seed 0)",
        fontweight="bold",
        y=1.02,
    )
    save_figure(fig, "learning_curve")


def plot_per_aspect_heatmap(data: dict[str, Any]) -> None:
    setup_mpl_style()
    models = [
        ("TF-IDF\n+LogReg", data["tfidf_test"]),
        ("CNN-Kim", data["cnn_test"]),
        ("Qwen3-8B\n(k=10)", data["llm_runs"][("Qwen3-8B-AWQ", "few-shot")][1]),
        ("Qwen3-14B\n(k=10)", data["llm_runs"][("Qwen3-14B-AWQ", "few-shot")][1]),
        ("PhoBERT", data["phobert_test"]),
        ("ViSoBERT", data["visobert_test"]),
    ]
    mat = np.array(
        [
            [d["scores"]["aspect_detection"]["per_aspect"][a]["f1"] for _, d in models]
            for a in ASPECTS
        ]
    )

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.55, vmax=1.0, aspect="auto")
    ax.grid(False)
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels([m[0] for m in models], fontsize=8.8)
    ax.set_yticks(np.arange(len(ASPECTS)))
    sups = [
        data["phobert_test"]["scores"]["aspect_detection"]["per_aspect"][a]["support"]
        for a in ASPECTS
    ]
    ax.set_yticklabels([f"{a} (n={s})" for a, s in zip(ASPECTS, sups)], fontsize=8.6)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if val >= 0.84 else "#111111"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_col, fontsize=8.2)

    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label("Aspect Detection F1 (T2a)")
    ax.set_title("Per-Aspect Detection F1 Heatmap on Official Test Split", pad=10)
    save_figure(fig, "per_aspect_heatmap")


def plot_llm_ablation(data: dict[str, Any]) -> None:
    setup_mpl_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Panel A: Test-split prompt styles for Qwen3-8B vs Qwen3-14B
    ax = axes[0]
    styles = [("zero-shot", "Zero-shot"), ("few-shot", "Few-shot\n(k=10)"), ("three-hop", "Three-hop\nCoT")]
    x = np.arange(len(styles))
    w = 0.22
    series = [
        ("Qwen3-8B-AWQ", "polarity_macro_f1", "8B T1", PALETTE["sky"], "//"),
        ("Qwen3-14B-AWQ", "polarity_macro_f1", "14B T1", PALETTE["blue"], ""),
        ("Qwen3-8B-AWQ", "pair_macro_f1", "8B T2b", PALETTE["orange"], "//"),
        ("Qwen3-14B-AWQ", "pair_macro_f1", "14B T2b", PALETTE["vermilion"], ""),
    ]
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]
    for (m, key, lbl, col, hatch), off in zip(series, offsets):
        ys = [_hl(data["llm_runs"][(m, p)][1])[key] for p, _ in styles]
        ax.bar(x + off, ys, width=w, color=col, hatch=hatch, edgecolor="white", label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels([s[1] for s in styles], fontsize=8.8)
    ax.set_ylabel("Macro-F1 (Test Split)")
    ax.set_ylim(0.45, 0.87)
    ax.set_title("A. Prompting Styles on Test (8B vs. 14B)", pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, fontsize=7.6, frameon=False)

    # Panel B: Qwen3-14B k-shot ablation on dev
    ax = axes[1]
    ks = [1, 3, 5, 10, 20]
    xk = np.arange(len(ks))
    for key, lbl, col, mk in (
        ("polarity_macro_f1", "T1 Polarity", PALETTE["blue"], "o"),
        ("aspect_macro_f1", "T2a Aspect", PALETTE["green"], "s"),
        ("pair_macro_f1", "T2b Pair Macro", PALETTE["orange"], "^"),
        ("pair_micro_f1", "T2b Pair Micro", PALETTE["purple"], "D"),
    ):
        ys = [_hl(data["k_ablation_dev"][k])[key] for k in ks]
        ax.plot(xk, ys, marker=mk, linewidth=2.0, markersize=6, color=col, label=lbl)
    ax.set_xticks(xk)
    ax.set_xticklabels([f"k={k}" for k in ks], fontsize=8.8)
    ax.set_xlabel("Number of In-Context Exemplars (k)")
    ax.set_ylabel("F1 Score (Dev Split)")
    ax.set_ylim(0.55, 0.90)
    ax.set_title("B. Qwen3-14B-AWQ k-Shot Ablation (Dev)", pad=18)
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.28), ncol=2, fontsize=7.8)

    fig.suptitle(
        "WP1 M7 LLM Prompting: Model Scale, Prompt Style, and Shot Count (seed 0)",
        fontweight="bold",
        y=1.02,
    )
    save_figure(fig, "llm_prompting_ablation")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-error-analysis", action="store_true")
    parser.add_argument("--fallback-vit5-backup", type=Path, default=None)
    parser.add_argument("--wp4-ref-dir", type=Path, default=None)
    parser.add_argument("--fallback-outputs-dir", type=Path, default=None)
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    data = collect_all_data(
        wp4_ref_dir=args.wp4_ref_dir,
        fallback_vit5_backup=args.fallback_vit5_backup,
    )

    write_main_results_table(data)
    write_llm_prompting_table(data)
    write_per_aspect_table(data)
    write_learning_curve_table(data)
    write_bootstrap_table(data)
    write_vit5_table(data)

    plot_model_comparison(data)
    plot_learning_curve(data)
    plot_per_aspect_heatmap(data)
    plot_llm_ablation(data)

    print("Generated 6 LaTeX tables and 4 figure pairs (.pdf + .png) in report/.")

    if not args.skip_error_analysis:
        cmd = [sys.executable, str(ROOT / "scripts" / "error_analysis.py")]
        if args.wp4_ref_dir is not None:
            cmd.extend(["--wp4-ref-dir", str(args.wp4_ref_dir)])
        if args.fallback_outputs_dir is not None:
            cmd.extend(["--fallback-outputs-dir", str(args.fallback_outputs_dir)])
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
