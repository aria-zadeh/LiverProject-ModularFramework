#!/usr/bin/env python3
# figs_all_diseases.py
"""
Generate additional cross-disease figures with human-readable labels.
- Reads data path from config.data_dir
- Saves figures to ./extra_figures (or --out)
Figures:
 1) Elastography (kPa) by reported liver condition (boxplot)
 2) Prevalence by condition (counts and %)
 3) Heatmap of standardized mean differences (labs vs controls) per condition
 4) Multi-panel boxplots for key labs across conditions
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------- setup & helpers -----------------------
DISEASES = [
    ("MCQ510A", "Fatty liver"),
    ("MCQ510B", "Fibrosis"),
    ("MCQ510C", "Cirrhosis"),
    ("MCQ510D", "Viral hepatitis"),
    ("MCQ510E", "Autoimmune hepatitis"),
    ("MCQ510F", "Other liver disease"),
]

# nice labels for variables if columns exist
FEATURE_LABEL = {
    "LUXSMED": "Liver stiffness (kPa) — LUXSMED",
    "LBXALT": "ALT (U/L)",
    "LBXAST": "AST (U/L)",
    "LBXGGT": "GGT (U/L)",
    "LBXGLU": "Glucose (mg/dL)",
    "BMXBMI": "BMI (kg/m²)",
    "LBXHSCRP": "hs-CRP (mg/L)",
    "LBDHDD": "HDL (mg/dL)",
    "LBDLDL": "LDL (mg/dL)",
    "LBXTR": "Triglycerides (mg/dL)",
}

CORE_LABS = ["LBXALT", "LBXAST", "LBXGLU", "LBXHSCRP", "BMXBMI"]

def load_config_module(cfg_path: Path):
    spec = importlib.util.spec_from_file_location("cfg", str(cfg_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def safe_cols(df: pd.DataFrame, cols):
    return [c for c in cols if c in df.columns]

def pooled_sd(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    sx2 = np.nanvar(x, ddof=1)
    sy2 = np.nanvar(y, ddof=1)
    return np.sqrt(((nx - 1) * sx2 + (ny - 1) * sy2) / (nx + ny - 2))

def smd(pos, neg):
    # standardized mean difference (Cohen's d using pooled SD)
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    sd = pooled_sd(pos, neg)
    if not np.isfinite(sd) or sd == 0:
        return np.nan
    return (np.nanmean(pos) - np.nanmean(neg)) / sd

# ----------------------- figures -----------------------
def fig_elastography_by_condition(df, outdir):
    if "LUXSMED" not in df.columns:
        return
    data, labels = [], []
    for tcol, name in DISEASES:
        if tcol not in df.columns: 
            continue
        vals = df.loc[df[tcol] == 1, "LUXSMED"].dropna()
        if len(vals) > 0:
            data.append(vals.values)
            labels.append(name)
    if not data:
        return
    plt.figure(figsize=(9.5, 5.8))
    plt.boxplot(data, labels=labels, showfliers=False)
    plt.ylabel(FEATURE_LABEL["LUXSMED"])
    plt.title("Elastography by reported liver condition")
    plt.tight_layout()
    plt.savefig(outdir / "elastography_by_condition.png", dpi=200)
    plt.close()

def fig_prevalence_by_condition(df, outdir):
    names, counts, totals = [], [], []
    for tcol, name in DISEASES:
        if tcol not in df.columns:
            continue
        s = df[tcol].dropna()
        n_pos = int((s == 1).sum())
        n_tot = int(len(s))
        names.append(name); counts.append(n_pos); totals.append(n_tot)
    if not names:
        return
    pct = [c / t * 100 if t > 0 else 0 for c, t in zip(counts, totals)]

    x = np.arange(len(names))
    plt.figure(figsize=(10, 5.6))
    bars = plt.bar(x, pct)
    for i, b in enumerate(bars):
        plt.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5,
                 f"{counts[i]}/{totals[i]} ({pct[i]:.2f}%)",
                 ha="center", va="bottom", fontsize=9)
    plt.xticks(x, names, rotation=15, ha="right")
    plt.ylabel("Prevalence (% of respondents)")
    plt.title("Prevalence of reported liver conditions")
    plt.ylim(0, max(pct) * 1.25 + 1)
    plt.tight_layout()
    plt.savefig(outdir / "prevalence_by_condition.png", dpi=200)
    plt.close()

def fig_smd_heatmap(df, outdir):
    # compute SMD of each lab for each disease: pos(=1) vs neg(=0)
    labs = safe_cols(df, list(FEATURE_LABEL.keys()))
    labs = [c for c in labs if c != "LUXSMED"]  # keep labs; stiffness plotted elsewhere
    labs = labs or []
    if not labs:
        return
    rows, cols = [], []
    M = []
    for tcol, name in DISEASES:
        if tcol not in df.columns:
            continue
        row = []
        for lab in labs:
            sub = df[[tcol, lab]].dropna()
            if sub.empty:
                row.append(np.nan)
                continue
            pos = sub.loc[sub[tcol] == 1, lab].values
            neg = sub.loc[sub[tcol] == 0, lab].values
            row.append(smd(pos, neg))
        rows.append(name)
        M.append(row)
    if not M:
        return
    cols = [FEATURE_LABEL.get(c, c) for c in labs]
    M = np.array(M, dtype=float)

    plt.figure(figsize=(1.4*len(cols)+2, 0.6*len(rows)+2.5))
    im = plt.imshow(M, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Standardized mean difference (pos vs neg)")
    plt.xticks(range(len(cols)), cols, rotation=45, ha="right")
    plt.yticks(range(len(rows)), rows)
    plt.title("How labs differ by condition (SMD of positives vs negatives)")
    plt.tight_layout()
    plt.savefig(outdir / "heatmap_labs_SMD_by_condition.png", dpi=200)
    plt.close()

def fig_multi_box_labs(df, outdir):
    labs = [c for c in CORE_LABS if c in df.columns]
    if not labs:
        return
    n = len(labs)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    plt.figure(figsize=(4.2*ncols + 1.5, 3.8*nrows + 1.2))
    for i, lab in enumerate(labs, 1):
        ax = plt.subplot(nrows, ncols, i)
        data, labels = [], []
        for tcol, name in DISEASES:
            if tcol not in df.columns:
                continue
            vals = df.loc[df[tcol] == 1, lab].dropna()
            if len(vals) > 0:
                data.append(vals.values); labels.append(name)
        if not data:
            continue
        ax.boxplot(data, labels=labels, showfliers=False)
        ax.set_title(FEATURE_LABEL.get(lab, lab), fontsize=11)
        ax.tick_params(axis="x", rotation=20)
    plt.suptitle("Key labs by condition (positives only)", y=0.995, fontsize=13)
    plt.tight_layout()
    plt.savefig(outdir / "labs_by_condition_boxpanels.png", dpi=200)
    plt.close()

# ----------------------- main -----------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="extra_figures", help="output folder for PNGs")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    cfg = load_config_module(root / "config.py")

    data_path = Path(getattr(cfg, "data_dir"))
    df = pd.read_csv(data_path, na_values=["?"])

    outdir = root / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    # harmonize target columns to numeric and drop weird codes
    for tcol, _name in DISEASES:
        if tcol in df.columns:
            df[tcol] = pd.to_numeric(df[tcol], errors="coerce")

    fig_elastography_by_condition(df, outdir)
    fig_prevalence_by_condition(df, outdir)
    fig_smd_heatmap(df, outdir)
    fig_multi_box_labs(df, outdir)

    print(f"Saved figures → {outdir.resolve()}")

if __name__ == "__main__":
    main()
