# quick_showcase.py
# Runs diseases × models, writes metrics from artifacts/result_table.csv,
# makes MANY figures, and isolates each full sweep into its own timestamped run folder.

import argparse, os, sys, csv, shutil, subprocess, warnings
from pathlib import Path
import importlib.util
from datetime import datetime

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "main.py"
BASE_CFG = ROOT / "config.py"

# ---- choose diseases (target col, pretty name) ----
DISEASES = [
    ("MCQ510A", "Fatty liver"),
    ("MCQ510B", "Fibrosis"),
    ("MCQ510C", "Cirrhosis"),
    ("MCQ510D", "Viral hepatitis"),
    ("MCQ510E", "Autoimmune hepatitis"),
    ("MCQ510F", "Other liver disease"),
]

# ---- default models (you can override with --models ...) ----
DEFAULT_MODELS = ["xgboost", "logistic_regression", "random_forest"]

def _load_module(path: Path, name="cfg"):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def _read_data(cfg):
    import pandas as pd
    return pd.read_csv(Path(cfg.data_dir), na_values=["?"])

def _slug(s: str) -> str:
    return s.lower().replace(" ", "-")

def _build_excludes(base_cfg, target):
    base_ex = set(getattr(base_cfg, "exclude_columns", []))
    # keep all other disease flags out of features
    more = {"MCQ510A","MCQ510B","MCQ510C","MCQ510D","MCQ510E","MCQ510F","MCQ160L","MCQ170L","target"}
    more.discard(target)
    return sorted(base_ex.union(more))

def _render_config_overrides(base_text: str, overrides: dict) -> str:
    lines = [base_text.rstrip(), "", "### --- AUTO OVERRIDES ---"]
    for k, v in overrides.items():
        lines.append(f"{k} = {repr(v)}")
    lines.append("")
    return "\n".join(lines)

# ---------- RUN CONTAINER (new folder every time) ----------
def new_run_root():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = ROOT / "per_disease_runs" / f"run_{ts}"
    run_root.mkdir(parents=True, exist_ok=False)
    # update a "latest" symlink for quick access
    latest = ROOT / "per_disease_runs" / "latest"
    try:
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        latest.symlink_to(run_root, target_is_directory=True)
    except Exception:
        pass
    return run_root

# ---------- ONE TRAIN/EVAL ----------
def run_one(run_root: Path, model_name: str, target_col: str, disease_name: str):
    base_cfg_text = BASE_CFG.read_text(encoding="utf-8")
    base_cfg = _load_module(BASE_CFG, name="base_cfg")
    excludes = _build_excludes(base_cfg, target_col)

    exp_dir = run_root / f"exp_{_slug(disease_name)}__{model_name}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    overrides = {
        "target": target_col,
        "exclude_columns": excludes,
        "output_dir": "artifacts",               # keep models/plots in exp_dir/artifacts
        "model_type": "classification",
        "model": model_name,
    }
    (exp_dir / "config.py").write_text(_render_config_overrides(base_cfg_text, overrides), encoding="utf-8")
    shutil.copy2(MAIN, exp_dir / "main.py")

    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    proc = subprocess.run([sys.executable, "main.py"], cwd=str(exp_dir),
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    (exp_dir / "stdout.txt").write_text(proc.stdout, encoding="utf-8")
    (exp_dir / "stderr.txt").write_text(proc.stderr, encoding="utf-8")

    # parse metrics from artifacts/result_table.csv (robust, no regex)
    import pandas as pd, numpy as np
    art = exp_dir / "artifacts"
    rt = art / "result_table.csv"
    m = {"accuracy_mean": None, "precision_macro_mean": None, "recall_macro_mean": None, "f1_macro_mean": None, "runtime_sec": None}
    if rt.exists():
        try:
            dfm = pd.read_csv(rt)
            last = dfm.iloc[-1].to_dict()
            for k in list(m.keys()):
                if k in last and pd.notna(last[k]):
                    m[k] = float(last[k])
        except Exception:
            pass

    # label counts (for context + figures)
    df_all = _read_data(base_cfg)
    df_all[target_col] = pd.to_numeric(df_all[target_col], errors="coerce")
    df_lbl = df_all.dropna(subset=[target_col]).copy()
    n_pos = int((df_lbl[target_col].astype(int) == 1).sum())
    n_neg = int((df_lbl[target_col].astype(int) == 0).sum())

    rec = {
        "run_id": f"{_slug(disease_name)}__{model_name}",
        "model": model_name,
        "target": target_col,
        "disease": disease_name,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "trial_dir": str(exp_dir),
        "returncode": proc.returncode,
        **m
    }

    # Per-run behavior figs (confusion, ROC/PR/calibration, score hist, importances, multivar pairs)
    try:
        _per_run_figs(run_root, exp_dir, df_all, target_col, disease_name, model_name)
    except Exception as e:
        (run_root / "fig_error.txt").write_text(str(e), encoding="utf-8")

    return rec

# ---------- PER-RUN FIGS ----------
def _per_run_figs(run_root: Path, exp_dir: Path, df_all, target, disease, model):
    import pandas as pd, numpy as np, matplotlib.pyplot as plt, joblib
    from sklearn.metrics import confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay, roc_auc_score, average_precision_score
    from sklearn.calibration import CalibrationDisplay

    figs = run_root / "figures"
    figs.mkdir(exist_ok=True)

    # load trained pipeline
    cfg_run = _load_module(exp_dir / "config.py", "run_cfg")
    model_pkl = exp_dir / "artifacts" / getattr(cfg_run, "model_file", "model.pkl")
    if not model_pkl.exists(): model_pkl = exp_dir / "artifacts" / "model.pkl"
    if not model_pkl.exists(): return
    pipe = joblib.load(model_pkl)

    # prep data (drop rows without label)
    df = df_all.dropna(subset=[target]).copy()
    y = df[target].astype(int).values

    # predictions and scores
    try:
        yhat = pipe.predict(df)
    except Exception:
        cols = getattr(pipe, "feature_names_in_", None)
        yhat = pipe.predict(df.reindex(columns=cols, fill_value=0)) if cols is not None else pipe.predict(df)

    if hasattr(pipe, "predict_proba"):
        scores = pipe.predict_proba(df)[:, 1]
    elif hasattr(pipe, "decision_function"):
        scores = pipe.decision_function(df)
    else:
        scores = None

    # ---- Confusion matrix
    try:
        cm = confusion_matrix(y, yhat)
        plt.figure(figsize=(4.6,4))
        im = plt.imshow(cm, cmap="Blues")
        plt.title(f"Confusion — {disease} ({model})")
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.xticks([0,1], ["Pred 0","Pred 1"]); plt.yticks([0,1], ["True 0","True 1"])
        for i in range(2):
            for j in range(2):
                plt.text(j, i, cm[i, j], ha="center", va="center")
        plt.tight_layout(); plt.savefig(figs / f"cm__{_slug(disease)}__{model}.png", dpi=200); plt.close()
    except Exception:
        pass

    # ---- ROC, PR, Calibration, Score histogram, Threshold sweep
    if scores is not None and len(set(y))==2 and y.sum()>0 and (1-y).sum()>0:
        try:
            plt.figure(figsize=(4.8,4))
            RocCurveDisplay.from_predictions(y, scores)
            auc = roc_auc_score(y, scores)
            plt.title(f"ROC — {disease} ({model})  AUC={auc:.3f}")
            plt.tight_layout(); plt.savefig(figs / f"roc__{_slug(disease)}__{model}.png", dpi=200); plt.close()
        except Exception: pass
        try:
            plt.figure(figsize=(4.8,4))
            PrecisionRecallDisplay.from_predictions(y, scores)
            ap = average_precision_score(y, scores)
            plt.title(f"PR — {disease} ({model})  AP={ap:.3f}")
            plt.tight_layout(); plt.savefig(figs / f"pr__{_slug(disease)}__{model}.png", dpi=200); plt.close()
        except Exception: pass
        try:
            plt.figure(figsize=(4.8,4))
            CalibrationDisplay.from_predictions(y_true=y, y_prob=scores, n_bins=10)
            plt.title(f"Calibration — {disease} ({model})")
            plt.tight_layout(); plt.savefig(figs / f"cal__{_slug(disease)}__{model}.png", dpi=200); plt.close()
        except Exception: pass
        try:
            plt.figure(figsize=(5.6,4))
            plt.hist(scores[y==0], bins=30, alpha=0.6, label="True 0")
            plt.hist(scores[y==1], bins=30, alpha=0.6, label="True 1")
            plt.xlabel("Predicted score"); plt.ylabel("Count")
            plt.title(f"Score separation — {disease} ({model})")
            plt.legend(); plt.tight_layout()
            plt.savefig(figs / f"scores__{_slug(disease)}__{model}.png", dpi=200); plt.close()
        except Exception: pass
        # Threshold sweep (F1 vs threshold)
        try:
            import numpy as np
            ts = np.linspace(0,1,101)
            f1s = []
            for t in ts:
                yp = (scores >= t).astype(int)
                tp = ((yp==1)&(y==1)).sum(); fp = ((yp==1)&(y==0)).sum()
                fn = ((yp==0)&(y==1)).sum()
                prec = tp/(tp+fp) if (tp+fp)>0 else 0
                rec  = tp/(tp+fn) if (tp+fn)>0 else 0
                f1s.append(2*prec*rec/(prec+rec) if (prec+rec)>0 else 0)
            plt.figure(figsize=(5.6,4))
            plt.plot(ts, f1s)
            best = ts[int(max(range(len(f1s)), key=f1s.__getitem__))]
            plt.axvline(best, linestyle="--")
            plt.xlabel("Threshold"); plt.ylabel("F1 (positive class)")
            plt.title(f"F1 vs threshold — {disease} ({model})")
            plt.tight_layout(); plt.savefig(figs / f"f1_sweep__{_slug(disease)}__{model}.png", dpi=200); plt.close()
        except Exception:
            pass

    # ---- Feature importance / coefficients (top 15; permutation fallback)
    try:
        import numpy as np, matplotlib.pyplot as plt
        names = None
        if "preprocessor" in getattr(pipe, "named_steps", {}):
            prep = pipe.named_steps["preprocessor"]
            if hasattr(prep, "get_feature_names_out"):
                names = list(prep.get_feature_names_out())
        mdl = pipe.named_steps.get("model", pipe)
        inner = getattr(mdl, "estimator_", None) or mdl
        vals = None
        if hasattr(inner, "feature_importances_"):
            vals = inner.feature_importances_
        elif hasattr(inner, "coef_"):
            import numpy as np
            vals = np.abs(np.ravel(inner.coef_))
        if vals is None:
            # permutation importance on a small subsample for speed
            from sklearn.inspection import permutation_importance
            sub = df.sample(min(2000, len(df)), random_state=42)
            X = sub.drop(columns=[target]); ysub = sub[target]
            r = permutation_importance(pipe, X, ysub, scoring="f1_macro", n_repeats=5, random_state=42)
            vals = r.importances_mean
            names = list(X.columns)
        if names is None: names = [f"f{i}" for i in range(len(vals))]
        order = list(reversed(sorted(range(len(vals)), key=lambda i: vals[i])))[:15]
        plt.figure(figsize=(7,5))
        plt.barh([str(names[i]) for i in order][::-1], [vals[i] for i in order][::-1])
        plt.xlabel("Importance"); plt.title(f"Top features — {disease} ({model})")
        plt.tight_layout(); plt.savefig(figs / f"feat__{_slug(disease)}__{model}.png", dpi=200); plt.close()
    except Exception:
        pass

    # ---- Multivariable clinical plots (useful pairs; hexbin + class overlay)
    lab_names = {
        "LBXALT": "ALT (U/L)", "LBXAST": "AST (U/L)", "LBXGGT": "GGT (U/L)",
        "LBXGLU": "Glucose (mg/dL)", "BMXBMI": "BMI (kg/m²)", "RIDAGEYR": "Age (y)",
        "LBDHDD": "HDL (mg/dL)", "LBDLDL": "LDL (mg/dL)", "LBXTR": "Triglycerides (mg/dL)",
        "LBXHSCRP": "hs-CRP (mg/L)", "LUXSMED": "Liver stiffness (kPa)", "LBXPLTS": "Platelets"
    }
    candidate_pairs = [
        ("LBXALT","LBXAST"),
        ("LBXGLU","BMXBMI"),
        ("LBXHSCRP","BMXBMI"),
        ("LBDHDD","LBXTR"),
        ("RIDAGEYR","LBXPLTS" if "LBXPLTS" in df.columns else None),
        ("RIDAGEYR","LUXSMED" if "LUXSMED" in df.columns else None),
    ]
    for a,b in candidate_pairs:
        if not a or not b: continue
        if a in df.columns and b in df.columns:
            dd = df[[a,b,target]].dropna()
            if len(dd) < 30: continue
            # density backdrop
            import matplotlib.pyplot as plt
            plt.figure(figsize=(5.8,4.5))
            plt.hexbin(dd[a], dd[b], gridsize=35, mincnt=1)
            # overlay class points
            m1 = dd[dd[target]==1]; m0 = dd[dd[target]==0]
            plt.scatter(m1[a], m1[b], s=10, alpha=0.7, label="Label 1")
            plt.scatter(m0[a], m0[b], s=8, alpha=0.4, label="Label 0")
            plt.xlabel(lab_names.get(a,a)); plt.ylabel(lab_names.get(b,b))
            plt.title(f"{lab_names.get(a,a)} vs {lab_names.get(b,b)} — {disease}")
            plt.legend(); plt.tight_layout()
            plt.savefig(figs / f"pair_{a}_{b}__{_slug(disease)}.png", dpi=200); plt.close()

# ---------- SUMMARY FIGS ----------
def summary_figs(run_root: Path):
    import pandas as pd, numpy as np, matplotlib.pyplot as plt
    csv_path = run_root / "per_disease_results.csv"
    if not csv_path.exists(): return
    df = pd.read_csv(csv_path)
    df = df[df["returncode"]==0]
    if df.empty: return

    figs = run_root / "figures"
    figs.mkdir(exist_ok=True)

    # F1 by disease × model
    plt.figure(figsize=(12,5))
    order = sorted(df["disease"].unique().tolist())
    models = sorted(df["model"].unique().tolist())
    x = np.arange(len(order)); w = 0.8/len(models)
    for i, m in enumerate(models):
        vals = [float(df[(df.disease==d)&(df.model==m)]["f1_macro_mean"].mean() or 0) for d in order]
        plt.bar(x + i*w - (len(models)-1)*w/2, vals, width=w, label=m)
    plt.xticks(x, order); plt.ylim(0,1)
    plt.ylabel("F1 (macro)"); plt.title("F1 by disease and model")
    plt.legend(); plt.tight_layout()
    plt.savefig(figs / "bar_f1_by_disease_by_model.png", dpi=200); plt.close()

    # Best model per disease (by F1): accuracy/precision/recall/F1 bars
    keep = df.sort_values(["disease","f1_macro_mean"], ascending=[True,False]).drop_duplicates("disease")
    if not keep.empty:
        plt.figure(figsize=(10,5))
        X = np.arange(len(keep))
        for j, m in enumerate(["accuracy_mean","precision_macro_mean","recall_macro_mean","f1_macro_mean"]):
            plt.bar(X + (j-1.5)*0.18, keep[m].fillna(0).values, width=0.18, label=m.replace("_mean","").replace("_macro",""))
        plt.xticks(X, keep["disease"])
        plt.ylim(0,1); plt.ylabel("Score")
        plt.title("Best model per disease (by F1): metrics")
        plt.legend(ncol=2); plt.tight_layout()
        plt.savefig(figs / "bar_metrics_best_model_per_disease.png", dpi=200); plt.close()

    # Labs correlation heatmap (Spearman)
    try:
        base_cfg = _load_module(BASE_CFG, "base_cfg")
        df_all = _read_data(base_cfg)
        labs = [c for c in [
            "LBXALT","LBXAST","LBXGGT","LBXGLU","LBXHSCRP","BMXBMI",
            "LBDHDD","LBDLDL","LBXTR","RIDAGEYR","LUXSMED"
        ] if c in df_all.columns]
        if len(labs) >= 3:
            mat = df_all[labs].corr(method="spearman")
            plt.figure(figsize=(7,6))
            plt.imshow(mat, cmap="coolwarm", vmin=-1, vmax=1)
            plt.colorbar(fraction=0.046, pad=0.04)
            plt.xticks(range(len(labs)), labs, rotation=45, ha="right")
            plt.yticks(range(len(labs)), labs)
            plt.title("Spearman correlation among labs / vitals")
            plt.tight_layout(); plt.savefig(figs / "heatmap_labs_spearman.png", dpi=200); plt.close()
    except Exception:
        pass

# ---------- MAIN ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="models to run, e.g. xgboost svm random_forest hist_gradient_boosting_classifier")
    ap.add_argument("--only", nargs="*", help="subset of targets e.g. --only MCQ510A MCQ510C")
    ap.add_argument("--repeats", type=int, default=1, help="repeat the full sweep N times (useful to average randomness)")
    args = ap.parse_args()

    models = args.models if args.models else DEFAULT_MODELS
    targets = [(t, n) for (t, n) in DISEASES if not args.only or t in set(args.only)]

    run_root = new_run_root()
    print(f"[quick_showcase] Writing to {run_root}")

    # CSV within this run only (fresh folder each time)
    csv_path = run_root / "per_disease_results.csv"
    with csv_path.open("w", newline="") as f:
        csv.writer(f).writerow([
            "run_id","model","target","disease","n_pos","n_neg",
            "accuracy_mean","precision_macro_mean","recall_macro_mean","f1_macro_mean",
            "runtime_sec","trial_dir","returncode"
        ])

    print(f"Running {len(targets)} diseases × {len(models)} models × {args.repeats} repeats…")
    for r in range(args.repeats):
        for model_name in models:
            for tcol, name in targets:
                rec = run_one(run_root, model_name, tcol, name)
                # tag the repeat index in run_id to avoid collisions
                rec["run_id"] = f"{rec['run_id']}__rep{r+1}"
                with csv_path.open("a", newline="") as f:
                    csv.writer(f).writerow([
                        rec.get("run_id"), rec.get("model"), rec.get("target"), rec.get("disease"),
                        rec.get("n_pos"), rec.get("n_neg"),
                        rec.get("accuracy_mean"), rec.get("precision_macro_mean"),
                        rec.get("recall_macro_mean"), rec.get("f1_macro_mean"),
                        rec.get("runtime_sec"), rec.get("trial_dir"), rec.get("returncode")
                    ])
                status = "OK" if rec["returncode"]==0 else "FAIL"
                print(f"{name:22s} × {model_name:24s} → {status}  F1={rec.get('f1_macro_mean')}  Acc={rec.get('accuracy_mean')}")

    # make summary figs for this run
    summary_figs(run_root)
    print(f"\nCSV → {csv_path}")
    print(f"Figures → {run_root / 'figures'}")
    print("Symlink to latest → per_disease_runs/latest")

if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
