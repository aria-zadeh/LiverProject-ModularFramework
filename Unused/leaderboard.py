import argparse, itertools, json, os, re, shutil, subprocess, sys, tempfile, time, uuid
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Tuple

ROOT = Path(__file__).resolve().parent
MAIN_SRC = ROOT / "main.py"
BASE_CONFIG_SRC = ROOT / "config.py"

LEADERBOARD_DIR = ROOT / "leaderboard_runs"
LEADERBOARD_DIR.mkdir(exist_ok=True, parents=True)
LEADERBOARD_CSV = LEADERBOARD_DIR / "leaderboard.csv"
LEADERBOARD_JSON = LEADERBOARD_DIR / "leaderboard.jsonl"


@dataclass
class TrialSpec:
    model: str
    sampling: str
    feature_method: str
    enable_threshold_tuning: bool
    kbest_k: Any = None
    percentile: Any = None
    notes: str = ""
    use_sample_weight: bool = True
    positive_weight_factor: float = 1.0


def render_config_text(base_text: str, overrides: Dict[str, Any]) -> str:
    """
    Take the text of the base config.py and append an OVERRIDES block at the
    end so the original stays intact.
    """
    lines = [base_text.rstrip(), "", "", "### --- OVERRIDES FOR THIS TRIAL --- ###"]
    for k, v in overrides.items():
        if isinstance(v, str):
            rhs = f'"{v}"'
        else:
            rhs = repr(v)
        lines.append(f"{k} = {rhs}")
    return "\n".join(lines) + "\n"


def run_main_in_isolated_dir(
    config_text: str, run_id: str
) -> Tuple[int, str, str, Path]:
    """
    Create a trial folder, drop in the trial config.py and a copy of main.py,
    then execute main.py and capture stdout/stderr.
    """
    trial_dir = LEADERBOARD_DIR / f"exp_{run_id}"
    trial_dir.mkdir(parents=True, exist_ok=True)

    (trial_dir / "config.py").write_text(config_text, encoding="utf-8")
    shutil.copy2(MAIN_SRC, trial_dir / "main.py")

    # run main.py inside the trial_dir so its `import config` picks up this trial's config
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [sys.executable, "main.py"]
    proc = subprocess.run(
        cmd,
        cwd=str(trial_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return proc.returncode, proc.stdout, proc.stderr, trial_dir


# regexes for parsing main.py's stdout
RE_SECTION = re.compile(
    r"Classification CV results:\s*(.*?)\s*(?:Model saved|Total runtime|$)", re.S
)
RE_METRIC = re.compile(r"^\s*([a-zA-Z_]+)\s*:\s*([0-9.]+)\s*±\s*([0-9.]+)", re.M)
RE_BESTHP = re.compile(
    r"Best hyperparameters:\s*(.*?)\s*(?:Classification CV results|Total runtime|$)",
    re.S,
)
RE_HP_LINE = re.compile(r"^\s*(.+?):\s*(.+)$", re.M)
RE_RUNTIME = re.compile(r"Total runtime:\s*([0-9.]+)\s*seconds")


def parse_output(stdout: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "accuracy": {"mean": None, "std": None},
        "precision_macro": {"mean": None, "std": None},
        "recall_macro": {"mean": None, "std": None},
        "f1_macro": {"mean": None, "std": None},
    }
    msec = RE_SECTION.search(stdout)
    if msec:
        metrics_blob = msec.group(1)
        for name, mean, std in RE_METRIC.findall(metrics_blob):
            try:
                out.setdefault(name, {})
                out[name]["mean"] = float(mean)
                out[name]["std"] = float(std)
            except Exception:
                pass
    mhp = RE_BESTHP.search(stdout)
    if mhp:
        best_blob = mhp.group(1)
        best = {}
        for k, v in RE_HP_LINE.findall(best_blob):
            best[k.strip()] = v.strip()
        out["best_params"] = best
    mr = RE_RUNTIME.search(stdout)
    if mr:
        out["runtime_sec"] = float(mr.group(1))
    else:
        out["runtime_sec"] = None
    return out


def write_row_csv(path: Path, headers: List[str], row: List[Any]) -> None:
    import csv

    file_exists = path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(headers)
        w.writerow(row)


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _fmt4(x):
    return f"{x:.4f}" if isinstance(x, (int, float)) else "NA"


def _fmt1(x):
    return f"{x:.1f}" if isinstance(x, (int, float)) else "?"


def default_grid() -> List[TrialSpec]:
    models = [
        "logistic_regression",
        "random_forest",
        "xgboost",
        "hist_gradient_boosting_classifier",
    ]
    samplers = ["hybrid_under_smote", "random_under"]
    feature_methods = ["kbest", "percentile"]
    thresh_opts = [True, False]

    k_opts = [20, 40, "all"]
    p_opts = [10, 30, 100]
    pf_opts = [1.0, 1.5, 2.0, 3.0]

    trials: List[TrialSpec] = []
    for m, s, fm, tt, pf in itertools.product(
        models, samplers, feature_methods, thresh_opts, pf_opts
    ):
        if fm == "kbest":
            for k in k_opts:
                trials.append(
                    TrialSpec(
                        model=m,
                        sampling=s,
                        feature_method=fm,
                        enable_threshold_tuning=tt,
                        use_sample_weight=True,
                        positive_weight_factor=pf,
                        kbest_k=k,
                    )
                )
        else:
            for p in p_opts:
                trials.append(
                    TrialSpec(
                        model=m,
                        sampling=s,
                        feature_method=fm,
                        enable_threshold_tuning=tt,
                        use_sample_weight=True,
                        positive_weight_factor=pf,
                        percentile=p,
                    )
                )
    return trials


def make_overrides(spec: TrialSpec) -> Dict[str, Any]:
    overrides = {
        "model": spec.model,
        "model_type": "classification",
        "pipeline_type": "imbalanced_learn",
        "sampling": spec.sampling,
        "enable_feature_tuning": False,
        "feature_method": spec.feature_method,
        "enable_threshold_tuning": spec.enable_threshold_tuning,
        "output_folder": f"artifacts_{spec.model}",
        "output_dir": f"artifacts_{spec.model}",
        "save_model": True,
        "use_sample_weight": spec.use_sample_weight,
        "positive_weight_factor": spec.positive_weight_factor,
        "verbose": 0,
        "refit": True,
        "cv_folds": 3,
        "n_jobs": max(1, os.cpu_count() - 1),
    }
    if spec.feature_method == "kbest":
        overrides["k_best_k"] = spec.kbest_k
    elif spec.feature_method == "percentile":
        overrides["percentile"] = spec.percentile
    return overrides


def main():
    parser = argparse.ArgumentParser(
        description="Run a leaderboard of main.py trials without touching main.py."
    )
    parser.add_argument(
        "--max-trials",
        type=int,
        default=None,
        help="Limit the number of trials (for quick smoke tests).",
    )
    parser.add_argument(
        "--only-model", type=str, default=None, help="Restrict to a single model key."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print planned trials and exit."
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Keep per-trial folders (always kept in leaderboard_runs).",
    )
    args = parser.parse_args()

    base_cfg_text = BASE_CONFIG_SRC.read_text(encoding="utf-8")

    trials = default_grid()
    if args.only_model:
        trials = [t for t in trials if t.model == args.only_model]
    if args.max_trials:
        trials = trials[: args.max_trials]

    if args.dry_run:
        for i, t in enumerate(trials, 1):
            print(i, asdict(t))
        return

    csv_headers = [
        "run_id",
        "model",
        "sampling",
        "feature_method",
        "kbest_k",
        "percentile",
        "enable_threshold_tuning",
        "accuracy_mean",
        "precision_macro_mean",
        "recall_macro_mean",
        "f1_macro_mean",
        "runtime_sec",
        "notes",
        "trial_dir",
    ]

    for i, spec in enumerate(trials, 1):
        run_id = uuid.uuid4().hex[:8]
        overrides = make_overrides(spec)
        cfg_text = render_config_text(base_cfg_text, overrides)

        print(
            f"\n— Trial {i}/{len(trials)} — {spec.model} | {spec.sampling} | {spec.feature_method} "
            f"{'(thr)' if spec.enable_threshold_tuning else ''} — run_id={run_id}"
        )

        rc, out, err, tdir = run_main_in_isolated_dir(cfg_text, run_id)

        (tdir / "stdout.txt").write_text(out, encoding="utf-8")
        (tdir / "stderr.txt").write_text(err, encoding="utf-8")

        if rc != 0:
            print("  ✖ main.py failed. See stderr.txt")
            record = {
                "run_id": run_id,
                "spec": asdict(spec),
                "returncode": rc,
                "stdout_path": str(tdir / "stdout.txt"),
                "stderr_path": str(tdir / "stderr.txt"),
                "parse": None,
                "error": "nonzero return code",
            }
            append_jsonl(LEADERBOARD_JSON, record)
            write_row_csv(
                LEADERBOARD_CSV,
                csv_headers,
                [
                    run_id,
                    spec.model,
                    spec.sampling,
                    spec.feature_method,
                    spec.kbest_k,
                    spec.percentile,
                    spec.enable_threshold_tuning,
                    "",
                    "",
                    "",
                    "",
                    "",
                    spec.notes,
                    str(tdir),
                ],
            )
            continue

        parsed = parse_output(out)
        acc = parsed.get("accuracy", {}).get("mean")
        prec = parsed.get("precision_macro", {}).get("mean")
        rec = parsed.get("recall_macro", {}).get("mean")
        f1m = parsed.get("f1_macro", {}).get("mean")
        rt = parsed.get("runtime_sec", None)

        record = {
            "run_id": run_id,
            "spec": asdict(spec),
            "metrics": parsed,
            "stdout_path": str(tdir / "stdout.txt"),
            "stderr_path": str(tdir / "stderr.txt"),
            "trial_dir": str(tdir),
        }
        append_jsonl(LEADERBOARD_JSON, record)

        write_row_csv(
            LEADERBOARD_CSV,
            csv_headers,
            [
                run_id,
                spec.model,
                spec.sampling,
                spec.feature_method,
                spec.kbest_k,
                spec.percentile,
                spec.enable_threshold_tuning,
                acc,
                prec,
                rec,
                f1m,
                rt,
                spec.notes,
                str(tdir),
            ],
        )

        print(
            f"  ✓ f1_macro={_fmt4(f1m)} (acc={_fmt4(acc)}, prec={_fmt4(prec)}, rec={_fmt4(rec)}) | {_fmt1(rt)}s"
        )

    print("\nDone.")
    print(f"CSV  → {LEADERBOARD_CSV}")
    print(f"JSON → {LEADERBOARD_JSON}")
    print("Per‑trial logs & artifacts are in leaderboard_runs/exp_<run_id>/")


if __name__ == "__main__":
    main()
