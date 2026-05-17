import warnings

# stash the real showwarning
_original_showwarning = warnings.showwarning


def _squelch_unknown_categories(
    message, category, filename, lineno, file=None, line=None
):
    # drop only that OneHotEncoder UserWarning
    if category is UserWarning and "Found unknown categories" in str(message):
        return
    # otherwise, do the normal thing
    _original_showwarning(message, category, filename, lineno, file, line)


# override the warning printer
warnings.showwarning = _squelch_unknown_categories
import os
import joblib
from sklearn.model_selection import cross_validate as _sk_cross_validate
import numpy as np
from datetime import datetime
import json
import pandas as pd
from sklearn.metrics import make_scorer, f1_score
from joblib import Memory
import matplotlib.pyplot as plt
import sys
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_validate
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
)
from imblearn.over_sampling import (
    SMOTE,
    ADASYN,
    RandomOverSampler,
)
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import (
    SMOTETomek,
    SMOTEENN,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.feature_selection import (
    SelectKBest,
    RFE,
    SelectPercentile,
    f_regression,
    f_classif,
    VarianceThreshold,
)
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.svm import SVC
import random
from itertools import product
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)
from xgboost import XGBClassifier, XGBRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.compose import ColumnTransformer
from imblearn.pipeline import Pipeline as ImbPipeline
import time
from sklearn.model_selection import TunedThresholdClassifierCV
from sklearn.dummy import DummyClassifier
from imblearn.over_sampling import BorderlineSMOTE
from sklearn.model_selection import cross_val_score
import config


def _cross_validate_compat(
    estimator,
    X,
    y=None,
    *,
    groups=None,
    scoring=None,
    cv=None,
    n_jobs=None,
    verbose=0,
    fit_params=None,
    **kwargs,
):
    """
    Works on both old (has fit_params) and new (no fit_params) sklearn.
    """
    try:
        # Old sklearn (accepts fit_params)
        return _sk_cross_validate(
            estimator,
            X,
            y,
            groups=groups,
            scoring=scoring,
            cv=cv,
            n_jobs=n_jobs,
            verbose=verbose,
            **kwargs,
        )
    except TypeError as e:
        # New sklearn (fit_params removed)
        if "unexpected keyword argument 'fit_params'" in str(e):
            return _sk_cross_validate(
                estimator,
                X,
                y,
                groups=groups,
                scoring=scoring,
                cv=cv,
                n_jobs=n_jobs,
                verbose=verbose,
                # no fit_params here
                **kwargs,
            )
        raise


results_messages = ""
start_time = time.time()

target = config.target
df = pd.read_csv(config.data_dir, na_values=["?"])
df[config.target] = pd.to_numeric(df[config.target], errors="coerce")
df = df.dropna(subset=[config.target])

# Drop excludes if they exist
if config.exclude_columns:
    cols_to_drop = [c for c in config.exclude_columns if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

# Then select columns if specified
if config.select_columns:
    df = df[config.select_columns + [config.target]]

_label_blocklist = {config.target, "target"}

# Start from config lists but drop any labels
clean_num_cols = [c for c in config.NUMERICAL_COLUMNS if c not in _label_blocklist]
clean_cat_cols = [c for c in config.CATEGORICAL_COLUMNS if c not in _label_blocklist]

# Keep only the ones that actually exist in the current df (after select_columns / excludes)
existing_num_cols = [c for c in clean_num_cols if c in df.columns]
existing_cat_cols = [c for c in clean_cat_cols if c in df.columns]

# Log missing (post-clean), so the message doesn’t complain about the target
miss_num = set(clean_num_cols) - set(existing_num_cols)
miss_cat = set(clean_cat_cols) - set(existing_cat_cols)
if miss_num:
    print(f"Dropped missing numeric cols: {sorted(miss_num)}")
if miss_cat:
    print(f"Dropped missing categorical cols: {sorted(miss_cat)}")

num_cols, cat_cols = existing_num_cols, existing_cat_cols


num_imputer = SimpleImputer(strategy=config.imputation_strategy)
cat_imputer = SimpleImputer(strategy="most_frequent")


# 1) build numeric sub‐pipeline
numeric_steps = [("imputer", num_imputer)]
if config.enable_scaling:
    if config.scaler_type == "standard":
        numeric_steps.append(("scaler", StandardScaler()))
    elif config.scaler_type == "minmax":
        numeric_steps.append(("scaler", MinMaxScaler()))
    elif config.scaler_type == "robust":
        numeric_steps.append(("scaler", RobustScaler()))
numeric_transformer = Pipeline(numeric_steps)

# 2) build categorical sub‐pipeline
cat_steps = [("imputer", cat_imputer)]
if config.enable_encoding:
    if config.d_encoding_type == "onehot":
        cat_steps.append(
            (
                "encoder",
                OneHotEncoder(
                    drop="first", sparse_output=False, handle_unknown="ignore"
                ),
            )
        )
    else:  # ordinal
        cat_steps.append(
            (
                "encoder",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            )
        )
categorical_transformer = Pipeline(cat_steps)

# 3) combine into preprocessor
preprocessor = ColumnTransformer(
    [
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols),
    ]
)


# # abs corr of every numeric col with target
# corrs = df[num_cols + [target]].corr()[target] \
#     .abs() \
#     .sort_values(ascending=False)
# # pick cols below threshold (ignore the target itself)
# low_corr = corrs[corrs < 0.1].index.difference([config.target])

# # drop them
# if config.drop_low_cor_numerics == True:
#     df.drop(columns=low_corr, inplace=True)
#     print(f"Dropped low-corr numerics: {list(low_corr)}")


# if config.group_rares == True:
#     for col in cat_cols:
#         freq = df[col].value_counts(normalize=True)
#         rare = freq[freq < 0.05].index
#         if len(rare):
#             df[col] = df[col].replace(rare, "other")
#             print(f"Grouped rares in {col}: {list(rare)}")


if config.enable_outlier_removal:
    if config.outlier_method == "iqr":
        # only on numeric cols
        num_cols = df.select_dtypes(include="number")
        Q1 = num_cols.quantile(0.25)
        Q3 = num_cols.quantile(0.75)
        IQR = Q3 - Q1
        # keep rows where every numeric col is within [Q1–1.5·IQR, Q3+1.5·IQR]
        mask = ~((num_cols < (Q1 - 1.5 * IQR)) | (num_cols > (Q3 + 1.5 * IQR))).any(
            axis=1
        )
        df = df.loc[mask].copy()

X = df.drop(columns=[target])
y = df[target]

# Drop any stray label-like columns from features (e.g., the loader’s 'target')
if "target" in X.columns and "target" != config.target:
    X = X.drop(columns=["target"])

print(np.unique(y))


# 2. Instantiate estimator
def get_estimator(name):
    mapping = {
        "linear_regression": LinearRegression,
        "ridge": Ridge,
        "lasso": Lasso,
        "logistic_regression": LogisticRegression,
        "svm": SVC,
        "knn": KNeighborsClassifier,
        "random_forest": RandomForestClassifier,
        "gradient_boosting": GradientBoostingClassifier,
        "xgboost": XGBClassifier,
        "naive_bayes": GaussianNB,
        "random_forest_regressor": RandomForestRegressor,
        "gradient_boosting_regressor": GradientBoostingRegressor,
        "xgboost_regressor": XGBRegressor,
        "hist_gradient_boosting_regressor": HistGradientBoostingRegressor,
        "hist_gradient_boosting_classifier": HistGradientBoostingClassifier,
    }
    return mapping[name]()


# assume X, y are your features and binary target array
dummy = DummyClassifier(strategy="most_frequent")
scores = cross_val_score(dummy, X, y, cv=5, scoring="accuracy")
print("Dummy accuracy (majority class):", scores.mean())

scoresF1 = cross_val_score(dummy, X, y, cv=5, scoring="f1_macro")
print("Dummy F1_macro (majority baseline):", scoresF1.mean())


estimator = get_estimator(config.model)

use_thresh = bool(getattr(config, "enable_threshold_tuning", False))
if use_thresh:
    estimator = TunedThresholdClassifierCV(
        estimator,
        scoring=getattr(config, "threshold_scoring", "balanced_accuracy"),
        thresholds=getattr(config, "threshold_grid", 100),  # int or list
        response_method="auto",  # uses predict_proba if available, else decision_function
        cv=None,  # TunedThresholdCV does its own 5-fold by default
        refit=True,
        n_jobs=getattr(config, "n_jobs", None),
    )

if hasattr(estimator, "max_iter"):
    estimator.set_params(max_iter=config.max_iter_global)
if hasattr(estimator, "random_state"):
    estimator.set_params(random_state=config.random_state)


# 3. Build preprocessing and feature-selection steps
steps = [
    ("preprocessor", preprocessor),
]


if config.enable_polynomial:
    steps.append(("poly", PolynomialFeatures(degree=config.degree, include_bias=False)))


# 3) inject sampler if requested
if config.pipeline_type == "imbalanced_learn" and config.sampling:
    sampler_name = str(config.sampling).lower()
    if sampler_name == "smote":
        steps.append(
            (
                "sampler",
                SMOTE(
                    random_state=config.random_state,
                    sampling_strategy=config.sampling_strategy,
                ),
            )
        )
    elif sampler_name == "adasyn":
        steps.append(
            (
                "sampler",
                ADASYN(
                    random_state=config.random_state,
                    sampling_strategy=config.sampling_strategy,
                ),
            )
        )
    elif sampler_name == "random_over":
        steps.append(
            (
                "sampler",
                RandomOverSampler(
                    random_state=config.random_state,
                    sampling_strategy=config.sampling_strategy,
                ),
            )
        )
    elif sampler_name == "random_under":
        steps.append(
            (
                "sampler",
                RandomUnderSampler(
                    random_state=config.random_state,
                    sampling_strategy=config.sampling_strategy,
                ),
            )
        )
    elif sampler_name == "smote_tomek":
        steps.append(
            (
                "sampler",
                SMOTETomek(
                    sampling_strategy=config.sampling_strategy,
                    random_state=config.random_state,
                    smote=SMOTE(random_state=config.random_state, k_neighbors=5),
                ),
            )
        )
    elif sampler_name == "smote_enn":
        steps.append(
            (
                "sampler",
                SMOTEENN(
                    sampling_strategy=config.sampling_strategy,
                    random_state=config.random_state,
                    smote=SMOTE(random_state=config.random_state, k_neighbors=5),
                ),
            )
        )
    elif sampler_name == "borderline_smote":
        steps.append(
            (
                "sampler",
                BorderlineSMOTE(
                    random_state=config.random_state,
                    sampling_strategy=config.sampling_strategy,
                    kind="borderline-1",
                ),
            )
        )
    elif sampler_name == "hybrid_under_smote":
        # light undersample negatives first, then oversample positives to balance
        under_ratio = getattr(
            config, "hybrid_under_ratio", 0.5
        )  # keep ~50% of negatives
        over_ratio = getattr(config, "hybrid_over_ratio", 1.0)  # end near 1:1
        steps.append(
            (
                "sampler_under",
                RandomUnderSampler(
                    random_state=config.random_state,
                    sampling_strategy=under_ratio,
                ),
            )
        )
        steps.append(
            (
                "sampler_over",
                SMOTE(
                    random_state=config.random_state,
                    sampling_strategy=over_ratio,
                    k_neighbors=getattr(config, "hybrid_smote_k", 5),
                ),
            )
        )
    else:
        raise ValueError(f"Unknown sampling option: {config.sampling}")


# 3.5 Feature selection
if config.feature_method == "kbest":
    steps.append(("var_thresh", VarianceThreshold(threshold=0.0)))
    func = (
        mutual_info_classif
        if config.kbest_score == "mi"
        else (f_regression if config.model_type == "regression" else f_classif)
    )
    steps.append(("select_kbest", SelectKBest(score_func=func, k=config.k_best_k)))
elif config.feature_method == "pca":
    steps.append(("pca", PCA(n_components=config.pca_components)))
elif config.feature_method == "rfe":
    base_est = LinearRegression()
    steps.append(
        ("rfe", RFE(estimator=base_est, n_features_to_select=config.rfe_n_features))
    )
elif config.feature_method == "percentile":
    steps.append(("percentile", SelectPercentile(percentile=config.percentile)))


# --- SAFETY: drop any None steps so GridSearch can't touch them ---
steps = [(name, est) for (name, est) in steps if est is not None]


# 4. Create pipeline (append model placeholder)

cache = Memory(None, verbose=0)

if config.pipeline_type == "imbalanced_learn":
    pipeline = ImbPipeline(steps + [("model", estimator)], memory=cache)
elif config.pipeline_type == "sklearn":
    pipeline = Pipeline(steps + [("model", estimator)], memory=cache)
    

def build_pipeline_with_sampling(sampling_mode):
    local_steps = [("preprocessor", preprocessor)]
    if sampling_mode == "hybrid":
        local_steps += [
            (
                "sampler_under",
                RandomUnderSampler(
                    random_state=config.random_state,
                    sampling_strategy=getattr(config, "hybrid_under_ratio", 0.5),
                ),
            ),
            (
                "sampler_over",
                SMOTE(
                    random_state=config.random_state,
                    sampling_strategy=getattr(config, "hybrid_over_ratio", 1.0),
                    k_neighbors=getattr(config, "hybrid_smote_k", 5),
                ),
            ),
        ]
    elif sampling_mode == "rand_under":
        local_steps += [
            (
                "sampler",
                RandomUnderSampler(
                    random_state=config.random_state,
                    sampling_strategy=getattr(config, "sampling_strategy", 0.5),
                ),
            )
        ]
    else:
        raise ValueError(sampling_mode)

    if config.pipeline_type == "imbalanced_learn":
        return ImbPipeline(local_steps + [("model", estimator)], memory=cache)
    return Pipeline(local_steps + [("model", estimator)], memory=cache)


# quick A/B (no param search), uses your CV + metrics list
if getattr(config, "quick_compare_sampling", True):
    import numpy as np
    from sklearn.model_selection import cross_validate

    metrics = {
        m: m
        for m in (
            config.classification_metrics
            if config.model_type == "classification"
            else config.regression_metrics
        )
    }
    for label, mode in [("HYBRID", "hybrid"), ("RAND_UNDER", "rand_under")]:
        pipe = build_pipeline_with_sampling(mode)
        cv = _cross_validate_compat(
            pipe,
            X,
            y,
            cv=config.cv_folds,
            scoring=metrics,
            n_jobs=config.n_jobs,
        )
        results_messages += f"\n[{label}] CV means:\n"
        for m in metrics:
            v = cv[f"test_{m}"]
            results_messages += f"  {m:20s}: {np.mean(v):.4f} ± {np.std(v):.4f}\n"


# 1) Build the model’s param grid
# 5. Prepare hyperparameter grid for Grid/RandomizedSearchCV
if config.model == "logistic_regression":
    vals = config.param_grids.get("logistic_regression", {})
    Cs = vals.get("C", [1.0])
    iters = vals.get("max_iter", [1000])
    cw = vals.get("class_weight", ["balanced"])
    l1_ratios = [r for r in vals.get("l1_ratio", []) if r is not None]

    # Three compatible sub-grids:
    param_grid = [
        # liblinear supports l1/l2 (binary), no elasticnet, no l1_ratio
        {
            "model__solver": ["liblinear"],
            "model__penalty": ["l1", "l2"],
            "model__C": Cs,
            "model__max_iter": iters,
            "model__class_weight": cw,
        },
        # saga supports l1/l2 (still no l1_ratio)
        {
            "model__solver": ["saga"],
            "model__penalty": ["l1", "l2"],
            "model__C": Cs,
            "model__max_iter": iters,
            "model__class_weight": cw,
        },
        # elasticnet ONLY with saga, and ONLY here do we expose l1_ratio
        {
            "model__solver": ["saga"],
            "model__penalty": ["elasticnet"],
            "model__l1_ratio": l1_ratios if l1_ratios else [0.5],
            "model__C": Cs,
            "model__max_iter": iters,
            "model__class_weight": cw,
        },
    ]
else:
    # default: build from the config dict as before
    param_grid = {
        f"model__{param}": values
        for param, values in config.param_grids.get(config.model, {}).items()
    }

# (keep your sampler param injection after this so it augments param_grid)


# ---- place this RIGHT AFTER param_grid is created ----
def _inject_sampler_params(param_grid, steps, sampling, sampler_params):
    if not sampling or not sampler_params:
        return param_grid

    samp = str(sampling).lower()
    has_single = any(name == "sampler" for name, _ in steps)
    has_hybrid = any(name == "sampler_under" for name, _ in steps) and any(
        name == "sampler_over" for name, _ in steps
    )

    def _apply(grid_dict):
        if has_single:
            # single-step samplers live at "sampler__*"
            if samp in {"random_under", "random_over"}:
                # unify to the estimator's true param name
                # prefer an explicit 'sampling_strategy' if provided,
                # else map the hybrid keys to the single estimator:
                ss = sampler_params.get("sampling_strategy")
                if ss is None:
                    if samp == "random_under":
                        ss = sampler_params.get("under_sampling_strategy")
                    else:  # random_over
                        ss = sampler_params.get("over_sampling_strategy")
                if ss is not None:
                    grid_dict["sampler__sampling_strategy"] = ss

            elif samp == "smote":
                ss = sampler_params.get("sampling_strategy")
                if ss is not None:
                    grid_dict["sampler__sampling_strategy"] = ss
                kn = sampler_params.get("k_neighbors")
                if kn is not None:
                    grid_dict["sampler__k_neighbors"] = kn

            elif samp == "adasyn":
                ss = sampler_params.get("sampling_strategy")
                if ss is not None:
                    grid_dict["sampler__sampling_strategy"] = ss
                nn = sampler_params.get(
                    "n_neighbors", sampler_params.get("k_neighbors")
                )
                if nn is not None:
                    grid_dict["sampler__n_neighbors"] = nn

            elif samp in {"smote_tomek", "smote_enn"}:
                # these wrap SMOTE inside; only k_neighbors belongs under smote
                kn = sampler_params.get("k_neighbors")
                if kn is not None:
                    grid_dict["sampler__smote__k_neighbors"] = kn

        elif has_hybrid:
            # two-step: RandomUnderSampler then SMOTE
            under_list = sampler_params.get("under_sampling_strategy")
            over_list = sampler_params.get("over_sampling_strategy")
            k_list = sampler_params.get("smote_k_neighbors") or sampler_params.get(
                "k_neighbors"
            )
            if under_list is not None:
                grid_dict["sampler_under__sampling_strategy"] = under_list
            if over_list is not None:
                grid_dict["sampler_over__sampling_strategy"] = over_list
            if k_list is not None:
                grid_dict["sampler_over__k_neighbors"] = k_list
        return grid_dict

    if isinstance(param_grid, list):
        return [_apply(dict(g)) for g in param_grid]
    return _apply(dict(param_grid))


param_grid = _inject_sampler_params(
    param_grid,
    steps,
    config.sampling,
    getattr(config, "sampler_params", None),
)
# ---- continue with scoring/search setup below ----


def _remap_grid_for_threshold_tuner(pg, enabled):
    if not enabled:
        return pg

    def _remap(d):
        out = {}
        for k, v in d.items():
            if k.startswith("model__"):
                out["model__estimator__" + k[len("model__") :]] = v
            else:
                out[k] = v
        return out

    if isinstance(pg, list):
        return [_remap(dict(x)) for x in pg]
    return _remap(dict(pg))


param_grid = _remap_grid_for_threshold_tuner(param_grid, use_thresh)


# --- add feature-selection tuning keys to param_grid (ONLY the chosen method) ---
def _pg_add(pg, key, values):
    # Add a param to dict-or-list param_grid
    if isinstance(pg, list):
        for g in pg:
            g[key] = values
        return pg
    pg[key] = values
    return pg


if getattr(config, "enable_feature_tuning", False):
    if config.feature_method == "kbest":
        # ensure k ≤ n_features_after_preprocessing (keep "all")
        preprocessor.fit(
            X
        )  # just to count columns after OHE; pipeline will refit per fold
        n_feats = preprocessor.transform(X.iloc[:1]).shape[1]
        raw_ks = getattr(config, "kbest_grid", [10, 20, 40, "all"])
        ks = [
            k
            for k in raw_ks
            if (k == "all") or (isinstance(k, int) and 1 <= k <= n_feats)
        ]
        if ks:
            param_grid = _pg_add(param_grid, "select_kbest__k", ks)

    elif config.feature_method == "percentile":
        percs = getattr(config, "percentile_grid", [5, 10, 20, 30, 50, 100])
        # Percentile is always safe in (0, 100]; include 100 for "no reduction"
        param_grid = _pg_add(param_grid, "percentile__percentile", percs)
# --- end feature-selection tuning block ---


# 2) Pick the right scoring metric
if config.model_type == "regression":
    scoring = config.scoring_regression
else:
    scoring = config.scoring_classification

# 3) Run hyperparameter search if enabled and grid isn’t empty
if config.enable_tuning and param_grid:
    if config.search_type == "grid":
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring=scoring,
            cv=config.cv_folds,
            n_jobs=config.n_jobs,
            verbose=config.verbose,
            refit=config.refit,
        )
    else:  # randomized search
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=config.random_search_n_iter,
            random_state=config.random_search_random_state,
            scoring=scoring,
            cv=config.cv_folds,
            n_jobs=config.n_jobs,
            verbose=config.verbose,
            refit=config.refit,
        )

    search.fit(X, y)
    best_pipeline = search.best_estimator_

else:
    # No tuning: apply defaults to the pipeline's final model step
    pipeline.named_steps["model"].set_params(
        **config.default_params.get(config.model, {})
    )
    best_pipeline = pipeline.fit(X, y)
    print(f"Model selected: {config.model}")

if config.enable_tuning and param_grid:
    print("Best hyperparameters:")
    results_messages += "Best hyperparameters:\n"
    for full_name, val in search.best_params_.items():
        name = full_name.replace("model__", "")
        results_messages += f"  {name}: {val}\n"
else:
    results_messages += "Parameters used (defaults):\n"
    for name, val in config.default_params.get(config.model, {}).items():
        results_messages += f"  {name}: {val}\n"


# 7. Evaluate with cross-validation
if config.model_type == "regression":
    scores = cross_validate(
        best_pipeline,
        X,
        y,
        cv=config.cv_folds,
        scoring={m: m for m in config.classification_metrics},
        n_jobs=config.n_jobs,
    )

    print("Regression CV results:")
    for m in config.regression_metrics:
        v = scores[f"test_{m}"]
        fmt = f"{v.mean():.4f} ± {v.std():.4f}"
        if config.show_metric_names:
            # print with metric name
            print(f" {m:30}: {fmt}")
        else:
            # just the numbers
            print(fmt)


else:
    scores = _cross_validate_compat(
        best_pipeline,
        X,
        y,
        cv=config.cv_folds,
        scoring={m: m for m in config.classification_metrics},
        n_jobs=config.n_jobs,
    )

    results_messages += "Classification CV results:\n"
    for m in config.classification_metrics:
        v = scores[f"test_{m}"]
        fmt = f"{v.mean():.4f} ± {v.std():.4f}"
        if config.show_metric_names:
            results_messages += f" {m:30}: {fmt}\n"
        else:
            results_messages += f"{fmt}\n"

    # 8. Save trained model
    if config.save_model:
        os.makedirs(config.output_dir, exist_ok=True)
        filepath = os.path.join(config.output_dir, config.model_file)
        joblib.dump(best_pipeline, filepath)
        results_messages += f"Model saved to {filepath}\n"


end_time = time.time()
elapsed = end_time - start_time
results_messages += f"Total runtime: {elapsed:.2f} seconds\n"


# Figure out which metrics actually ran (robust to config changes)
metric_names = [k[5:] for k in scores.keys() if k.startswith("test_")]

# Best params: from search if we tuned, else from defaults
if "search" in locals():
    raw_params = search.best_params_
else:
    raw_params = config.default_params.get(config.model, {})

# Strip pipeline prefixes so the table is cleaner
clean_params = {
    k.replace("model__estimator__", "").replace("model__", ""): v
    for k, v in raw_params.items()
}

# Build one-row record
row = {
    "timestamp": datetime.now().isoformat(timespec="seconds"),
    "model": config.model,
    "model_type": config.model_type,
    "cv_folds": int(config.cv_folds),
    "pipeline_type": config.pipeline_type,
    "sampling": str(getattr(config, "sampling", None) or "none"),
    "threshold_tuning": bool(getattr(config, "enable_threshold_tuning", False)),
    "threshold_scoring": getattr(config, "threshold_scoring", None),
    "runtime_sec": float(elapsed),
    "n_rows": int(len(df)),
    "n_features_raw": int(X.shape[1]),
    # columns used / dropped
    "used_num_cols": json.dumps(existing_num_cols),
    "used_cat_cols": json.dumps(existing_cat_cols),
    "dropped_missing_num": json.dumps(sorted(list(miss_num))),
    "dropped_missing_cat": json.dumps(sorted(list(miss_cat))),
    "dropped_excluded": json.dumps(locals().get("cols_to_drop", [])),
    "selected_columns": (
        json.dumps(config.select_columns) if config.select_columns else "all"
    ),
    # best params (json to keep one cell)
    "best_params": json.dumps(clean_params, default=str),
}

# Add metric means/stds as flat columns, e.g. f1_macro_mean, f1_macro_std
for m in metric_names:
    vals = scores.get(f"test_{m}")
    if vals is not None:
        row[f"{m}_mean"] = float(np.mean(vals))
        row[f"{m}_std"] = float(np.std(vals))

# Write or append
out_dir = getattr(config, "output_dir", ".")
os.makedirs(out_dir, exist_ok=True)
csv_path = os.path.join(out_dir, "result_table.csv")

result_df = pd.DataFrame([row])
write_header = not os.path.exists(csv_path)
result_df.to_csv(
    csv_path,
    mode="a" if not write_header else "w",
    header=write_header,
    index=False,
)

results_messages += f"Results appended to {csv_path}\n"
# === end append block ===

print(results_messages)



sys.exit()
