# config.py
import os


# Paths
data_dir = "/Users/aria207/Desktop/LiverProject/data/processed/nhanes_master.csv"
output_dir = "/Users/aria207/Desktop/LiverProject/main_runs"

# Target and feature selection
target = "MCQ510A"
select_columns = [
    # Glycemic markers
    "LBXGLU",  # Fasting glucose (mmol/L)  — drop LBXGLU to avoid collinearity
    "DIQ010",  # Doctor told you have diabetes
    "LBXGH",  # Glycohemoglobin (%)
    # Elastography & CAP
    "LUXSMED",  # Elastography median stiffness (kPa)
    "LUXSIQR",  # Elastography IQR (kPa)
    "LUXCAPM",  # CAP median (dB/m)
    # Inflammation marker
    "LBXHSCRP",  # High-sensitivity CRP (mg/L)
    # Physical activity
    "PAD790Q",  # Frequency of moderate recreational activities
    "PAD680",  # Minutes sedentary activity per day
    # Nutrition
    "TTFAT",  # Total fat (g)
    "TSFAT",  # Saturated fat (g)
    "TPROT",  # Protein intake (g)
    "TKCAL",  # Energy intake (kcal)
    "TCARB",  # Total carbohydrate (g)
    "mono_total_fat_ratio",
    # Anthropometrics
    "BMXBMI",  # Body mass index (kg/m²)
    "BMXHIP",  # Hip circumference (cm)
    "RIDRETH3",  # Race/Hispanic origin (6 categories)
    "BMXWT",  # Weight (kg)
    "BMXWAIST",  # Waist circumference (cm)
    "BMXHT",  # Height (cm)
    "RIDAGEYR",  # Age in years
    "RIAGENDR",  #Gender
    # CBC
    "LBXRBCSI",  # Red blood cell count (10⁶ cells/µL)
    "LBXPLTSI",  # Platelet count (10³ cells/µL)
    "LBXWBCSI",  # White blood cell count (10³ cells/µL)
    # Other relevant labs
    "LBXMCHSI",  # Mean cell hemoglobin concentration (g/dL)
    "LBXRDW",  # Red cell distribution width (%)
    "LBXMCVSI",  # Mean cell volume (fL)
    "LBXMC",  # Mean cell hemoglobin (pg)
    "LBXHCT",  # Hematocrit (%)
    "LBXAGP",  # Serum α-1-acid glycoprotein (mg/L)
    "AGP_missing",
    
    "LBDHRPLC",  # Hepatitis C RNA positive? (1=Yes,2=No)
    "LBXHA",  # Hepatitis A antibody status (1=Negative,2=Equivocal,3=Positive)
    "LBXHBS",  # Hepatitis B surface antigen status (1=Negative,2=Positive)
]
# list of columns to use (excluding target), or None for all

select_columns = None


exclude_columns = [
    # 1) Identifiers / merge junk
    "SEQN",
    "cycle",
    # 2) Survey design + weights (never use as features)
    "SDMVPSU",
    "SDMVSTRA",  # PSU and strata IDs
    "SDDSRVYR",  # cycle code (prevents learning cycle artifacts)
    "WTINT2YR",
    "WTMEC2YR",  # interview/exam weights
    "WTPH2YR",
    "WTSH2YR",  # lab sub-sample weights (phlebotomy/hsCRP)
    "WTSAF2YR",
    "WTSAF4YR",  # fasting subsample weights (if present)
    "WTDRD1",
    "WTDRD2",
    "WTDR2D",  # dietary day weights (if present)
    # 3) Interview/exam logistics, not physiological signal
    "RIDSTATR",  # interview/exam status
    "RIDEXMON",  # exam month
    # 4) Any duplicate-suffix columns from merges (handled again by patterns below)
    "WTPH2YR_x",
    "WTPH2YR_y",
    
    
    "target" , #Do you still have a liver condition
    "MCQ160L",  # Ever told you had a liver condition? (1=Yes,2=No)
    # "MCQ510A",  # Liver condition: Fatty liver
    # "MCQ510B",  # Liver condition: Liver Fibrosis
    # "MCQ510C",  # Liver conditino: Liver cirrhosis
    # "MCQ510D",  # Liver condition: Viral Hepatitus
    # "MCQ510E",  # Liver condition: Autoimmune hepatitus
    # "MCQ510F",  # Liver condition: Other Liver disease
    
    
    "PAD790U",  # Unit code for PAD790Q (1=minutes,2=hours,…)
    "PAD810U",  # Unit code for PAD810Q
    
    "INDFMPIR",  # Family poverty-income ratio (continuous)
]

drop_low_cor_numerics = False
group_rares = False

CATEGORICAL_COLUMNS = [
    # Alcohol questionnaire (ALQ) responses are discrete codes :contentReference[oaicite:0]{index=0}
    "ALQ111",  # Ever had ≥12 alcoholic drinks in any one year? (1=Yes, 2=No)
    "ALQ121",  # Frequency of ≥12-drink episodes per year (code 1–11)
    "ALQ130",  # Age at first ≥12-drink episode (years code)
    "ALQ142",  # Frequency of ≥5-drink episodes (code)
    "ALQ151",  # Drank ≥12 drinks in past 12 months? (1=Yes,2=No)
    # Diabetes questionnaire (DIQ) codes are categorical :contentReference[oaicite:1]{index=1}
    "DIQ010",  # Told by doctor you have diabetes? (1=Yes,2=No,3=Borderline,…)
    "DIQ160",  # Age at first diabetes diagnosis (years code)
    # Hepatitis lab flags (LBD/LBX prefixes)
    "LBDHRPLC",  # Hepatitis C RNA positive? (1=Yes,2=No)
    "LBXHA",  # Hepatitis A antibody status (1=Negative,2=Equivocal,3=Positive)
    "LBXHBS",  # Hepatitis B surface antigen status (1=Negative,2=Positive)
    # Liver-inflammation questionnaire (MCQ) flags
    "MCQ160L",  # Ever told you had a liver condition? (1=Yes,2=No)
    "MCQ170L",  # Currently have liver inflammation? (1=Yes,2=No)
    "MCQ510A",  # Cause A flag (1=Yes,2=No)
    "MCQ510B",  # Cause B flag (1=Yes,2=No)
    "MCQ510C",  # Cause C flag (1=Yes,2=No)
    "MCQ510D",  # Cause D flag (1=Yes,2=No)
    "MCQ510E",  # Cause E flag (1=Yes,2=No)
    "MCQ510F",  # Cause F flag (1=Yes,2=No)
    # Physical activity “unit” codes
    "PAD790U",  # Unit code for PAD790Q (1=minutes,2=hours,…)
    "PAD810U",  # Unit code for PAD810Q
    # Demographics and survey‐design codes
    "RIAGENDR",  # Gender (1=Male,2=Female) :contentReference[oaicite:2]{index=2}
    "RIDRETH3",  # Race/Hispanic origin (1–6 categories)
    "SMQ020",  # Smoking status (1=Never,2=Former,3=Current,4=Unknown)
]

# ── NUMERICAL NHANES MEASURES ────────────────────────────────────────────────────
NUMERICAL_COLUMNS = [
    # Alcohol‐use quantity
    "ALQ170",  # Avg. alcoholic drinks/day (continuous code)
    # Body measures (BMX) are physical measurements :contentReference[oaicite:3]{index=3}
    "BMXBMI",  # Body mass index (kg/m²)
    "BMXHIP",  # Hip circumference (cm)
    "BMXHT",  # Height (cm)
    "BMXWAIST",  # Waist circumference (cm)
    "BMXWT",  # Weight (kg)
    # Dietary intake, day 1 (DR1T*) & day 2 (DR2T*) – all grams/mg/kcal
    "TKCAL",
    "TPROT",
    "TCARB",
    "TSUGR",
    "TFIBE",
    "TTFAT",
    "TSFAT",
    "TMFAT",
    "TPFAT",
    "TCHOL",
    "TSODI",
    "mono_total_fat_ratio",
    "INDFMPIR",  # Family poverty-income ratio (continuous)
    # Hepatitis C continuous labs
    "LBDGLUSI",  # Fasting glucose (mmol/L)
    "LBDHDD",  # HDL-cholesterol (mg/dL)
    "LBDHDDSI",  # HDL-cholesterol serum index (continuous)
    # Alpha-1-acid glycoprotein is a continuous acute-phase protein :contentReference[oaicite:4]{index=4}
    "LBXAGP",  # Alpha-1-acid glycoprotein (mg/L)
    # Other continuous lab measures (LBX*)
    "LBXGH",  # Gamma-glutamyl transferase (U/L)
    "LBXGLU",  # Fasting glucose (mg/dL)
    "LBXHCT",  # Hematocrit (%)
    "LBXHGB",  # Hemoglobin (g/dL)
    "LBXHSCRP",  # C-reactive protein (mg/L)
    "LBXMC",  # Mean corpuscular hemoglobin (pg)
    "LBXMCHSI",  # MCH concentration (g/dL)
    "LBXMCVSI",  # MCV (fL)
    "LBXMPSI",  # Mean platelet volume (fL)
    "LBXPLTSI",  # Platelets (10^3 cells/µL)
    "LBXRBCSI",  # RBC count (10^6 cells/µL)
    "LBXRDW",  # RBC distribution width (%)
    "LBXWBCSI",  # WBC count (10^3 cells/µL)
    
    # Elastography (FibroScan) summary stats
    "LUXCAPM",   # Median CAP (dB/m)
    "LUXCPIQR",  # CAP interquartile range
    "LUXSIQR",   # Stiffness interquartile range (kPa)
    "LUXSIQRM",  # Ratio: stiffness IQR / median
    "LUXSMED",   # Median stiffness (kPa)
    
    # Physical activity “quantity” codes
    "PAD680",  # Minutes of moderate/vigorous activity per week
    "PAD790Q",  # Minutes of usual activity per day
    "PAD800",  # Minutes muscle‐strengthening activity per week
    "PAD810Q",  # Times per week of muscle strengthening
    "RXQ050",  # Number of prescription meds taken (continuous count)
    # Survey design & identifiers
    "SEQN",  # Respondent seq. number (ID)
    "WTPH2YR",  # 2-year sample weight
    "WTPH2YR_x",  # Sample weight (duplicate)
    "WTPH2YR_y",  # Sample weight (duplicate)
    # demographics
    "RIDAGEYR",  # age
    "AGP_missing",
]

# Preprocessing flags
enable_imputation = True  # fill missing values
imputation_strategy = "mean"  # 'mean', 'median', 'most_frequent'
enable_outlier_removal = False  # drop extreme values
outlier_method = "iqr"  # 'iqr', 'zscore'
enable_encoding = True  # convert categoricals
d_encoding_type = "onehot"  # 'onehot', 'ordinal'
enable_scaling = True  # apply scaling
scaler_type = "standard"  # 'standard', 'minmax', 'robust'
enable_polynomial = False  # add polynomial features
degree = 2  # degree of polynomial features

# Pipeline/imbalanced pipeline
pipeline_type = "imbalanced_learn"  # Options: sklearn, imbalanced_learn
sampling = "hybrid_under_smote"
# pick one of these sampler options when pipeline_type=="imbalanced_learn":
#   None            → no sampling
#   "smote"         → SMOTE
#   "adasyn"        → ADASYN
#   "random_over"   → RandomOverSampler
#   "random_under"  → RandomUnderSampler
#   "smote_tomek"   → SMOTE + Tomek links
#   "smote_enn"     → SMOTE + Edited Nearest Neighbors
#   "hybrid_under_smote"

hybrid_under_ratio = 0.5  # try 0.3 → 0.7
hybrid_over_ratio = 1.0  # 1.0 means end ~balanced
hybrid_smote_k = 5

hard_code_sampler_strategy = False
sampling_strategy = 1.0  # positives : negatives ratio
sampler_params = {
    # single-step samplers (SMOTE/ADASYN/RandomOver)
    "sampling_strategy": [0.3, 0.4, 0.5, 0.6, 0.8, 1.0],

    # hybrid under→SMOTE
    "under_sampling_strategy": [0.5, 0.6],  # middle + slightly higher
    "over_sampling_strategy":  [0.9, 1.0],  # near-balanced
    "smote_k_neighbors":       [7],         # stable choice
    # for single SMOTE variants
    "k_neighbors": [5, 7, 9, 11],
}


use_class_weight = True
class_weight = "balanced"

# Feature selection
feature_method = "pca"  # None, 'kbest', 'pca', 'rfe', 'percentile'
k_best_k = 20  # try 15, 20, 30

pca_components = 5
rfe_n_features = 10
percentile = 10  # try 10, 20, 30

enable_feature_tuning = True
kbest_score = "mi"  # "mi" or "f"
kbest_grid = [30, 40]
percentile_grid = [5, 10, 15, 20, 30, 40, 50, 80, 100]


# Model choice
model = "xgboost"
model_type = "classification"  # 'regression' or 'classification'
# Regression models:
#   'linear_regression'                # ordinary least squares
#   'ridge'                            # L2-regularized linear regression
#   'lasso'                            # L1-regularized linear regression
#   'random_forest_regressor'          # ensemble of decision-tree regressors
#   'gradient_boosting_regressor'      # sklearn’s GradientBoostingRegressor
#   'xgboost_regressor'                # XGBoost for regression
#   'hist_gradient_boosting_regressor' # fast histogram-based GBM regressor
#
# Classification models:
#   'logistic_regression'              # L2-regularized logistic regression
#   'svm'                              # support vector classifier (SVC)
#   'knn'                              # k‑nearest neighbors classifier
#   'random_forest'                    # ensemble of decision-tree classifiers
#   'gradient_boosting'                # sklearn’s GradientBoostingClassifier
#   'xgboost'                          # XGBoost for classification
#   'naive_bayes'                      # Gaussian Naive Bayes
#   'hist_gradient_boosting_classifier'# fast histogram-based GBM classifier

# Search configuration
search_type = "random"  # 'grid' or 'random'
random_search_n_iter = 10
random_search_random_state = 67

# Training & evaluation settings
test_size = 0.25
cv_folds = 4
random_state = 67

# Hyperparameter tuning grids per model
param_grids = {
    "linear_regression": {"fit_intercept": [True, False]},
    "ridge": {
        "alpha": [0.01, 0.1, 1, 10, 100],
        "solver": ["auto", "svd", "cholesky", "lsqr", "sparse_cg"],
    },
    "lasso": {
        "alpha": [0.001, 0.01, 0.1, 1, 10],
        "max_iter": [1000, 5000, 10000],
        "tol": [1e-4, 1e-3, 1e-2],
    },
    "logistic_regression": {
        "C": [0.001, 0.01, 0.1, 1, 10],
        "penalty": ["l1", "l2", "elasticnet"],
        "solver": ["liblinear", "saga"],
        "max_iter": [100, 500, 1000],
        "l1_ratio": [None, 0.5],
        "class_weight": ["balanced"],
    },
    "svm": {
        "C": [0.01, 0.1, 1, 10, 100],
        "kernel": ["linear", "rbf", "poly"],
        "gamma": ["scale", "auto"],
        "degree": [2, 3, 4],
        "max_iter": [-1],
    },
    "knn": {
        "n_neighbors": [3, 5, 7, 9],
        "weights": ["uniform", "distance"],
        "p": [1, 2],
    },
    "random_forest": {
        "n_estimators": [100, 200, 500],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None],
        "class_weight": [None, "balanced", "balanced_subsample"],
    },
    "gradient_boosting": {
        "n_estimators": [100, 200, 500],
        "learning_rate": [0.001, 0.01, 0.05, 0.1],
        "max_depth": [3, 5, 7],
        "subsample": [0.6, 0.8, 1.0],
        "max_features": ["sqrt", "log2", None],
    },
    "xgboost": {
        "n_estimators": [300, 500],
        "max_depth": [5, 7],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "scale_pos_weight": [1.0, 1.25, 1.5],  # centered around observed ratio
        "min_child_weight": [1, 3],
        "gamma": [0, 1],
        "max_delta_step": [0, 1],
        "reg_alpha": [0, 0.1],
        "reg_lambda": [1, 2],
        "eval_metric": ["aucpr"],
        "tree_method": ["hist"],
    },
    "naive_bayes": {},
    "random_forest_regressor": {
        "n_estimators": [100, 200, 500],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None],
    },
    "gradient_boosting_regressor": {
        "n_estimators": [100, 200, 500],
        "learning_rate": [0.001, 0.01, 0.05, 0.1],
        "max_depth": [3, 5, 7],
        "subsample": [0.6, 0.8, 1.0],
        "max_features": ["sqrt", "log2", None],
    },
    "xgboost_regressor": {
        "n_estimators": [100, 200, 500],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.01, 0.1, 0.2],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
    },
    "hist_gradient_boosting_classifier": {
        "max_iter": [100, 200, 300, 500, 800],
        "learning_rate": [0.005, 0.01, 0.05, 0.1, 0.2],
        "max_leaf_nodes": [15, 31, 63, 127, None],
        "max_depth": [None, 3, 5, 7, 9],
        "l2_regularization": [0.0, 0.1, 0.5, 1.0, 5.0],
        "max_bins": [64, 128, 255],
        "min_samples_leaf": [10, 20, 30, 50],  # to reduce overfitting
    },
    "hist_gradient_boosting_regressor": {
        "max_iter": [100, 200, 500],
        "learning_rate": [0.01, 0.1, 0.2],
        "max_leaf_nodes": [31, 63, None],
        "max_depth": [None, 3, 5, 7],
        "l2_regularization": [0.0, 0.1, 1.0],
        "max_bins": [128, 255],
    },
}

# Default parameters (when tuning is off)
default_params = {
    "linear_regression": {},
    "ridge": {"alpha": 1.0},
    "lasso": {"alpha": 0.1},
    "logistic_regression": {"C": 1.0, "max_iter": 100, "class_weight": "balanced"},
    "svm": {"C": 1.0, "kernel": "rbf", "max_iter": -1},
    "knn": {"n_neighbors": 5},
    "random_forest": {"n_estimators": 100, "random_state": 42},
    "gradient_boosting": {"n_estimators": 100, "learning_rate": 0.1},
    "xgboost": {"n_estimators": 100, "max_depth": 3},
    "naive_bayes": {},
    "random_forest_regressor": {
        "n_estimators": 100,
        "max_depth": 10,
        "random_state": 42,
    },
    "gradient_boosting_regressor": {"n_estimators": 100, "learning_rate": 0.1},
    "xgboost_regressor": {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1},
    "hist_gradient_boosting_classifier": {"random_state": random_state},
    "hist_gradient_boosting_regressor": {"random_state": random_state},
}


# ----- Threshold tuning (post-hoc) -----
enable_threshold_tuning = True
threshold_scoring = (
    "f1_macro"  # e.g. "f1", "balanced_accuracy", "precision", custom scorer name
)
threshold_grid = 301  # int => # of splits in [0,1]; or a list like [0.2,0.3,0.4,0.5]

# ----- Sample-weight knobs -----
use_sample_weight = True                 # turn on/off weighting
positive_weight_factor = 2.0             # single factor (multiplies base neg/pos ratio)
# Optional: define a list to sweep in leaderboard; main.py uses the single value above
positive_weight_grid = None              # e.g., [1.0, 1.5, 2.0, 3.0, 4.0]

# Evaluation metrics
regression_metrics = [
    "r2",
    "neg_mean_squared_error",
    "neg_mean_absolute_error",
    "neg_root_mean_squared_error",
    "explained_variance",
]
show_metric_names = True
classification_metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]

# GridSearchCV scoring (used if not using search_type)
scoring_regression = "r2"
scoring_classification = "f1_macro"

# Tuning & performance
enable_tuning = True
n_jobs = 6
refit = "f1_macro"
verbose = 1  # verbosity for search

# Iterations & loops
max_iter_global = 5000  # applied to estimators if supported

# Output flags
save_model = True
model_file = "model.pkl"
plot_results = True  # whether to save a pred_vs_true scatter

### --- AUTO OVERRIDES ---
target = 'MCQ510D'
exclude_columns = ['INDFMPIR', 'MCQ160L', 'MCQ170L', 'MCQ510A', 'MCQ510B', 'MCQ510C', 'MCQ510E', 'MCQ510F', 'PAD790U', 'PAD810U', 'RIDEXMON', 'RIDSTATR', 'SDDSRVYR', 'SDMVPSU', 'SDMVSTRA', 'SEQN', 'WTDR2D', 'WTDRD1', 'WTDRD2', 'WTINT2YR', 'WTMEC2YR', 'WTPH2YR', 'WTPH2YR_x', 'WTPH2YR_y', 'WTSAF2YR', 'WTSAF4YR', 'WTSH2YR', 'cycle', 'target']
output_dir = 'artifacts'
model_type = 'classification'
model = 'logistic_regression'
