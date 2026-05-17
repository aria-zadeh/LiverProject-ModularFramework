# estimate_cost.py
import config

def sampler_space():
    if getattr(config, "sampler_params", None) is None:
        return 1
    # if you're using "hybrid_under_smote"
    u = len(config.sampler_params.get("under_sampling_strategy", []))
    o = len(config.sampler_params.get("over_sampling_strategy", []))
    k = len(config.sampler_params.get("smote_k_neighbors", []))
    return max(1, u*o*k)

def feature_space():
    if not getattr(config, "enable_feature_tuning", False):
        return 1
    if getattr(config, "feature_method", None) == "kbest":
        return len(getattr(config, "kbest_grid", [])) or 1
    if getattr(config, "feature_method", None) == "percentile":
        return len(getattr(config, "percentile_grid", [])) or 1
    return 1

def threshold_inner():
    return 5 if getattr(config, "enable_threshold_tuning", False) else 1

if config.search_type == "random":
    search_points = config.random_search_n_iter
else:
    # rough upper bound: product of lengths in the selected model grid
    grid = config.param_grids.get(config.model, {})
    from functools import reduce
    from operator import mul
    lens = [len(v) for v in grid.values() if isinstance(v, list)]
    search_points = max(1, reduce(mul, lens, 1))

cand = search_points * sampler_space() * feature_space()
total = cand * config.cv_folds * threshold_inner()

print(f"Model: {config.model}")
print(f"Search points: {search_points}")
print(f"Sampler space: {sampler_space()}  Feature space: {feature_space()}")
print(f"CV folds: {config.cv_folds}  Threshold inner folds: {threshold_inner()}")
print(f"Estimated total fits: {total:,}")
