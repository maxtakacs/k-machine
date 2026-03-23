from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from itertools import islice

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 1) - 1)))

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit

from k_machine.config import BASELINE_TARGET, DEFAULT_MODEL_TYPE, DEFAULT_TRAINING_WINDOW, FEATURE_CATALOG
from k_machine.features.baseline import augment_baseline_features, recency_sample_weights
from k_machine.models.training import (
    _fit_weighted_model,
    ModelStabilityError,
    available_model_types,
    build_walk_forward_summary,
    predict_with_model,
    resolve_training_window_start,
)
from k_machine.odds.service import build_ats_metrics
from k_machine.tuning.specs import available_feature_names, default_model_params


@dataclass
class SearchArtifacts:
    best_model: object
    best_result: dict[str, object]
    leaderboard: list[dict[str, object]]
    feature_impact: list[dict[str, object]] | None = None
    feature_groups: list[dict[str, object]] | None = None
    screened_feature_subsets: list[dict[str, object]] | None = None
    search_mode: str = "standard"


def _prepare_search_frame(
    *,
    starts: pd.DataFrame,
    training_cutoff: pd.Timestamp,
    training_window: str,
    selected_features: list[str],
    test_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    frame = augment_baseline_features(starts)
    required_columns = ["game_date", "player_name", "batting_team", "home_start", BASELINE_TARGET] + selected_features
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise KeyError(f"Training frame is missing required columns: {missing}")

    training_start = resolve_training_window_start(training_cutoff, training_window)
    frame = frame[frame["game_date"] <= training_cutoff].copy()
    if training_start is not None:
        frame = frame[frame["game_date"] >= training_start]
    frame = frame.sort_values("game_date").reset_index(drop=True)
    if frame.empty:
        raise ValueError("No training rows remain at or before the requested cutoff date.")

    split_date = frame["game_date"].quantile(1.0 - test_fraction)
    train_frame = frame.loc[frame["game_date"] < split_date].copy()
    test_frame = frame.loc[frame["game_date"] >= split_date].copy()
    if train_frame.empty or test_frame.empty:
        raise ValueError("Time split produced an empty train or test partition.")
    return frame, test_frame, pd.Timestamp(split_date)


def _filled_feature_matrix(frame: pd.DataFrame, selected_features: list[str]) -> pd.DataFrame:
    matrix = frame.loc[:, selected_features].copy()
    numeric_medians = matrix.median(numeric_only=True)
    return matrix.fillna(numeric_medians).fillna(0.0)


def _quartile_delta(feature: pd.Series, target: pd.Series) -> float:
    valid = feature.notna() & target.notna()
    if valid.sum() < 100:
        return np.nan
    q1 = feature[valid].quantile(0.25)
    q3 = feature[valid].quantile(0.75)
    low = target[valid & (feature <= q1)].mean()
    high = target[valid & (feature >= q3)].mean()
    return float(high - low)


def _feature_group_map(selected_features: list[str]) -> dict[str, list[str]]:
    selected_set = set(selected_features)
    group_map: dict[str, list[str]] = {}
    for group_name, group_features in FEATURE_CATALOG.items():
        features = [feature_name for feature_name, _ in group_features if feature_name in selected_set]
        if features:
            group_map[str(group_name)] = features
    return group_map


def build_feature_impact_report(
    *,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    feature_pool: list[str],
    training_cutoff: pd.Timestamp,
    anchor_model_type: str,
    anchor_model_params: dict[str, object],
    decay_constant_days: float,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    x_train = _filled_feature_matrix(train_frame, feature_pool)
    y_train = train_frame[BASELINE_TARGET]
    y_test = test_frame[BASELINE_TARGET]
    group_map = _feature_group_map(feature_pool)

    mi_scores = mutual_info_regression(x_train, y_train, random_state=42)
    tree_model = ExtraTreesRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    tree_model.fit(x_train, y_train)

    sample_weights = recency_sample_weights(
        dates=train_frame["game_date"],
        cutoff_date=training_cutoff,
        decay_constant_days=decay_constant_days,
    )
    anchor_model = _fit_model(
        model_type=anchor_model_type,
        model_params=anchor_model_params,
        x_train=train_frame.loc[:, feature_pool],
        y_train=y_train,
        sample_weights=sample_weights,
    )
    baseline_predictions = predict_with_model(
        model=anchor_model,
        model_type=anchor_model_type,
        features=test_frame.loc[:, feature_pool],
    )
    baseline_holdout_mae = float(mean_absolute_error(y_test, baseline_predictions))
    baseline_holdout_rmse = float(np.sqrt(mean_squared_error(y_test, baseline_predictions)))
    permutation = permutation_importance(
        anchor_model,
        test_frame.loc[:, feature_pool],
        y_test,
        n_repeats=5,
        random_state=42,
        scoring="neg_mean_absolute_error",
    )

    rows: list[dict[str, object]] = []
    combined_frame = pd.concat(
        [
            train_frame.loc[:, feature_pool + [BASELINE_TARGET]],
            test_frame.loc[:, feature_pool + [BASELINE_TARGET]],
        ],
        ignore_index=True,
    )
    for index, feature_name in enumerate(feature_pool):
        feature_series = combined_frame[feature_name]
        spearman = feature_series.corr(combined_frame[BASELINE_TARGET], method="spearman")
        quartile_delta = _quartile_delta(feature_series, combined_frame[BASELINE_TARGET])
        single_feature_model = _fit_model(
            model_type=anchor_model_type,
            model_params=anchor_model_params,
            x_train=train_frame.loc[:, [feature_name]],
            y_train=y_train,
            sample_weights=sample_weights,
        )
        single_feature_predictions = predict_with_model(
            model=single_feature_model,
            model_type=anchor_model_type,
            features=test_frame.loc[:, [feature_name]],
        )
        single_feature_mae = float(mean_absolute_error(y_test, single_feature_predictions))
        rows.append(
            {
                "feature": feature_name,
                "group": next(
                    (group_name for group_name, features in group_map.items() if feature_name in features),
                    "Ungrouped",
                ),
                "missing_pct": float(feature_series.isna().mean() * 100.0),
                "spearman_r": float(spearman) if pd.notna(spearman) else np.nan,
                "quartile_delta_k": quartile_delta,
                "mutual_info": float(mi_scores[index]),
                "tree_importance": float(tree_model.feature_importances_[index]),
                "permutation_importance": float(permutation.importances_mean[index]),
                "permutation_importance_std": float(permutation.importances_std[index]),
                "single_feature_holdout_mae": single_feature_mae,
                "single_feature_mae_improvement": float(baseline_holdout_mae - single_feature_mae),
                "direction": (
                    "higher -> more strikeouts"
                    if pd.notna(spearman) and float(spearman) > 0.02
                    else "higher -> fewer strikeouts"
                    if pd.notna(spearman) and float(spearman) < -0.02
                    else "weak / neutral"
                ),
            }
        )

    feature_frame = pd.DataFrame(rows)
    feature_frame["abs_spearman_r"] = feature_frame["spearman_r"].abs()
    feature_frame["abs_quartile_delta_k"] = feature_frame["quartile_delta_k"].abs()
    for metric_name in [
        "mutual_info",
        "tree_importance",
        "permutation_importance",
        "single_feature_mae_improvement",
        "abs_spearman_r",
        "abs_quartile_delta_k",
    ]:
        feature_frame[f"rank__{metric_name}"] = feature_frame[metric_name].rank(
            method="average",
            ascending=False,
            na_option="bottom",
        )
    feature_frame["blended_rank"] = feature_frame[
        [
            "rank__mutual_info",
            "rank__tree_importance",
            "rank__permutation_importance",
            "rank__single_feature_mae_improvement",
            "rank__abs_spearman_r",
            "rank__abs_quartile_delta_k",
        ]
    ].mean(axis=1)
    feature_frame = feature_frame.sort_values(
        ["blended_rank", "permutation_importance", "single_feature_mae_improvement"],
        ascending=[True, False, False],
        na_position="last",
    ).reset_index(drop=True)

    feature_rows = [
        {key: (None if pd.isna(value) else value) for key, value in row.items()}
        for row in feature_frame.to_dict(orient="records")
    ]
    feature_rows.insert(
        0,
        {
            "feature": "__baseline__",
            "group": "meta",
            "baseline_holdout_mae": baseline_holdout_mae,
            "baseline_holdout_rmse": baseline_holdout_rmse,
        },
    )

    group_rows: list[dict[str, object]] = []
    for group_name, group_frame in feature_frame.groupby("group", dropna=False):
        group_rows.append(
            {
                "group": str(group_name),
                "feature_count": int(len(group_frame)),
                "avg_blended_rank": float(group_frame["blended_rank"].mean()),
                "avg_permutation_importance": float(group_frame["permutation_importance"].mean()),
                "avg_single_feature_mae_improvement": float(
                    group_frame["single_feature_mae_improvement"].mean()
                ),
                "top_features": list(group_frame.head(5)["feature"]),
            }
        )
    group_rows.sort(
        key=lambda item: (
            float(item["avg_blended_rank"]),
            -float(item["avg_permutation_importance"]),
        )
    )
    return feature_rows, group_rows


def rank_features(
    train_frame: pd.DataFrame,
    selected_features: list[str],
) -> dict[str, list[str]]:
    x_train = _filled_feature_matrix(train_frame, selected_features)
    y_train = train_frame[BASELINE_TARGET]

    mi_scores = mutual_info_regression(x_train, y_train, random_state=42)
    mi_ranking = [
        feature
        for feature, _ in sorted(
            zip(selected_features, mi_scores, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )
    ]

    tree_model = ExtraTreesRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    tree_model.fit(x_train, y_train)
    tree_ranking = [
        feature
        for feature, _ in sorted(
            zip(selected_features, tree_model.feature_importances_, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )
    ]
    return {
        "mutual_info": mi_ranking,
        "tree_importance": tree_ranking,
    }


def build_feature_subsets(
    selected_features: list[str],
    rankings: dict[str, list[str]],
    subset_sizes: list[int],
) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = [{"name": "all_features", "features": selected_features}]
    seen: set[tuple[str, ...]] = {tuple(selected_features)}
    for ranking_name, ranked_features in rankings.items():
        for subset_size in subset_sizes:
            capped_size = min(len(ranked_features), subset_size)
            if capped_size <= 0:
                continue
            subset = ranked_features[:capped_size]
            subset_key = tuple(subset)
            if subset_key in seen:
                continue
            candidates.append(
                {
                    "name": f"{ranking_name}_top_{capped_size}",
                    "features": subset,
                }
            )
            seen.add(subset_key)
    return candidates


def build_structured_feature_subsets(
    *,
    feature_pool: list[str],
    feature_impact: list[dict[str, object]],
    reference_features: list[str] | None = None,
    subset_sizes: list[int] | None = None,
) -> list[dict[str, object]]:
    subset_sizes = subset_sizes or [12, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    feature_rows = [row for row in feature_impact if str(row.get("feature")) != "__baseline__"]
    feature_frame = pd.DataFrame(feature_rows)
    group_map = _feature_group_map(feature_pool)

    candidates: list[dict[str, object]] = []
    seen: set[tuple[str, ...]] = set()

    def add_candidate(name: str, features: list[str]) -> None:
        cleaned = [feature for feature in features if feature in feature_pool]
        cleaned = list(dict.fromkeys(cleaned))
        if not cleaned:
            return
        feature_key = tuple(cleaned)
        if feature_key in seen:
            return
        candidates.append({"name": name, "features": cleaned})
        seen.add(feature_key)

    if reference_features:
        add_candidate("reference_spec", list(reference_features))
    add_candidate("all_features", list(feature_pool))

    for column_name, ascending in [
        ("blended_rank", True),
        ("permutation_importance", False),
        ("single_feature_mae_improvement", False),
        ("mutual_info", False),
        ("tree_importance", False),
    ]:
        ranked_features = feature_frame.sort_values(
            column_name,
            ascending=ascending,
            na_position="last",
        )["feature"].tolist()
        for subset_size in subset_sizes:
            add_candidate(
                f"{column_name}_top_{min(subset_size, len(ranked_features))}",
                ranked_features[:subset_size],
            )

    group_rows = (
        feature_frame.groupby("group", as_index=False)
        .agg(
            avg_blended_rank=("blended_rank", "mean"),
            avg_permutation_importance=("permutation_importance", "mean"),
        )
        .sort_values(["avg_blended_rank", "avg_permutation_importance"], ascending=[True, False])
    )
    ordered_groups = [str(value) for value in group_rows["group"].tolist() if value in group_map]
    cumulative_features: list[str] = []
    for group_name in ordered_groups:
        normalized_group_name = group_name.lower().replace(" ", "_")
        add_candidate(f"group_only__{normalized_group_name}", group_map[group_name])
        add_candidate(
            f"all_except_group__{normalized_group_name}",
            [feature for feature in feature_pool if feature not in group_map[group_name]],
        )
        cumulative_features.extend(group_map[group_name])
        add_candidate(f"cumulative_groups__{normalized_group_name}", list(cumulative_features))
    return candidates


def _screen_feature_subsets(
    *,
    train_frame: pd.DataFrame,
    feature_subsets: list[dict[str, object]],
    model_type: str,
    model_params: dict[str, object],
    decay_constant_days: float,
    cv_splits: int,
    top_k: int,
) -> list[dict[str, object]]:
    screening_rows: list[dict[str, object]] = []
    for feature_subset in feature_subsets:
        features = list(feature_subset["features"])
        try:
            cv_mae = _cv_mae(
                train_frame=train_frame,
                features=features,
                model_type=model_type,
                model_params=model_params,
                decay_constant_days=decay_constant_days,
                cv_splits=cv_splits,
            )
        except ModelStabilityError:
            continue
        screening_rows.append(
            {
                "name": str(feature_subset["name"]),
                "features": features,
                "feature_count": int(len(features)),
                "cv_mae": float(cv_mae),
            }
        )
    screening_rows.sort(key=lambda item: (float(item["cv_mae"]), int(item["feature_count"])))
    return screening_rows[: max(1, top_k)]


def hyperparameter_grid_for_model(model_type: str) -> list[dict[str, object]]:
    if model_type == "hist_gradient_boosting_poisson":
        return list(
            ParameterGrid(
                {
                    "learning_rate": [0.03, 0.05],
                    "max_depth": [3, 5],
                    "min_samples_leaf": [10, 20],
                    "max_iter": [250],
                    "l2_regularization": [0.0],
                }
            )
        )
    if model_type == "extra_trees":
        return list(
            ParameterGrid(
                {
                    "n_estimators": [400],
                    "min_samples_leaf": [1, 4, 8],
                    "min_samples_split": [2],
                    "max_depth": [None, 14],
                    "max_features": ["sqrt"],
                }
            )
        )
    if model_type == "random_forest":
        return list(
            ParameterGrid(
                {
                    "n_estimators": [400],
                    "min_samples_leaf": [1, 4, 8],
                    "min_samples_split": [2],
                    "max_depth": [None, 12],
                    "max_features": ["sqrt"],
                }
            )
        )
    if model_type == "poisson_glm":
        return list(ParameterGrid({"alpha": [0.1, 0.5, 1.0], "max_iter": [2000], "tol": [1e-4]}))
    if model_type == "h2o_automl":
        return list(
            ParameterGrid(
                {
                    "max_models": [1],
                    "max_runtime_secs": [120],
                    "seed": [42],
                    "distribution": ["poisson"],
                    "sort_metric": ["MAE"],
                    "stopping_metric": ["MAE"],
                    "include_algos": [
                        "GBM",
                        "GLM, GBM",
                    ],
                }
            )
        )
    raise ValueError(f"Unknown model type '{model_type}'.")


def _fit_model(
    *,
    model_type: str,
    model_params: dict[str, object],
    x_train: pd.DataFrame,
    y_train: pd.Series,
    sample_weights: np.ndarray,
) -> object:
    return _fit_weighted_model(
        model_type=model_type,
        model_params=model_params,
        x_train=x_train,
        y_train=y_train,
        sample_weights=sample_weights,
    )


def _cv_mae(
    *,
    train_frame: pd.DataFrame,
    features: list[str],
    model_type: str,
    model_params: dict[str, object],
    decay_constant_days: float,
    cv_splits: int,
) -> float:
    splitter = TimeSeriesSplit(n_splits=cv_splits)
    x_train = train_frame.loc[:, features]
    y_train = train_frame[BASELINE_TARGET]
    dates = train_frame["game_date"].reset_index(drop=True)

    fold_maes: list[float] = []
    for train_idx, valid_idx in splitter.split(x_train):
        fold_x_train = x_train.iloc[train_idx]
        fold_y_train = y_train.iloc[train_idx]
        fold_x_valid = x_train.iloc[valid_idx]
        fold_y_valid = y_train.iloc[valid_idx]
        fold_cutoff = pd.Timestamp(dates.iloc[train_idx].max())
        sample_weights = recency_sample_weights(
            dates=dates.iloc[train_idx],
            cutoff_date=fold_cutoff,
            decay_constant_days=decay_constant_days,
        )
        model = _fit_model(
            model_type=model_type,
            model_params=model_params,
            x_train=fold_x_train,
            y_train=fold_y_train,
            sample_weights=sample_weights,
        )
        predictions = predict_with_model(
            model=model,
            model_type=model_type,
            features=fold_x_valid,
        )
        fold_maes.append(float(mean_absolute_error(fold_y_valid, predictions)))
    return float(np.mean(fold_maes))


def run_model_search(
    *,
    starts: pd.DataFrame,
    training_cutoff: pd.Timestamp,
    training_window: str = DEFAULT_TRAINING_WINDOW,
    model_types: list[str] | None = None,
    selected_features: list[str] | None = None,
    subset_sizes: list[int] | None = None,
    decay_constant_days: float | list[float] = 90.0,
    test_fraction: float = 0.2,
    cv_splits: int = 4,
    max_feature_subsets: int | None = None,
) -> SearchArtifacts:
    feature_pool = selected_features or sorted(available_feature_names())
    subset_sizes = subset_sizes or [12, 20, 30]
    model_types = model_types or [DEFAULT_MODEL_TYPE]

    full_frame, test_frame, split_date = _prepare_search_frame(
        starts=starts,
        training_cutoff=training_cutoff,
        training_window=training_window,
        selected_features=feature_pool,
        test_fraction=test_fraction,
    )
    train_frame = full_frame.loc[full_frame["game_date"] < split_date].copy()

    rankings = rank_features(train_frame, feature_pool)
    feature_subsets = build_feature_subsets(feature_pool, rankings, subset_sizes)
    if max_feature_subsets is not None:
        feature_subsets = list(islice(feature_subsets, max_feature_subsets))

    if isinstance(decay_constant_days, list):
        decay_candidates = [float(value) for value in decay_constant_days]
    else:
        decay_candidates = [float(decay_constant_days)]

    leaderboard: list[dict[str, object]] = []
    skipped_unstable_candidates = 0
    for model_type in model_types:
        for feature_subset in feature_subsets:
            features = list(feature_subset["features"])
            for decay_days in decay_candidates:
                for model_params in hyperparameter_grid_for_model(model_type):
                    try:
                        cv_mae = _cv_mae(
                            train_frame=train_frame,
                            features=features,
                            model_type=model_type,
                            model_params=model_params,
                            decay_constant_days=decay_days,
                            cv_splits=cv_splits,
                        )
                        walk_forward = build_walk_forward_summary(
                            frame=full_frame.reset_index(drop=True),
                            selected_features=features,
                            model_type=model_type,
                            model_params=model_params,
                            decay_constant_days=decay_days,
                            split_count=cv_splits,
                        )
                        sample_weights = recency_sample_weights(
                            dates=train_frame["game_date"],
                            cutoff_date=training_cutoff,
                            decay_constant_days=decay_days,
                        )
                        trained_model = _fit_model(
                            model_type=model_type,
                            model_params=model_params,
                            x_train=train_frame.loc[:, features],
                            y_train=train_frame[BASELINE_TARGET],
                            sample_weights=sample_weights,
                        )
                        predictions = predict_with_model(
                            model=trained_model,
                            model_type=model_type,
                            features=test_frame.loc[:, features],
                        )
                    except ModelStabilityError:
                        skipped_unstable_candidates += 1
                        continue

                    leaderboard.append(
                        {
                            "model_type": model_type,
                            "model_params": model_params,
                            "feature_subset_name": feature_subset["name"],
                            "features": features,
                            "feature_count": len(features),
                            "cv_mae": cv_mae,
                            "walk_forward": walk_forward,
                            "walk_forward_mae": walk_forward.get("mae"),
                            "walk_forward_rmse": walk_forward.get("rmse"),
                            "walk_forward_r2": walk_forward.get("r2"),
                            "holdout_mae": float(mean_absolute_error(test_frame[BASELINE_TARGET], predictions)),
                            "holdout_rmse": float(
                                np.sqrt(mean_squared_error(test_frame[BASELINE_TARGET], predictions))
                            ),
                            "holdout_r2": float(r2_score(test_frame[BASELINE_TARGET], predictions)),
                            "split_date": split_date.strftime("%Y-%m-%d"),
                            "train_rows": int(len(train_frame)),
                            "test_rows": int(len(test_frame)),
                            "training_cutoff": training_cutoff.strftime("%Y-%m-%d"),
                            "training_window": training_window,
                            "decay_constant_days": decay_days,
                            "ats": build_ats_metrics(
                                evaluation_rows=test_frame.loc[
                                    :,
                                    ["game_date", "player_name", "batting_team", "home_start", BASELINE_TARGET],
                                ].rename(columns={BASELINE_TARGET: "strikeouts"}),
                                predictions=predictions,
                            ),
                        }
                    )

    if not leaderboard:
        if skipped_unstable_candidates:
            raise ValueError(
                "No stable search candidates were evaluated. "
                f"Skipped {skipped_unstable_candidates} numerically unstable candidate fits."
            )
        raise ValueError("No search candidates were evaluated.")

    leaderboard.sort(
        key=lambda item: (
            float(item["walk_forward_mae"]) if item.get("walk_forward_mae") is not None else float("inf"),
            float(item["holdout_mae"]),
            float(item["cv_mae"]),
        )
    )
    best_result = leaderboard[0]
    best_decay_days = float(best_result.get("decay_constant_days", 90.0))
    best_model = _fit_model(
        model_type=str(best_result["model_type"]),
        model_params=dict(best_result["model_params"]),
        x_train=full_frame.loc[:, list(best_result["features"])],
        y_train=full_frame[BASELINE_TARGET],
        sample_weights=recency_sample_weights(
            dates=full_frame["game_date"],
            cutoff_date=training_cutoff,
            decay_constant_days=best_decay_days,
        ),
    )
    return SearchArtifacts(best_model=best_model, best_result=best_result, leaderboard=leaderboard)


def run_extensive_model_search(
    *,
    starts: pd.DataFrame,
    training_cutoff: pd.Timestamp,
    training_window: str = DEFAULT_TRAINING_WINDOW,
    model_types: list[str] | None = None,
    selected_features: list[str] | None = None,
    subset_sizes: list[int] | None = None,
    decay_constant_days: float | list[float] = 90.0,
    test_fraction: float = 0.2,
    cv_splits: int = 4,
    feature_screen_top_k: int = 12,
    reference_features: list[str] | None = None,
    anchor_model_type: str | None = None,
    anchor_model_params: dict[str, object] | None = None,
    feature_impact: list[dict[str, object]] | None = None,
    feature_groups: list[dict[str, object]] | None = None,
    screened_feature_subsets: list[dict[str, object]] | None = None,
    candidate_subset_cap: int | None = None,
    walk_forward_finalists: int = 12,
) -> SearchArtifacts:
    feature_pool = list(dict.fromkeys(selected_features or sorted(available_feature_names())))
    subset_sizes = subset_sizes or [12, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    model_types = model_types or available_model_types()

    full_frame, test_frame, split_date = _prepare_search_frame(
        starts=starts,
        training_cutoff=training_cutoff,
        training_window=training_window,
        selected_features=feature_pool,
        test_fraction=test_fraction,
    )
    train_frame = full_frame.loc[full_frame["game_date"] < split_date].copy()

    decay_candidates = (
        [float(value) for value in decay_constant_days]
        if isinstance(decay_constant_days, list)
        else [float(decay_constant_days)]
    )
    screening_decay = decay_candidates[0]
    resolved_anchor_model_type = str(anchor_model_type or DEFAULT_MODEL_TYPE)
    resolved_anchor_model_params = dict(anchor_model_params or default_model_params(resolved_anchor_model_type))

    if feature_impact is None or feature_groups is None:
        feature_impact, feature_groups = build_feature_impact_report(
            train_frame=train_frame,
            test_frame=test_frame,
            feature_pool=feature_pool,
            training_cutoff=training_cutoff,
            anchor_model_type=resolved_anchor_model_type,
            anchor_model_params=resolved_anchor_model_params,
            decay_constant_days=screening_decay,
        )
    if screened_feature_subsets is None:
        candidate_subsets = build_structured_feature_subsets(
            feature_pool=feature_pool,
            feature_impact=feature_impact,
            reference_features=reference_features,
            subset_sizes=subset_sizes,
        )
        if candidate_subset_cap is not None:
            candidate_subsets = candidate_subsets[: max(1, candidate_subset_cap)]
        screened_feature_subsets = _screen_feature_subsets(
            train_frame=train_frame,
            feature_subsets=candidate_subsets,
            model_type=resolved_anchor_model_type,
            model_params=resolved_anchor_model_params,
            decay_constant_days=screening_decay,
            cv_splits=cv_splits,
            top_k=feature_screen_top_k,
        )
    final_subsets = [
        {"name": str(row["name"]), "features": list(row["features"])}
        for row in screened_feature_subsets
    ]
    if not final_subsets:
        raise ValueError("No feature subsets survived the screening stage.")

    leaderboard: list[dict[str, object]] = []
    skipped_unstable_candidates = 0
    for model_type in model_types:
        normalized_model_type = str(model_type)
        model_param_grid = hyperparameter_grid_for_model(normalized_model_type)
        model_decay_candidates = list(decay_candidates)
        model_subsets = list(final_subsets)
        if normalized_model_type == "h2o_automl":
            model_param_grid = model_param_grid[:1]
            model_decay_candidates = [screening_decay]
            model_subsets = model_subsets[: min(2, len(model_subsets))]
        for feature_subset in model_subsets:
            features = list(feature_subset["features"])
            for decay_days in model_decay_candidates:
                for model_params in model_param_grid:
                    try:
                        cv_mae = _cv_mae(
                            train_frame=train_frame,
                            features=features,
                            model_type=normalized_model_type,
                            model_params=model_params,
                            decay_constant_days=decay_days,
                            cv_splits=cv_splits,
                        )
                        sample_weights = recency_sample_weights(
                            dates=train_frame["game_date"],
                            cutoff_date=training_cutoff,
                            decay_constant_days=decay_days,
                        )
                        trained_model = _fit_model(
                            model_type=normalized_model_type,
                            model_params=model_params,
                            x_train=train_frame.loc[:, features],
                            y_train=train_frame[BASELINE_TARGET],
                            sample_weights=sample_weights,
                        )
                        predictions = predict_with_model(
                            model=trained_model,
                            model_type=normalized_model_type,
                            features=test_frame.loc[:, features],
                        )
                    except ModelStabilityError:
                        skipped_unstable_candidates += 1
                        continue

                    leaderboard.append(
                        {
                            "model_type": normalized_model_type,
                            "model_params": model_params,
                            "feature_subset_name": feature_subset["name"],
                            "features": features,
                            "feature_count": len(features),
                            "cv_mae": cv_mae,
                            "walk_forward": None,
                            "walk_forward_mae": None,
                            "walk_forward_rmse": None,
                            "walk_forward_r2": None,
                            "holdout_mae": float(mean_absolute_error(test_frame[BASELINE_TARGET], predictions)),
                            "holdout_rmse": float(
                                np.sqrt(mean_squared_error(test_frame[BASELINE_TARGET], predictions))
                            ),
                            "holdout_r2": float(r2_score(test_frame[BASELINE_TARGET], predictions)),
                            "split_date": split_date.strftime("%Y-%m-%d"),
                            "train_rows": int(len(train_frame)),
                            "test_rows": int(len(test_frame)),
                            "training_cutoff": training_cutoff.strftime("%Y-%m-%d"),
                            "training_window": training_window,
                            "decay_constant_days": decay_days,
                            "ats": build_ats_metrics(
                                evaluation_rows=test_frame.loc[
                                    :,
                                    ["game_date", "player_name", "batting_team", "home_start", BASELINE_TARGET],
                                ].rename(columns={BASELINE_TARGET: "strikeouts"}),
                                predictions=predictions,
                            ),
                        }
                    )

    if not leaderboard:
        if skipped_unstable_candidates:
            raise ValueError(
                "No stable extensive-search candidates were evaluated. "
                f"Skipped {skipped_unstable_candidates} numerically unstable candidate fits."
            )
        raise ValueError("No extensive-search candidates were evaluated.")

    leaderboard.sort(
        key=lambda item: (
            float(item["holdout_mae"]),
            float(item["cv_mae"]),
            int(item["feature_count"]),
        )
    )
    finalist_count = max(1, min(int(walk_forward_finalists), len(leaderboard)))
    for finalist in leaderboard[:finalist_count]:
        walk_forward = build_walk_forward_summary(
            frame=full_frame.reset_index(drop=True),
            selected_features=list(finalist["features"]),
            model_type=str(finalist["model_type"]),
            model_params=dict(finalist["model_params"]),
            decay_constant_days=float(finalist.get("decay_constant_days", screening_decay)),
            split_count=cv_splits,
        )
        finalist["walk_forward"] = walk_forward
        finalist["walk_forward_mae"] = walk_forward.get("mae")
        finalist["walk_forward_rmse"] = walk_forward.get("rmse")
        finalist["walk_forward_r2"] = walk_forward.get("r2")

    leaderboard.sort(
        key=lambda item: (
            float(item["walk_forward_mae"]) if item.get("walk_forward_mae") is not None else float("inf"),
            float(item["holdout_mae"]),
            float(item["cv_mae"]),
        )
    )
    best_result = leaderboard[0]
    best_decay_days = float(best_result.get("decay_constant_days", screening_decay))
    best_model = _fit_model(
        model_type=str(best_result["model_type"]),
        model_params=dict(best_result["model_params"]),
        x_train=full_frame.loc[:, list(best_result["features"])],
        y_train=full_frame[BASELINE_TARGET],
        sample_weights=recency_sample_weights(
            dates=full_frame["game_date"],
            cutoff_date=training_cutoff,
            decay_constant_days=best_decay_days,
        ),
    )
    return SearchArtifacts(
        best_model=best_model,
        best_result=best_result,
        leaderboard=leaderboard,
        feature_impact=feature_impact,
        feature_groups=feature_groups,
        screened_feature_subsets=screened_feature_subsets,
        search_mode="extensive",
    )
