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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit

from k_machine.config import BASELINE_TARGET, DEFAULT_MODEL_TYPE, DEFAULT_TRAINING_WINDOW
from k_machine.features.baseline import augment_baseline_features, recency_sample_weights
from k_machine.models.training import (
    _fit_weighted_model,
    ModelStabilityError,
    build_walk_forward_summary,
    predict_with_model,
    resolve_training_window_start,
)
from k_machine.odds.service import build_ats_metrics
from k_machine.tuning.specs import available_feature_names


@dataclass
class SearchArtifacts:
    best_model: object
    best_result: dict[str, object]
    leaderboard: list[dict[str, object]]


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


def hyperparameter_grid_for_model(model_type: str) -> list[dict[str, object]]:
    if model_type == "hist_gradient_boosting_poisson":
        return list(
            ParameterGrid(
                {
                    "learning_rate": [0.03, 0.05],
                    "max_depth": [3, 5, None],
                    "min_samples_leaf": [10, 20],
                    "max_iter": [250],
                    "l2_regularization": [0.0, 0.1],
                }
            )
        )
    if model_type == "extra_trees":
        return list(
            ParameterGrid(
                {
                    "n_estimators": [400],
                    "min_samples_leaf": [1, 4, 8],
                    "min_samples_split": [2, 6],
                    "max_depth": [None, 14],
                    "max_features": ["sqrt", 0.5],
                }
            )
        )
    if model_type == "random_forest":
        return list(
            ParameterGrid(
                {
                    "n_estimators": [400],
                    "min_samples_leaf": [1, 4, 8],
                    "min_samples_split": [2, 6],
                    "max_depth": [None, 12],
                    "max_features": ["sqrt", 0.5],
                }
            )
        )
    if model_type == "poisson_glm":
        return list(ParameterGrid({"alpha": [0.1, 0.5, 1.0, 2.0], "max_iter": [2000], "tol": [1e-4, 1e-5]}))
    if model_type == "h2o_automl":
        return list(
            ParameterGrid(
                {
                    "max_models": [1, 2],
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
