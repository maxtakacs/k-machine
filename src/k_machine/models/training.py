from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from k_machine.config import (
    BASELINE_FEATURES,
    BASELINE_TARGET,
    DEFAULT_MODEL_TYPE,
    DEFAULT_TRAINING_WINDOW,
)
from k_machine.features.baseline import augment_baseline_features, recency_sample_weights
from k_machine.odds.service import build_ats_metrics


@dataclass
class TrainingArtifacts:
    model_path: Path
    metadata_path: Path
    metrics: dict[str, float | str]


@dataclass
class EvaluationArtifacts:
    model: object
    metrics: dict[str, float | str]
    evaluation_frame: pd.DataFrame


def train_baseline_model(
    starts: pd.DataFrame,
    model_path: Path,
    metadata_path: Path,
    training_cutoff: pd.Timestamp,
    decay_constant_days: float = 90.0,
    training_window: str = DEFAULT_TRAINING_WINDOW,
    model_type: str = DEFAULT_MODEL_TYPE,
) -> TrainingArtifacts:
    trained_model, metrics = train_feature_model(
        starts=starts,
        selected_features=BASELINE_FEATURES,
        training_cutoff=training_cutoff,
        decay_constant_days=decay_constant_days,
        training_window=training_window,
        model_type=model_type,
        test_fraction=0.2,
    )
    save_trained_model(
        model=trained_model,
        selected_features=BASELINE_FEATURES,
        training_window=training_window,
        model_type=model_type,
        metrics=metrics,
        model_path=model_path,
        metadata_path=metadata_path,
    )

    return TrainingArtifacts(model_path=model_path, metadata_path=metadata_path, metrics=metrics)


def save_trained_model(
    *,
    model: object,
    selected_features: list[str],
    training_window: str = DEFAULT_TRAINING_WINDOW,
    model_type: str = DEFAULT_MODEL_TYPE,
    spec_name: str | None = None,
    model_params: dict[str, object] | None = None,
    metrics: dict[str, float | str],
    model_path: Path,
    metadata_path: Path,
) -> None:

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metadata = {
        "model_name": model_path.stem,
        "spec_name": spec_name,
        "model_type": model_type,
        "model_params": model_params or {},
        "target": BASELINE_TARGET,
        "features": selected_features,
        "training_window": training_window,
        "metrics": metrics,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="ascii")


def available_model_types() -> list[str]:
    return [
        "hist_gradient_boosting_poisson",
        "extra_trees",
        "random_forest",
        "poisson_glm",
    ]


def build_model(model_type: str, overrides: dict[str, object] | None = None) -> tuple[object, str | None]:
    overrides = overrides or {}
    if model_type == "hist_gradient_boosting_poisson":
        params = {
            "loss": "poisson",
            "learning_rate": 0.05,
            "max_depth": 5,
            "max_iter": 300,
            "min_samples_leaf": 20,
            "l2_regularization": 0.0,
            "random_state": 42,
        }
        params.update(overrides)
        return (
            HistGradientBoostingRegressor(**params),
            None,
        )
    if model_type == "extra_trees":
        params = {
            "n_estimators": 500,
            "min_samples_leaf": 4,
            "min_samples_split": 2,
            "max_depth": None,
            "max_features": "sqrt",
            "random_state": 42,
            "n_jobs": -1,
        }
        params.update(overrides)
        return (
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        ExtraTreesRegressor(**params),
                    ),
                ]
            ),
            "model__sample_weight",
        )
    if model_type == "random_forest":
        params = {
            "n_estimators": 500,
            "min_samples_leaf": 4,
            "min_samples_split": 2,
            "max_depth": None,
            "max_features": "sqrt",
            "random_state": 42,
            "n_jobs": -1,
        }
        params.update(overrides)
        return (
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        RandomForestRegressor(**params),
                    ),
                ]
            ),
            "model__sample_weight",
        )
    if model_type == "poisson_glm":
        params = {
            "alpha": 0.5,
            "max_iter": 2000,
            "tol": 1e-4,
        }
        params.update(overrides)
        return (
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        PoissonRegressor(**params),
                    ),
                ]
            ),
            "model__sample_weight",
        )
    raise ValueError(f"Unknown model type '{model_type}'.")


def resolve_training_window_start(
    training_cutoff: pd.Timestamp,
    training_window: str,
) -> pd.Timestamp | None:
    normalized_cutoff = pd.to_datetime(training_cutoff).normalize()
    if training_window == "all_available":
        return None
    if training_window == "this_season":
        return normalized_cutoff.replace(month=1, day=1)
    if training_window == "last_2_months":
        return normalized_cutoff - pd.DateOffset(months=2)
    if training_window == "last_6_months":
        return normalized_cutoff - pd.DateOffset(months=6)
    if training_window == "last_1_year":
        return normalized_cutoff - pd.DateOffset(years=1)
    if training_window == "last_2_years":
        return normalized_cutoff - pd.DateOffset(years=2)
    raise ValueError(f"Unknown training window '{training_window}'.")


def train_feature_model(
    *,
    starts: pd.DataFrame,
    selected_features: list[str],
    training_cutoff: pd.Timestamp,
    decay_constant_days: float = 90.0,
    training_window: str = DEFAULT_TRAINING_WINDOW,
    model_type: str = DEFAULT_MODEL_TYPE,
    model_params: dict[str, object] | None = None,
    test_fraction: float = 0.2,
) -> tuple[object, dict[str, float | str]]:
    evaluation = evaluate_feature_model(
        starts=starts,
        selected_features=selected_features,
        training_cutoff=training_cutoff,
        decay_constant_days=decay_constant_days,
        training_window=training_window,
        model_type=model_type,
        model_params=model_params,
        test_fraction=test_fraction,
    )
    return evaluation.model, evaluation.metrics


def evaluate_feature_model(
    *,
    starts: pd.DataFrame,
    selected_features: list[str],
    training_cutoff: pd.Timestamp,
    decay_constant_days: float = 90.0,
    training_window: str = DEFAULT_TRAINING_WINDOW,
    model_type: str = DEFAULT_MODEL_TYPE,
    model_params: dict[str, object] | None = None,
    test_fraction: float = 0.2,
) -> EvaluationArtifacts:
    frame = augment_baseline_features(starts)
    required_columns = ["game_date", BASELINE_TARGET] + selected_features
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise KeyError(f"Training frame is missing required columns: {missing}")

    frame = frame.copy()
    training_start = resolve_training_window_start(training_cutoff, training_window)
    frame = frame[frame["game_date"] <= training_cutoff]
    if training_start is not None:
        frame = frame[frame["game_date"] >= training_start]
    frame = frame.sort_values("game_date")
    if frame.empty:
        raise ValueError("No training rows remain at or before the requested cutoff date.")

    split_date = frame["game_date"].quantile(1.0 - test_fraction)
    train_mask = frame["game_date"] < split_date
    if train_mask.sum() == 0 or (~train_mask).sum() == 0:
        raise ValueError("Time split produced an empty train or test partition.")

    x_train = frame.loc[train_mask, selected_features]
    y_train = frame.loc[train_mask, BASELINE_TARGET]
    x_test = frame.loc[~train_mask, selected_features]
    y_test = frame.loc[~train_mask, BASELINE_TARGET]
    train_weights = recency_sample_weights(
        dates=frame.loc[train_mask, "game_date"],
        cutoff_date=training_cutoff,
        decay_constant_days=decay_constant_days,
    )

    model, sample_weight_key = build_model(model_type, overrides=model_params)
    fit_kwargs = {sample_weight_key: train_weights} if sample_weight_key else {"sample_weight": train_weights}
    model.fit(x_train, y_train, **fit_kwargs)

    predictions = np.clip(model.predict(x_test), a_min=0.0, a_max=None)
    ats_metrics = build_ats_metrics(
        evaluation_rows=frame.loc[
            ~train_mask,
            ["game_date", "player_name", "batting_team", "home_start", BASELINE_TARGET],
        ].rename(columns={BASELINE_TARGET: "strikeouts"}),
        predictions=predictions,
    )
    evaluation_frame = frame.loc[
        ~train_mask,
        [
            "game_date",
            "game_pk",
            "player_name",
            "pitcher",
            "pitcher_team",
            "batting_team",
            "p_throws",
            "home_start",
            "month",
            BASELINE_TARGET,
        ],
    ].copy()
    evaluation_frame["prediction"] = predictions
    evaluation_frame["abs_error"] = (evaluation_frame["prediction"] - evaluation_frame[BASELINE_TARGET]).abs()

    metrics = {
        "model_type": model_type,
        "model_params": (model_params or {}),
        "training_cutoff": training_cutoff.strftime("%Y-%m-%d"),
        "training_window": training_window,
        "training_start_date": (
            training_start.strftime("%Y-%m-%d") if training_start is not None else frame["game_date"].min().strftime("%Y-%m-%d")
        ),
        "split_date": split_date.strftime("%Y-%m-%d"),
        "train_rows": float(len(x_train)),
        "test_rows": float(len(x_test)),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "baseline_mae": float(mean_absolute_error(y_test, np.repeat(y_train.mean(), len(y_test)))),
        "decay_constant_days": float(decay_constant_days),
        "source_max_date": frame["game_date"].max().strftime("%Y-%m-%d"),
        "feature_count": float(len(selected_features)),
        "test_fraction": float(test_fraction),
        "ats": ats_metrics,
    }
    return EvaluationArtifacts(model=model, metrics=metrics, evaluation_frame=evaluation_frame.reset_index(drop=True))
