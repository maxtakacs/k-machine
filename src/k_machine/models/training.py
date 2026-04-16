from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 1) - 1)))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from k_machine.config import (
    BASELINE_FEATURES,
    BASELINE_TARGET,
    DEFAULT_MODEL_TYPE,
    DEFAULT_TRAINING_WINDOW,
    model_artifact_strategy,
    model_runtime_backend,
)
from k_machine.features.baseline import augment_baseline_features, recency_sample_weights
from k_machine.models.h2o_backend import (
    H2O_ARTIFACT_STRATEGY,
    H2O_MODEL_TYPE,
    H2O_RUNTIME_BACKEND,
    predict_h2o_model,
    save_h2o_mojo_model,
    train_h2o_automl_model,
)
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


DEFAULT_WALK_FORWARD_SPLITS = 4


class ModelStabilityError(ValueError):
    pass


def train_baseline_model(
    starts: pd.DataFrame,
    model_path: Path,
    metadata_path: Path,
    training_cutoff: pd.Timestamp,
    decay_constant_days: float = 90.0,
    prior_season_discount: float = 1.0,
    training_window: str = DEFAULT_TRAINING_WINDOW,
    model_type: str = DEFAULT_MODEL_TYPE,
) -> TrainingArtifacts:
    trained_model, metrics = train_feature_model(
        starts=starts,
        selected_features=BASELINE_FEATURES,
        training_cutoff=training_cutoff,
        decay_constant_days=decay_constant_days,
        prior_season_discount=prior_season_discount,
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
    runtime_backend: str | None = None,
    artifact_strategy: str | None = None,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_runtime_backend = runtime_backend or model_runtime_backend(model_type)
    resolved_artifact_strategy = artifact_strategy or model_artifact_strategy(model_type)
    if resolved_runtime_backend == H2O_RUNTIME_BACKEND and resolved_artifact_strategy == H2O_ARTIFACT_STRATEGY:
        save_h2o_mojo_model(model=model, model_path=model_path)
    else:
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
        "runtime_backend": resolved_runtime_backend,
        "artifact_strategy": resolved_artifact_strategy,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="ascii")


def available_model_types() -> list[str]:
    return [
        "hist_gradient_boosting_poisson",
        "extra_trees",
        "random_forest",
        "poisson_glm",
        H2O_MODEL_TYPE,
    ]


def build_model(model_type: str, overrides: dict[str, object] | None = None) -> tuple[object, str | None]:
    overrides = overrides or {}
    if model_type == H2O_MODEL_TYPE:
        return (
            {
                "model_type": model_type,
                "model_params": overrides,
            },
            None,
        )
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
    prior_season_discount: float = 1.0,
    training_window: str = DEFAULT_TRAINING_WINDOW,
    model_type: str = DEFAULT_MODEL_TYPE,
    model_params: dict[str, object] | None = None,
    test_fraction: float = 0.2,
    walk_forward_splits: int = DEFAULT_WALK_FORWARD_SPLITS,
) -> tuple[object, dict[str, float | str]]:
    evaluation = evaluate_feature_model(
        starts=starts,
        selected_features=selected_features,
        training_cutoff=training_cutoff,
        decay_constant_days=decay_constant_days,
        prior_season_discount=prior_season_discount,
        training_window=training_window,
        model_type=model_type,
        model_params=model_params,
        test_fraction=test_fraction,
        walk_forward_splits=walk_forward_splits,
    )
    return evaluation.model, evaluation.metrics


def _fit_weighted_model(
    *,
    model_type: str,
    model_params: dict[str, object] | None,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    sample_weights: np.ndarray,
) -> object:
    if model_type == H2O_MODEL_TYPE:
        training_frame = x_train.copy()
        training_frame[BASELINE_TARGET] = y_train.to_numpy()
        return train_h2o_automl_model(
            frame=training_frame,
            selected_features=list(x_train.columns),
            target_name=BASELINE_TARGET,
            sample_weights=sample_weights,
            model_params=model_params,
            project_name=f"k_machine_{model_type}_{len(training_frame)}",
        )
    model, sample_weight_key = build_model(model_type, overrides=model_params)
    fit_kwargs = {sample_weight_key: sample_weights} if sample_weight_key else {"sample_weight": sample_weights}
    try:
        if model_type == "poisson_glm":
            with warnings.catch_warnings():
                warnings.filterwarnings("error", category=RuntimeWarning)
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    model.fit(x_train, y_train, **fit_kwargs)
        else:
            model.fit(x_train, y_train, **fit_kwargs)
    except (FloatingPointError, RuntimeWarning) as exc:
        raise ModelStabilityError(
            f"Model type '{model_type}' became numerically unstable during fitting."
        ) from exc
    _validate_fitted_model(model=model, model_type=model_type)
    return model


def _validate_fitted_model(*, model: object, model_type: str) -> None:
    if model_type in {H2O_MODEL_TYPE, "hist_gradient_boosting_poisson", "extra_trees", "random_forest"}:
        return
    if model_type != "poisson_glm":
        return
    fitted_model = model.named_steps["model"] if isinstance(model, Pipeline) else model
    coefficients = np.asarray(getattr(fitted_model, "coef_", []), dtype=float)
    intercept = np.atleast_1d(np.asarray(getattr(fitted_model, "intercept_", []), dtype=float))
    if (coefficients.size and not np.isfinite(coefficients).all()) or (intercept.size and not np.isfinite(intercept).all()):
        raise ModelStabilityError(
            f"Model type '{model_type}' produced non-finite fitted parameters."
        )


def predict_with_model(
    *,
    model: object,
    model_type: str,
    features: pd.DataFrame,
) -> np.ndarray:
    try:
        if model_type == H2O_MODEL_TYPE:
            predictions = predict_h2o_model(model=model, features=features)
        elif model_type == "poisson_glm":
            with warnings.catch_warnings():
                warnings.filterwarnings("error", category=RuntimeWarning)
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    predictions = model.predict(features)
        else:
            predictions = model.predict(features)
    except (FloatingPointError, RuntimeWarning) as exc:
        raise ModelStabilityError(
            f"Model type '{model_type}' became numerically unstable during prediction."
        ) from exc
    predictions_array = np.asarray(predictions, dtype=float)
    if not np.isfinite(predictions_array).all():
        raise ModelStabilityError(
            f"Model type '{model_type}' produced non-finite predictions."
        )
    return np.clip(predictions_array, a_min=0.0, a_max=None)


def build_walk_forward_summary(
    *,
    frame: pd.DataFrame,
    selected_features: list[str],
    model_type: str,
    model_params: dict[str, object] | None = None,
    decay_constant_days: float = 90.0,
    prior_season_discount: float = 1.0,
    split_count: int = DEFAULT_WALK_FORWARD_SPLITS,
) -> dict[str, object]:
    if int(split_count) <= 1:
        return {
            "enabled": False,
            "split_count": 0,
            "mae": None,
            "rmse": None,
            "r2": None,
            "folds": [],
        }
    normalized_split_count = max(2, int(split_count))
    if len(frame) <= normalized_split_count:
        return {
            "enabled": False,
            "split_count": 0,
            "mae": None,
            "rmse": None,
            "r2": None,
            "folds": [],
        }

    splitter = TimeSeriesSplit(n_splits=normalized_split_count)
    folds: list[dict[str, object]] = []
    x_all = frame.loc[:, selected_features]
    y_all = frame[BASELINE_TARGET].reset_index(drop=True)
    dates = frame["game_date"].reset_index(drop=True)

    for fold_index, (train_idx, valid_idx) in enumerate(splitter.split(x_all), start=1):
        fold_dates = dates.iloc[train_idx]
        fold_cutoff = pd.Timestamp(fold_dates.max())
        sample_weights = recency_sample_weights(
            dates=fold_dates,
            cutoff_date=fold_cutoff,
            decay_constant_days=decay_constant_days,
            prior_season_discount=prior_season_discount,
        )
        model = _fit_weighted_model(
            model_type=model_type,
            model_params=model_params,
            x_train=x_all.iloc[train_idx],
            y_train=y_all.iloc[train_idx],
            sample_weights=sample_weights,
        )
        predictions = predict_with_model(
            model=model,
            model_type=model_type,
            features=x_all.iloc[valid_idx],
        )
        fold_truth = y_all.iloc[valid_idx]
        fold_r2 = float(r2_score(fold_truth, predictions)) if len(valid_idx) >= 2 else None
        folds.append(
            {
                "fold_index": fold_index,
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                "train_end_date": fold_cutoff.strftime("%Y-%m-%d"),
                "valid_start_date": pd.Timestamp(dates.iloc[valid_idx].min()).strftime("%Y-%m-%d"),
                "valid_end_date": pd.Timestamp(dates.iloc[valid_idx].max()).strftime("%Y-%m-%d"),
                "mae": float(mean_absolute_error(fold_truth, predictions)),
                "rmse": float(np.sqrt(mean_squared_error(fold_truth, predictions))),
                "r2": fold_r2,
            }
        )

    r2_values = [float(fold["r2"]) for fold in folds if fold["r2"] is not None]
    return {
        "enabled": True,
        "split_count": int(len(folds)),
        "mae": float(np.mean([float(fold["mae"]) for fold in folds])) if folds else None,
        "rmse": float(np.mean([float(fold["rmse"]) for fold in folds])) if folds else None,
        "r2": float(np.mean(r2_values)) if r2_values else None,
        "folds": folds,
    }


def evaluate_feature_model(
    *,
    starts: pd.DataFrame,
    selected_features: list[str],
    training_cutoff: pd.Timestamp,
    decay_constant_days: float = 90.0,
    prior_season_discount: float = 1.0,
    training_window: str = DEFAULT_TRAINING_WINDOW,
    model_type: str = DEFAULT_MODEL_TYPE,
    model_params: dict[str, object] | None = None,
    test_fraction: float = 0.2,
    walk_forward_splits: int = DEFAULT_WALK_FORWARD_SPLITS,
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
        prior_season_discount=prior_season_discount,
    )

    model = _fit_weighted_model(
        model_type=model_type,
        model_params=model_params,
        x_train=x_train,
        y_train=y_train,
        sample_weights=train_weights,
    )

    predictions = predict_with_model(
        model=model,
        model_type=model_type,
        features=x_test,
    )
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
    walk_forward = build_walk_forward_summary(
        frame=frame.reset_index(drop=True),
        selected_features=selected_features,
        model_type=model_type,
        model_params=model_params,
        decay_constant_days=decay_constant_days,
        prior_season_discount=prior_season_discount,
        split_count=walk_forward_splits,
    )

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
        "prior_season_discount": float(prior_season_discount),
        "source_max_date": frame["game_date"].max().strftime("%Y-%m-%d"),
        "feature_count": float(len(selected_features)),
        "test_fraction": float(test_fraction),
        "walk_forward": walk_forward,
        "ats": ats_metrics,
    }
    backend_summary = getattr(model, "_k_machine_h2o_summary", None)
    if backend_summary is not None:
        metrics["backend_summary"] = dict(backend_summary)
    full_weights = recency_sample_weights(
        dates=frame["game_date"],
        cutoff_date=training_cutoff,
        decay_constant_days=decay_constant_days,
        prior_season_discount=prior_season_discount,
    )
    final_model = _fit_weighted_model(
        model_type=model_type,
        model_params=model_params,
        x_train=frame.loc[:, selected_features],
        y_train=frame[BASELINE_TARGET],
        sample_weights=full_weights,
    )
    return EvaluationArtifacts(model=final_model, metrics=metrics, evaluation_frame=evaluation_frame.reset_index(drop=True))
