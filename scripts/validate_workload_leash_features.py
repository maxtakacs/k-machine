from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from k_machine.config import (
    BASELINE_TARGET,
    OUTPUT_DIR,
    WORKLOAD_EFFICIENCY_FEATURES,
    WORKLOAD_LEASH_FEATURES,
    WORKLOAD_TRACK_FEATURES,
)
from k_machine.data.io import load_starter_table
from k_machine.features.baseline import augment_baseline_features
from k_machine.models.training import (
    _fit_weighted_model,
    predict_with_model,
    recency_sample_weights,
    resolve_training_window_start,
)
from k_machine.tuning.specs import load_spec, normalize_feature_selection


BASELINE_PACKAGE_NAME = "baseline_current_default"


@dataclass
class EvaluationResult:
    model: object
    metrics: dict[str, object]
    evaluation_frame: pd.DataFrame
    x_test: pd.DataFrame
    y_test: pd.Series


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate workload and manager-leash feature candidates for step 13."
    )
    parser.add_argument(
        "--spec-name",
        default="active",
        help="Saved spec that anchors the baseline feature set and training settings.",
    )
    parser.add_argument(
        "--output-path",
        default=str(OUTPUT_DIR / "workload_leash_feature_validation.json"),
        help="Where to write the JSON validation report.",
    )
    return parser.parse_args()


def _pitcher_tier_labels(series: pd.Series) -> pd.Series:
    valid = series.dropna()
    if valid.empty:
        return pd.Series(["unknown"] * len(series), index=series.index, dtype="object")
    lower = float(valid.quantile(0.25))
    upper = float(valid.quantile(0.75))

    def label(value: float | int | None) -> str:
        if pd.isna(value):
            return "unknown"
        if float(value) >= upper:
            return "ace"
        if float(value) >= lower:
            return "mid_tier"
        return "back_end"

    return series.map(label)


def _expected_outs_bucket(series: pd.Series) -> pd.Series:
    def label(value: float | int | None) -> str:
        if pd.isna(value):
            return "unknown"
        if float(value) >= 18.0:
            return "long_leash"
        if float(value) >= 15.0:
            return "neutral"
        return "short_leash"

    return series.map(label)


def _slice_summary(frame: pd.DataFrame, label_column: str, *, label_name: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for label, group in frame.groupby(label_column, dropna=False):
        rendered_label = "unknown" if pd.isna(label) else str(label)
        rows.append(
            {
                label_name: rendered_label,
                "rows": int(len(group)),
                "baseline_mae": float(group["baseline_abs_error"].mean()),
                "candidate_mae": float(group["candidate_abs_error"].mean()),
                "baseline_rmse": float(np.sqrt(np.mean(np.square(group["baseline_error"])))),
                "candidate_rmse": float(np.sqrt(np.mean(np.square(group["candidate_error"])))),
                "mae_improvement": float(group["baseline_abs_error"].mean() - group["candidate_abs_error"].mean()),
                "rmse_improvement": float(
                    np.sqrt(np.mean(np.square(group["baseline_error"])))
                    - np.sqrt(np.mean(np.square(group["candidate_error"])))
                ),
            }
        )
    return sorted(rows, key=lambda item: (-item["mae_improvement"], -item["rows"], str(item[label_name])))


def _evaluate_package(
    *,
    frame: pd.DataFrame,
    selected_features: list[str],
    training_cutoff: pd.Timestamp,
    decay_constant_days: float,
    training_window: str,
    model_type: str,
    model_params: dict[str, object],
    test_fraction: float,
) -> EvaluationResult:
    required_columns = ["game_date", BASELINE_TARGET] + selected_features
    missing = [column for column in required_columns if column not in frame.columns]
    if missing:
        raise KeyError(f"Training frame is missing required columns: {missing}")

    window_start = resolve_training_window_start(training_cutoff, training_window)
    scoped = frame[frame["game_date"] <= training_cutoff].copy()
    if window_start is not None:
        scoped = scoped[scoped["game_date"] >= window_start]
    scoped = scoped.sort_values("game_date")
    split_date = scoped["game_date"].quantile(1.0 - test_fraction)
    train_mask = scoped["game_date"] < split_date
    if train_mask.sum() == 0 or (~train_mask).sum() == 0:
        raise ValueError("Time split produced an empty train or test partition.")

    x_train = scoped.loc[train_mask, selected_features]
    y_train = scoped.loc[train_mask, BASELINE_TARGET]
    x_test = scoped.loc[~train_mask, selected_features]
    y_test = scoped.loc[~train_mask, BASELINE_TARGET]
    train_weights = recency_sample_weights(
        dates=scoped.loc[train_mask, "game_date"],
        cutoff_date=training_cutoff,
        decay_constant_days=decay_constant_days,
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
    evaluation_frame = scoped.loc[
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
        "feature_count": len(selected_features),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "test_rows": int(len(evaluation_frame)),
        "split_date": split_date.strftime("%Y-%m-%d"),
    }
    return EvaluationResult(
        model=model,
        metrics=metrics,
        evaluation_frame=evaluation_frame.reset_index(drop=True),
        x_test=x_test.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )


def main() -> None:
    args = parse_args()
    starts = load_starter_table()
    frame = augment_baseline_features(starts)
    cutoff_date = pd.to_datetime(starts["game_date"].max())
    reference_spec = load_spec(args.spec_name)
    base_features = normalize_feature_selection(
        [feature for feature in reference_spec["features"] if feature not in WORKLOAD_TRACK_FEATURES]
    )
    package_definitions = {
        BASELINE_PACKAGE_NAME: list(base_features),
        "workload_efficiency_only": normalize_feature_selection(base_features + WORKLOAD_EFFICIENCY_FEATURES),
        "leash_context_only": normalize_feature_selection(base_features + WORKLOAD_LEASH_FEATURES),
        "full_workload_track": normalize_feature_selection(base_features + WORKLOAD_TRACK_FEATURES),
    }

    results: dict[str, EvaluationResult] = {}
    leaderboard: list[dict[str, object]] = []
    for package_name, selected_features in package_definitions.items():
        result = _evaluate_package(
            frame=frame,
            selected_features=selected_features,
            training_cutoff=cutoff_date,
            decay_constant_days=float(reference_spec.get("decay_constant_days", 90.0)),
            training_window=str(reference_spec.get("training_window", "all_available")),
            model_type=str(reference_spec.get("model_type")),
            model_params=dict(reference_spec.get("model_params", {})),
            test_fraction=0.2,
        )
        results[package_name] = result
        leaderboard.append({"name": package_name, "features": selected_features, **result.metrics})

    leaderboard.sort(key=lambda item: (float(item["mae"]), float(item["rmse"])))

    baseline_frame = results[BASELINE_PACKAGE_NAME].evaluation_frame.rename(
        columns={"prediction": "baseline_prediction", "abs_error": "baseline_abs_error"}
    )
    context = frame.loc[
        :,
        [
            "game_pk",
            "pitcher",
            "pitcher_k_rate_last_10",
            "pitcher_workload_stress_last_3",
            "pitcher_expected_outs_last_5",
        ],
    ]
    baseline_frame = baseline_frame.merge(context, on=["game_pk", "pitcher"], how="left")
    baseline_frame["baseline_error"] = baseline_frame["baseline_prediction"] - baseline_frame["strikeouts"]
    baseline_frame["pitcher_skill_tier"] = _pitcher_tier_labels(baseline_frame["pitcher_k_rate_last_10"])
    baseline_frame["expected_outs_bucket"] = _expected_outs_bucket(
        baseline_frame["pitcher_expected_outs_last_5"]
    )

    slice_reports: dict[str, dict[str, object]] = {}
    for package_name, result in results.items():
        if package_name == BASELINE_PACKAGE_NAME:
            continue
        candidate_frame = result.evaluation_frame.loc[
            :,
            ["game_pk", "pitcher", "strikeouts", "prediction", "abs_error"],
        ].rename(columns={"prediction": "candidate_prediction", "abs_error": "candidate_abs_error"})
        comparison = baseline_frame.merge(candidate_frame, on=["game_pk", "pitcher", "strikeouts"], how="inner")
        comparison["candidate_error"] = comparison["candidate_prediction"] - comparison["strikeouts"]
        slice_reports[package_name] = {
            "overall": {
                "baseline_mae": float(comparison["baseline_abs_error"].mean()),
                "candidate_mae": float(comparison["candidate_abs_error"].mean()),
                "baseline_rmse": float(np.sqrt(np.mean(np.square(comparison["baseline_error"])))),
                "candidate_rmse": float(np.sqrt(np.mean(np.square(comparison["candidate_error"])))),
                "mae_improvement": float(
                    comparison["baseline_abs_error"].mean() - comparison["candidate_abs_error"].mean()
                ),
                "rmse_improvement": float(
                    np.sqrt(np.mean(np.square(comparison["baseline_error"])))
                    - np.sqrt(np.mean(np.square(comparison["candidate_error"])))
                ),
            },
            "by_pitcher_skill_tier": _slice_summary(
                comparison, "pitcher_skill_tier", label_name="pitcher_skill_tier"
            ),
            "by_expected_outs_bucket": _slice_summary(
                comparison, "expected_outs_bucket", label_name="expected_outs_bucket"
            ),
        }

    full_track = results["full_workload_track"]
    importance = permutation_importance(
        estimator=full_track.model,
        X=full_track.x_test,
        y=full_track.y_test,
        n_repeats=5,
        random_state=42,
        scoring="neg_mean_absolute_error",
    )
    feature_importance_rows = []
    for feature_name, mean_value, std_value in zip(
        package_definitions["full_workload_track"],
        importance.importances_mean,
        importance.importances_std,
    ):
        feature_importance_rows.append(
            {
                "feature": feature_name,
                "importance_mean": float(mean_value),
                "importance_std": float(std_value),
                "is_workload_feature": feature_name in WORKLOAD_TRACK_FEATURES,
            }
        )
    feature_importance_rows.sort(key=lambda item: item["importance_mean"], reverse=True)

    report = {
        "spec_name": str(reference_spec["name"]),
        "model_type": str(reference_spec["model_type"]),
        "model_params": dict(reference_spec.get("model_params", {})),
        "training_window": str(reference_spec.get("training_window", "all_available")),
        "decay_constant_days": float(reference_spec.get("decay_constant_days", 90.0)),
        "generated_at_cutoff": cutoff_date.strftime("%Y-%m-%d"),
        "package_leaderboard": leaderboard,
        "slice_reports": slice_reports,
        "full_workload_track_importance": {
            "top_features": feature_importance_rows[:20],
            "workload_features": [row for row in feature_importance_rows if row["is_workload_feature"]],
        },
        "best_package": leaderboard[0] if leaderboard else None,
    }

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="ascii")
    print(f"Saved workload validation report to {output_path}")
    if leaderboard:
        best = leaderboard[0]
        print(
            f"Best package: {best['name']} | MAE {best['mae']:.4f} | RMSE {best['rmse']:.4f} | R2 {best['r2']:.4f}"
        )


if __name__ == "__main__":
    main()
