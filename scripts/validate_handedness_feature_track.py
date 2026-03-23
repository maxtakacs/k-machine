from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from k_machine.config import (
    BASELINE_TARGET,
    HANDEDNESS_MATCHUP_FEATURES,
    HANDEDNESS_TRACK_FEATURES,
    LINEUP_COMPOSITION_FEATURES,
    OUTPUT_DIR,
    PITCHER_HANDEDNESS_SPLIT_FEATURES,
    model_artifact_paths,
)
from k_machine.data.io import load_starter_table
from k_machine.features.baseline import augment_baseline_features
from k_machine.models.training import (
    _fit_weighted_model,
    available_model_types,
    predict_with_model,
    recency_sample_weights,
    resolve_training_window_start,
)
from k_machine.tuning.specs import default_model_params, load_spec, normalize_feature_selection


BASELINE_PACKAGE_NAME = "baseline_current_default"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the step-8A handedness and lineup-composition feature track."
    )
    parser.add_argument(
        "--spec-name",
        default="active",
        help="Saved spec that anchors the baseline feature set and training settings.",
    )
    parser.add_argument(
        "--output-path",
        default=str(OUTPUT_DIR / "handedness_feature_validation.json"),
        help="Where to write the JSON validation report.",
    )
    return parser.parse_args()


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
) -> tuple[dict[str, object], pd.DataFrame]:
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
    return metrics, evaluation_frame.reset_index(drop=True)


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


def _lineup_handedness_bucket(lefty_share: float | int | None) -> str:
    if pd.isna(lefty_share):
        return "unknown"
    if float(lefty_share) >= 0.56:
        return "lefty_heavy"
    if float(lefty_share) <= 0.44:
        return "righty_heavy"
    return "balanced"


def _comparison_model_params(model_type: str, reference_spec: dict) -> dict[str, object]:
    if model_type == str(reference_spec.get("model_type")):
        return dict(reference_spec.get("model_params", {}))
    if model_type == "h2o_automl":
        try:
            return dict(load_spec("h2o-automl-initial").get("model_params", {}))
        except FileNotFoundError:
            return dict(default_model_params(model_type))
    _, metadata_path = model_artifact_paths(model_type)
    if metadata_path.exists():
        payload = json.loads(metadata_path.read_text(encoding="ascii"))
        return dict(payload.get("model_params") or {})
    return dict(default_model_params(model_type))


def main() -> None:
    args = parse_args()
    starts = load_starter_table()
    frame = augment_baseline_features(starts)
    cutoff_date = pd.to_datetime(starts["game_date"].max())
    reference_spec = load_spec(args.spec_name)
    base_features = normalize_feature_selection(
        [feature for feature in reference_spec["features"] if feature not in HANDEDNESS_TRACK_FEATURES]
    )
    package_definitions = {
        BASELINE_PACKAGE_NAME: list(base_features),
        "pitcher_splits_only": normalize_feature_selection(base_features + PITCHER_HANDEDNESS_SPLIT_FEATURES),
        "lineup_composition_only": normalize_feature_selection(
            base_features + LINEUP_COMPOSITION_FEATURES + ["opp_location_k_rate_vs_hand"]
        ),
        "full_handedness_track": normalize_feature_selection(base_features + list(HANDEDNESS_TRACK_FEATURES)),
    }

    histgb_results: dict[str, dict[str, object]] = {}
    histgb_frames: dict[str, pd.DataFrame] = {}
    for package_name, features in package_definitions.items():
        metrics, evaluation_frame = _evaluate_package(
            frame=frame,
            selected_features=features,
            training_cutoff=cutoff_date,
            decay_constant_days=float(reference_spec.get("decay_constant_days", 90.0)),
            training_window=str(reference_spec.get("training_window", "all_available")),
            model_type=str(reference_spec.get("model_type")),
            model_params=dict(reference_spec.get("model_params", {})),
            test_fraction=0.2,
        )
        histgb_results[package_name] = {"features": features, **metrics}
        histgb_frames[package_name] = evaluation_frame

    histgb_leaderboard = sorted(
        ({"name": package_name, **payload} for package_name, payload in histgb_results.items()),
        key=lambda item: (float(item["mae"]), float(item["rmse"])),
    )

    baseline_frame = histgb_frames[BASELINE_PACKAGE_NAME].rename(
        columns={"prediction": "baseline_prediction", "abs_error": "baseline_abs_error"}
    )
    context = frame.loc[
        :,
        [
            "game_pk",
            "pitcher",
            "p_throws",
            "lineup_lefty_share",
            "lineup_avg_batter_k_rate_vs_pitcher_hand_last_365d",
            "lineup_avg_batter_k_rate_vs_pitcher_hand_last_730d",
            "matchup_weighted_pitcher_k_rate_last_5",
        ],
    ]
    baseline_frame = baseline_frame.merge(context, on=["game_pk", "pitcher", "p_throws"], how="left")
    baseline_frame["baseline_error"] = baseline_frame["baseline_prediction"] - baseline_frame["strikeouts"]
    baseline_frame["lineup_handedness_bucket"] = baseline_frame["lineup_lefty_share"].map(_lineup_handedness_bucket)
    baseline_frame["lineup_hand_history_ready"] = np.where(
        baseline_frame["lineup_avg_batter_k_rate_vs_pitcher_hand_last_365d"].notna(),
        "available",
        "missing",
    )
    baseline_frame["weighted_pitcher_hand_ready"] = np.where(
        baseline_frame["matchup_weighted_pitcher_k_rate_last_5"].notna(),
        "available",
        "missing",
    )

    histgb_slice_reports: dict[str, dict[str, object]] = {}
    for package_name, evaluation_frame in histgb_frames.items():
        if package_name == BASELINE_PACKAGE_NAME:
            continue
        candidate_frame = evaluation_frame.loc[
            :,
            ["game_pk", "pitcher", "strikeouts", "prediction", "abs_error"],
        ].rename(columns={"prediction": "candidate_prediction", "abs_error": "candidate_abs_error"})
        comparison = baseline_frame.merge(candidate_frame, on=["game_pk", "pitcher", "strikeouts"], how="inner")
        comparison["candidate_error"] = comparison["candidate_prediction"] - comparison["strikeouts"]
        histgb_slice_reports[package_name] = {
            "overall": {
                "rows": int(len(comparison)),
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
            "by_pitcher_hand": _slice_summary(comparison, "p_throws", label_name="pitcher_hand"),
            "by_lineup_handedness_bucket": _slice_summary(
                comparison,
                "lineup_handedness_bucket",
                label_name="lineup_handedness_bucket",
            ),
            "by_lineup_hand_history_ready": _slice_summary(
                comparison,
                "lineup_hand_history_ready",
                label_name="lineup_hand_history_ready",
            ),
            "by_weighted_pitcher_hand_ready": _slice_summary(
                comparison,
                "weighted_pitcher_hand_ready",
                label_name="weighted_pitcher_hand_ready",
            ),
        }

    model_leaderboard: list[dict[str, object]] = []
    skipped_models: list[dict[str, object]] = []
    comparison_packages = {
        BASELINE_PACKAGE_NAME: package_definitions[BASELINE_PACKAGE_NAME],
        "full_handedness_track": package_definitions["full_handedness_track"],
    }
    for model_type in available_model_types():
        model_params = _comparison_model_params(model_type, reference_spec)
        for package_name, features in comparison_packages.items():
            try:
                metrics, _ = _evaluate_package(
                    frame=frame,
                    selected_features=features,
                    training_cutoff=cutoff_date,
                    decay_constant_days=float(reference_spec.get("decay_constant_days", 90.0)),
                    training_window=str(reference_spec.get("training_window", "all_available")),
                    model_type=model_type,
                    model_params=model_params,
                    test_fraction=0.2,
                )
            except Exception as exc:  # noqa: BLE001
                skipped_models.append(
                    {
                        "model_type": model_type,
                        "package_name": package_name,
                        "error": str(exc),
                    }
                )
                continue
            model_leaderboard.append(
                {
                    "model_type": model_type,
                    "package_name": package_name,
                    "model_params": model_params,
                    "features": features,
                    **metrics,
                }
            )

    model_leaderboard.sort(key=lambda item: (float(item["mae"]), float(item["rmse"])))
    best_overall_candidate = model_leaderboard[0] if model_leaderboard else None
    best_promotable_candidate = next(
        (row for row in model_leaderboard if row["model_type"] != "h2o_automl"),
        None,
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reference_spec": {
            "name": str(reference_spec.get("name", args.spec_name)),
            "model_type": str(reference_spec.get("model_type")),
            "training_window": str(reference_spec.get("training_window", "all_available")),
            "decay_constant_days": float(reference_spec.get("decay_constant_days", 90.0)),
            "feature_count": len(reference_spec.get("features", [])),
        },
        "feature_groups": {
            "pitcher_handedness_split_features": list(PITCHER_HANDEDNESS_SPLIT_FEATURES),
            "lineup_composition_features": list(LINEUP_COMPOSITION_FEATURES),
            "grouped_matchup_features": list(HANDEDNESS_MATCHUP_FEATURES),
        },
        "package_definitions": {
            package_name: {"feature_count": len(features), "features": features}
            for package_name, features in package_definitions.items()
        },
        "histgb_package_leaderboard": histgb_leaderboard,
        "histgb_slice_reports": histgb_slice_reports,
        "model_leaderboard": model_leaderboard,
        "best_overall_candidate": best_overall_candidate,
        "best_promotable_candidate": best_promotable_candidate,
        "skipped_models": skipped_models,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="ascii")
    print(json.dumps(payload, indent=2))
    print(f"Saved handedness feature validation report to {output_path}")


if __name__ == "__main__":
    main()
