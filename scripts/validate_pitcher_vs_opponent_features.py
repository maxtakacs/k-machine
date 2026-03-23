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
    OUTPUT_DIR,
    PITCHER_VS_OPPONENT_RAW_AVERAGE_FEATURES,
    PITCHER_VS_OPPONENT_RECENCY_FEATURES,
    PITCHER_VS_OPPONENT_SAMPLE_FEATURES,
    PITCHER_VS_OPPONENT_SHRINKAGE_FEATURES,
    TEAM_DIVISION_MAP,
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


RAW_PACKAGE_NAME = "raw_averages"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate pitcher-vs-opponent features with ablations, slice reports, and shrinkage replacement."
    )
    parser.add_argument(
        "--spec-name",
        default="opening-day-hgb-tuned",
        help="Saved spec that anchors the non-pitcher-vs-opponent feature set and training settings.",
    )
    parser.add_argument(
        "--output-path",
        default=str(OUTPUT_DIR / "pitcher_vs_opponent_feature_validation.json"),
        help="Where to write the JSON validation report.",
    )
    return parser.parse_args()


def _slice_summary(frame: pd.DataFrame, label_column: str, *, label_name: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for label, group in frame.groupby(label_column, dropna=False):
        rendered_label = "unknown" if pd.isna(label) else str(label)
        rows.append(
            {
                label_name: rendered_label,
                "rows": int(len(group)),
                "raw_mae": float(group["raw_abs_error"].mean()),
                "candidate_mae": float(group["candidate_abs_error"].mean()),
                "raw_rmse": float(np.sqrt(np.mean(np.square(group["raw_error"])))),
                "candidate_rmse": float(np.sqrt(np.mean(np.square(group["candidate_error"])))),
                "mae_improvement": float(group["raw_abs_error"].mean() - group["candidate_abs_error"].mean()),
                "rmse_improvement": float(
                    np.sqrt(np.mean(np.square(group["raw_error"])))
                    - np.sqrt(np.mean(np.square(group["candidate_error"])))
                ),
            }
        )
    return sorted(rows, key=lambda item: (-item["mae_improvement"], -item["rows"], str(item[label_name])))


def _head_to_head_bucket(prior_starts: float | int | None) -> str:
    if pd.isna(prior_starts) or float(prior_starts) <= 0.0:
        return "0 prior starts"
    if float(prior_starts) < 2.0:
        return "1 prior start"
    return "2+ prior starts"


def _small_sample_bucket(prior_starts: float | int | None) -> str:
    if pd.isna(prior_starts) or float(prior_starts) < 2.0:
        return "small_sample"
    return "established_history"


def _repeat_division_bucket(pitcher_team: str, batting_team: str) -> str:
    pitcher_division = TEAM_DIVISION_MAP.get(str(pitcher_team))
    batting_division = TEAM_DIVISION_MAP.get(str(batting_team))
    if pitcher_division is None or batting_division is None:
        return "unknown"
    if pitcher_division == batting_division:
        return "repeat_division"
    return "cross_division"


def _reference_package_name(reference_features: list[str]) -> str:
    feature_set = set(reference_features)
    raw_set = set(PITCHER_VS_OPPONENT_SAMPLE_FEATURES + PITCHER_VS_OPPONENT_RAW_AVERAGE_FEATURES + PITCHER_VS_OPPONENT_RECENCY_FEATURES)
    shrinkage_set = set(
        PITCHER_VS_OPPONENT_SAMPLE_FEATURES + PITCHER_VS_OPPONENT_SHRINKAGE_FEATURES + PITCHER_VS_OPPONENT_RECENCY_FEATURES
    )
    if feature_set.isdisjoint(set(PITCHER_VS_OPPONENT_SAMPLE_FEATURES + PITCHER_VS_OPPONENT_RAW_AVERAGE_FEATURES + PITCHER_VS_OPPONENT_RECENCY_FEATURES)):
        return "no_pitcher_vs_opponent"
    if raw_set.issubset(feature_set):
        return RAW_PACKAGE_NAME
    if shrinkage_set.issubset(feature_set):
        return "shrinkage_replacement"
    return "custom"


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
    if scoped.empty:
        raise ValueError("No rows remain after applying the requested training window.")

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


def main() -> None:
    args = parse_args()
    starts = load_starter_table()
    cutoff_date = starts["game_date"].max()
    reference_spec = load_spec(args.spec_name)
    augmented_starts = augment_baseline_features(starts)
    base_features = normalize_feature_selection(
        [feature for feature in reference_spec["features"] if not feature.startswith("pitcher_vs_opp_")]
    )

    feature_packages = {
        "no_pitcher_vs_opponent": list(base_features),
        "counts_and_recency_only": normalize_feature_selection(
            base_features + PITCHER_VS_OPPONENT_SAMPLE_FEATURES + PITCHER_VS_OPPONENT_RECENCY_FEATURES
        ),
        RAW_PACKAGE_NAME: normalize_feature_selection(
            base_features
            + PITCHER_VS_OPPONENT_SAMPLE_FEATURES
            + PITCHER_VS_OPPONENT_RAW_AVERAGE_FEATURES
            + PITCHER_VS_OPPONENT_RECENCY_FEATURES
        ),
        "shrinkage_replacement": normalize_feature_selection(
            base_features
            + PITCHER_VS_OPPONENT_SAMPLE_FEATURES
            + PITCHER_VS_OPPONENT_SHRINKAGE_FEATURES
            + PITCHER_VS_OPPONENT_RECENCY_FEATURES
        ),
    }

    evaluations: dict[str, pd.DataFrame] = {}
    package_metrics: dict[str, dict[str, object]] = {}
    for package_name, package_features in feature_packages.items():
        metrics, evaluation_frame = _evaluate_package(
            frame=augmented_starts,
            selected_features=package_features,
            training_cutoff=cutoff_date,
            decay_constant_days=float(reference_spec.get("decay_constant_days", 90.0)),
            training_window=reference_spec["training_window"],
            model_type=reference_spec["model_type"],
            model_params=reference_spec["model_params"],
            test_fraction=0.2,
        )
        evaluations[package_name] = evaluation_frame
        package_metrics[package_name] = {
            "features": package_features,
            **metrics,
        }

    leaderboard = sorted(
        (
            {"name": package_name, **metrics}
            for package_name, metrics in package_metrics.items()
        ),
        key=lambda item: (float(item["mae"]), float(item["rmse"])),
    )
    best_package_name = str(leaderboard[0]["name"])

    augmented = augmented_starts.loc[
        :,
        [
            "game_pk",
            "pitcher",
            "pitcher_k_rate_last_10",
            "pitcher_vs_opp_starts_last_730d",
        ],
    ]
    raw_frame = evaluations[RAW_PACKAGE_NAME].rename(
        columns={
            "prediction": "raw_prediction",
            "abs_error": "raw_abs_error",
        }
    )
    comparison_context = raw_frame.merge(augmented, on=["game_pk", "pitcher"], how="left")
    comparison_context["raw_error"] = comparison_context["raw_prediction"] - comparison_context["strikeouts"]
    comparison_context["division_matchup"] = comparison_context.apply(
        lambda row: _repeat_division_bucket(row["pitcher_team"], row["batting_team"]),
        axis=1,
    )
    elite_threshold = float(comparison_context["pitcher_k_rate_last_10"].dropna().quantile(0.75))
    comparison_context["elite_starter_bucket"] = np.where(
        comparison_context["pitcher_k_rate_last_10"].isna(),
        "unknown",
        np.where(
            comparison_context["pitcher_k_rate_last_10"] >= elite_threshold,
            "elite",
            "non_elite",
        ),
    )
    comparison_context["head_to_head_sample_bucket"] = comparison_context["pitcher_vs_opp_starts_last_730d"].map(
        _head_to_head_bucket
    )
    comparison_context["small_sample_bucket"] = comparison_context["pitcher_vs_opp_starts_last_730d"].map(
        _small_sample_bucket
    )

    slice_reports: dict[str, dict[str, object]] = {}
    for package_name, evaluation_frame in evaluations.items():
        if package_name == RAW_PACKAGE_NAME:
            continue
        candidate_frame = evaluation_frame.loc[
            :,
            ["game_pk", "pitcher", "strikeouts", "prediction", "abs_error"],
        ].rename(
            columns={
                "prediction": "candidate_prediction",
                "abs_error": "candidate_abs_error",
            }
        )
        comparison = comparison_context.merge(
            candidate_frame,
            on=["game_pk", "pitcher", "strikeouts"],
            how="inner",
        )
        comparison["candidate_error"] = comparison["candidate_prediction"] - comparison["strikeouts"]
        slice_reports[package_name] = {
            "overall": {
                "rows": int(len(comparison)),
                "raw_mae": float(comparison["raw_abs_error"].mean()),
                "candidate_mae": float(comparison["candidate_abs_error"].mean()),
                "raw_rmse": float(np.sqrt(np.mean(np.square(comparison["raw_error"])))),
                "candidate_rmse": float(np.sqrt(np.mean(np.square(comparison["candidate_error"])))),
                "mae_improvement": float(comparison["raw_abs_error"].mean() - comparison["candidate_abs_error"].mean()),
                "rmse_improvement": float(
                    np.sqrt(np.mean(np.square(comparison["raw_error"])))
                    - np.sqrt(np.mean(np.square(comparison["candidate_error"])))
                ),
            },
            "by_repeat_division_matchup": _slice_summary(
                comparison,
                "division_matchup",
                label_name="division_matchup",
            ),
            "by_elite_starter_bucket": _slice_summary(
                comparison,
                "elite_starter_bucket",
                label_name="elite_starter_bucket",
            ),
            "by_small_sample_opponent": _slice_summary(
                comparison,
                "small_sample_bucket",
                label_name="small_sample_bucket",
            ),
            "by_head_to_head_sample_bucket": _slice_summary(
                comparison,
                "head_to_head_sample_bucket",
                label_name="head_to_head_sample_bucket",
            ),
        }

    promoted_features: list[str]
    demoted_features: list[str]
    kept_features: list[str]
    if best_package_name == "shrinkage_replacement":
        action = "replace_raw_averages_with_shrinkage"
        promoted_features = list(PITCHER_VS_OPPONENT_SHRINKAGE_FEATURES)
        demoted_features = list(PITCHER_VS_OPPONENT_RAW_AVERAGE_FEATURES)
        kept_features = list(PITCHER_VS_OPPONENT_SAMPLE_FEATURES) + list(PITCHER_VS_OPPONENT_RECENCY_FEATURES)
    elif best_package_name == "counts_and_recency_only":
        action = "demote_raw_average_features"
        promoted_features = []
        demoted_features = list(PITCHER_VS_OPPONENT_RAW_AVERAGE_FEATURES)
        kept_features = list(PITCHER_VS_OPPONENT_SAMPLE_FEATURES) + list(PITCHER_VS_OPPONENT_RECENCY_FEATURES)
    elif best_package_name == "no_pitcher_vs_opponent":
        action = "demote_all_pitcher_vs_opponent_features"
        promoted_features = []
        demoted_features = (
            list(PITCHER_VS_OPPONENT_SAMPLE_FEATURES)
            + list(PITCHER_VS_OPPONENT_RAW_AVERAGE_FEATURES)
            + list(PITCHER_VS_OPPONENT_RECENCY_FEATURES)
        )
        kept_features = []
    else:
        action = "keep_raw_package"
        promoted_features = []
        demoted_features = []
        kept_features = (
            list(PITCHER_VS_OPPONENT_SAMPLE_FEATURES)
            + list(PITCHER_VS_OPPONENT_RAW_AVERAGE_FEATURES)
            + list(PITCHER_VS_OPPONENT_RECENCY_FEATURES)
        )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reference_spec": {
            "name": reference_spec["name"],
            "reference_package": _reference_package_name(reference_spec["features"]),
            "model_type": reference_spec["model_type"],
            "training_window": reference_spec["training_window"],
            "decay_constant_days": float(reference_spec.get("decay_constant_days", 90.0)),
            "feature_count": len(reference_spec["features"]),
        },
        "package_definitions": {
            package_name: {"feature_count": len(features), "features": features}
            for package_name, features in feature_packages.items()
        },
        "leaderboard": leaderboard,
        "slice_reference": {
            "reference_package": RAW_PACKAGE_NAME,
            "elite_starter_threshold_pitcher_k_rate_last_10": elite_threshold,
            "small_sample_rule": "pitcher_vs_opp_starts_last_730d < 2",
        },
        "slice_reports": slice_reports,
        "recommendation": {
            "best_package": best_package_name,
            "action": action,
            "promoted_features": promoted_features,
            "demoted_features": demoted_features,
            "kept_features": kept_features,
        },
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="ascii")
    print(json.dumps(payload, indent=2))
    print(f"Saved pitcher-vs-opponent validation report to {output_path}")


if __name__ == "__main__":
    main()
