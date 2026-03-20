from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from k_machine.config import EXPANDED_OPPONENT_FEATURES, OUTPUT_DIR
from k_machine.data.io import load_starter_table
from k_machine.features.baseline import augment_baseline_features
from k_machine.models.training import evaluate_feature_model
from k_machine.tuning.specs import load_spec, normalize_feature_selection


ROLLING_EXTENSION_FEATURES = [
    "opp_whiff_rate_last_10",
    "opp_csw_rate_last_10",
    "opp_first_pitch_strike_rate_last_10",
    "opp_pas_last_10",
    "opp_pitcher_k_rate_last_10",
    "opp_whiff_rate_vs_hand_last_10",
    "opp_csw_rate_vs_hand_last_10",
    "opp_first_pitch_strike_rate_vs_hand_last_10",
    "opp_pas_vs_hand_last_10",
    "opp_pitcher_k_rate_vs_hand_last_10",
]
HOME_AWAY_SPLIT_FEATURES = [
    "opp_home_games",
    "opp_home_strikeouts",
    "opp_home_pas",
    "opp_home_k_rate",
    "opp_home_games_vs_hand",
    "opp_home_strikeouts_vs_hand",
    "opp_home_pas_vs_hand",
    "opp_home_k_rate_vs_hand",
    "opp_away_games",
    "opp_away_strikeouts",
    "opp_away_pas",
    "opp_away_k_rate",
    "opp_away_games_vs_hand",
    "opp_away_strikeouts_vs_hand",
    "opp_away_pas_vs_hand",
    "opp_away_k_rate_vs_hand",
]
TARGETED_MIX_FEATURES = [
    "opp_pas_last_10",
    "opp_pitcher_k_rate_last_10",
    "opp_whiff_rate_last_10",
    "opp_pas_vs_hand_last_10",
    "opp_pitcher_k_rate_vs_hand_last_10",
    "opp_whiff_rate_vs_hand_last_10",
    "opp_home_k_rate",
    "opp_home_k_rate_vs_hand",
    "opp_away_k_rate",
    "opp_away_k_rate_vs_hand",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate expanded opponent features and report slice-level gains or losses."
    )
    parser.add_argument(
        "--spec-name",
        default="opening-day-hgb-tuned",
        help="Reference saved spec to compare against.",
    )
    parser.add_argument(
        "--output-path",
        default=str(OUTPUT_DIR / "opponent_feature_validation.json"),
        help="Where to write the JSON validation report.",
    )
    parser.add_argument(
        "--candidate",
        default="targeted_mix",
        choices=["full_expanded", "last10_extensions", "home_away_splits", "targeted_mix"],
        help="Candidate opponent-feature package to compare against the reference spec.",
    )
    return parser.parse_args()


def _season_segment(month: int) -> str:
    if month <= 5:
        return "early"
    if month <= 7:
        return "mid"
    return "late"


def _slice_summary(frame: pd.DataFrame, label_column: str, *, label_name: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for label, group in frame.groupby(label_column, dropna=False):
        if pd.isna(label):
            rendered_label = "unknown"
        else:
            rendered_label = str(label)
        rows.append(
            {
                label_name: rendered_label,
                "rows": int(len(group)),
                "reference_mae": float(group["reference_abs_error"].mean()),
                "expanded_mae": float(group["expanded_abs_error"].mean()),
                "reference_rmse": float(np.sqrt(np.mean(np.square(group["reference_error"])))),
                "expanded_rmse": float(np.sqrt(np.mean(np.square(group["expanded_error"])))),
                "mae_improvement": float(group["reference_abs_error"].mean() - group["expanded_abs_error"].mean()),
                "rmse_improvement": float(
                    np.sqrt(np.mean(np.square(group["reference_error"])))
                    - np.sqrt(np.mean(np.square(group["expanded_error"])))
                ),
            }
        )
    return sorted(rows, key=lambda item: (-item["mae_improvement"], -item["rows"], str(item[label_name])))


def main() -> None:
    args = parse_args()
    starts = load_starter_table()
    cutoff_date = starts["game_date"].max()
    reference_spec = load_spec(args.spec_name)
    candidate_feature_map = {
        "full_expanded": list(EXPANDED_OPPONENT_FEATURES),
        "last10_extensions": ROLLING_EXTENSION_FEATURES,
        "home_away_splits": HOME_AWAY_SPLIT_FEATURES,
        "targeted_mix": TARGETED_MIX_FEATURES,
    }
    expanded_features = normalize_feature_selection(
        list(reference_spec["features"]) + candidate_feature_map[args.candidate]
    )

    reference_eval = evaluate_feature_model(
        starts=starts,
        selected_features=list(reference_spec["features"]),
        training_cutoff=cutoff_date,
        training_window=reference_spec["training_window"],
        model_type=reference_spec["model_type"],
        model_params=reference_spec["model_params"],
        test_fraction=0.2,
    )
    expanded_eval = evaluate_feature_model(
        starts=starts,
        selected_features=expanded_features,
        training_cutoff=cutoff_date,
        training_window=reference_spec["training_window"],
        model_type=reference_spec["model_type"],
        model_params=reference_spec["model_params"],
        test_fraction=0.2,
    )

    comparison = reference_eval.evaluation_frame.merge(
        expanded_eval.evaluation_frame.loc[:, ["game_pk", "pitcher", "prediction", "abs_error", "strikeouts"]],
        on=["game_pk", "pitcher", "strikeouts"],
        how="inner",
        suffixes=("_reference", "_expanded"),
    )
    comparison = comparison.rename(
        columns={
            "prediction_reference": "reference_prediction",
            "prediction_expanded": "expanded_prediction",
            "abs_error_reference": "reference_abs_error",
            "abs_error_expanded": "expanded_abs_error",
        }
    )
    comparison["reference_error"] = comparison["reference_prediction"] - comparison["strikeouts"]
    comparison["expanded_error"] = comparison["expanded_prediction"] - comparison["strikeouts"]
    comparison["opponent_location"] = np.where(comparison["home_start"] == 1, "away", "home")
    comparison["season_segment"] = comparison["month"].map(_season_segment)

    augmented = augment_baseline_features(starts).loc[
        :,
        [
            "game_pk",
            "pitcher",
            "opp_k_rate_last_10",
            "opp_k_rate_vs_hand_last_10",
            "opp_home_k_rate_vs_hand",
            "opp_away_k_rate_vs_hand",
        ],
    ]
    comparison = comparison.merge(augmented, on=["game_pk", "pitcher"], how="left")
    comparison["long_window_ready"] = np.where(
        comparison["opp_k_rate_vs_hand_last_10"].notna(),
        "available",
        "missing",
    )
    comparison["location_split_ready"] = np.where(
        (
            ((comparison["opponent_location"] == "home") & comparison["opp_home_k_rate_vs_hand"].notna())
            | ((comparison["opponent_location"] == "away") & comparison["opp_away_k_rate_vs_hand"].notna())
        ),
        "available",
        "missing",
    )
    comparison["location_hand_slice"] = (
        comparison["opponent_location"].astype(str) + "-vs-" + comparison["p_throws"].astype(str)
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "reference_spec": {
            "name": reference_spec["name"],
            "model_type": reference_spec["model_type"],
            "training_window": reference_spec["training_window"],
            "feature_count": len(reference_spec["features"]),
        },
        "candidate_name": args.candidate,
        "expanded_feature_count": len(expanded_features),
        "comparison": {
            "reference_mae": float(reference_eval.metrics["mae"]),
            "expanded_mae": float(expanded_eval.metrics["mae"]),
            "reference_rmse": float(reference_eval.metrics["rmse"]),
            "expanded_rmse": float(expanded_eval.metrics["rmse"]),
            "mae_improvement": float(reference_eval.metrics["mae"] - expanded_eval.metrics["mae"]),
            "rmse_improvement": float(reference_eval.metrics["rmse"] - expanded_eval.metrics["rmse"]),
            "test_rows": int(len(comparison)),
        },
        "slices": {
            "by_opponent_location": _slice_summary(comparison, "opponent_location", label_name="opponent_location"),
            "by_pitcher_hand": _slice_summary(comparison, "p_throws", label_name="pitcher_hand"),
            "by_location_and_hand": _slice_summary(
                comparison,
                "location_hand_slice",
                label_name="location_hand_slice",
            ),
            "by_season_segment": _slice_summary(comparison, "season_segment", label_name="season_segment"),
            "by_long_window_ready": _slice_summary(
                comparison,
                "long_window_ready",
                label_name="long_window_ready",
            ),
            "by_location_split_ready": _slice_summary(
                comparison,
                "location_split_ready",
                label_name="location_split_ready",
            ),
        },
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="ascii")
    print(json.dumps(payload, indent=2))
    print(f"Saved opponent feature validation report to {output_path}")


if __name__ == "__main__":
    main()
