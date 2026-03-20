from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from k_machine.config import EXPANDED_OPPONENT_FEATURES, OUTPUT_DIR
from k_machine.data.io import load_starter_table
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
        description="Run a targeted search around the current tuned default with richer opponent features."
    )
    parser.add_argument(
        "--spec-name",
        default="opening-day-hgb-tuned",
        help="Reference saved spec to compare against.",
    )
    parser.add_argument(
        "--output-path",
        default=str(OUTPUT_DIR / "opponent_feature_candidate_search.json"),
        help="Where to write the JSON candidate search report.",
    )
    return parser.parse_args()


def _build_candidate_features(base_features: list[str]) -> list[dict[str, object]]:
    return [
        {
            "name": "current_tuned_default",
            "features": normalize_feature_selection(base_features),
        },
        {
            "name": "current_plus_last10_extensions",
            "features": normalize_feature_selection(base_features + ROLLING_EXTENSION_FEATURES),
        },
        {
            "name": "current_plus_home_away_splits",
            "features": normalize_feature_selection(base_features + HOME_AWAY_SPLIT_FEATURES),
        },
        {
            "name": "current_plus_targeted_mix",
            "features": normalize_feature_selection(base_features + TARGETED_MIX_FEATURES),
        },
        {
            "name": "current_plus_full_expanded_opponent_pool",
            "features": normalize_feature_selection(base_features + list(EXPANDED_OPPONENT_FEATURES)),
        },
    ]


def main() -> None:
    args = parse_args()
    starts = load_starter_table()
    cutoff_date = pd.to_datetime(starts["game_date"].max())
    reference_spec = load_spec(args.spec_name)
    candidates = _build_candidate_features(list(reference_spec["features"]))

    rows: list[dict[str, object]] = []
    for candidate in candidates:
        evaluation = evaluate_feature_model(
            starts=starts,
            selected_features=list(candidate["features"]),
            training_cutoff=cutoff_date,
            training_window=reference_spec["training_window"],
            model_type=reference_spec["model_type"],
            model_params=reference_spec["model_params"],
            test_fraction=0.2,
        )
        rows.append(
            {
                "name": candidate["name"],
                "feature_count": len(candidate["features"]),
                "features": list(candidate["features"]),
                "metrics": evaluation.metrics,
            }
        )

    leaderboard = sorted(rows, key=lambda row: (float(row["metrics"]["mae"]), float(row["metrics"]["rmse"])))
    payload = {
        "reference_spec": {
            "name": reference_spec["name"],
            "model_type": reference_spec["model_type"],
            "training_window": reference_spec["training_window"],
            "model_params": reference_spec["model_params"],
        },
        "leaderboard": leaderboard,
        "best_result": leaderboard[0] if leaderboard else None,
    }
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="ascii")
    print(json.dumps(payload, indent=2))
    print(f"Saved opponent feature candidate search report to {output_path}")


if __name__ == "__main__":
    main()
