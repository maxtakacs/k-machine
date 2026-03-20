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

from k_machine.config import DEFAULT_MODEL_TYPE, LINEUP_MATCHUP_FEATURES, OUTPUT_DIR
from k_machine.data.io import load_starter_table
from k_machine.models.training import train_feature_model
from k_machine.tuning.specs import load_spec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare a spec family with lineup-backed features available versus lineup fallback behavior."
    )
    parser.add_argument("--spec", default="active", help="Saved spec name to use as the baseline family.")
    parser.add_argument(
        "--cutoff-date",
        default=None,
        help="Training cutoff date in YYYY-MM-DD. Defaults to the latest date in the local starter table.",
    )
    parser.add_argument(
        "--output",
        default=str(OUTPUT_DIR / "lineup_availability_evaluation.json"),
        help="Where to write the comparison JSON.",
    )
    return parser.parse_args()


def _metrics_subset(metrics: dict) -> dict:
    return {
        "mae": metrics.get("mae"),
        "rmse": metrics.get("rmse"),
        "r2": metrics.get("r2"),
        "line_coverage": metrics.get("ats", {}).get("line_coverage"),
        "line_matched_games": metrics.get("ats", {}).get("line_matched_games"),
    }


def main() -> None:
    args = parse_args()
    starts = load_starter_table()
    spec = load_spec(args.spec)
    cutoff_date = pd.to_datetime(args.cutoff_date) if args.cutoff_date else pd.to_datetime(starts["game_date"].max())

    baseline_features = [feature for feature in spec.get("features", []) if feature not in LINEUP_MATCHUP_FEATURES]
    lineup_features = list(dict.fromkeys(baseline_features + LINEUP_MATCHUP_FEATURES))
    model_type = str(spec.get("model_type", DEFAULT_MODEL_TYPE))
    model_params = dict(spec.get("model_params", {}))
    training_window = str(spec.get("training_window", "all_available"))

    _, fallback_metrics = train_feature_model(
        starts=starts,
        selected_features=baseline_features,
        training_cutoff=cutoff_date,
        training_window=training_window,
        model_type=model_type,
        model_params=model_params,
        test_fraction=0.2,
    )
    _, lineup_available_metrics = train_feature_model(
        starts=starts,
        selected_features=lineup_features,
        training_cutoff=cutoff_date,
        training_window=training_window,
        model_type=model_type,
        model_params=model_params,
        test_fraction=0.2,
    )

    payload = {
        "spec_family": str(spec.get("name", args.spec)),
        "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "model_type": model_type,
        "training_window": training_window,
        "model_params": model_params,
        "lineup_missing_fallback": {
            "feature_count": len(baseline_features),
            "metrics": _metrics_subset(fallback_metrics),
        },
        "lineup_available": {
            "feature_count": len(lineup_features),
            "metrics": _metrics_subset(lineup_available_metrics),
        },
        "deltas": {
            "mae": float(lineup_available_metrics["mae"] - fallback_metrics["mae"]),
            "rmse": float(lineup_available_metrics["rmse"] - fallback_metrics["rmse"]),
            "r2": float(lineup_available_metrics["r2"] - fallback_metrics["r2"]),
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="ascii")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
