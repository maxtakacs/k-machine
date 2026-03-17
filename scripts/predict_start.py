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

from k_machine.config import DEFAULT_MODEL_TYPE, MODEL_CATALOG
from k_machine.odds.service import build_matchup_line_context, line_context_to_comparison
from k_machine.predict.service import predict_matchup
from k_machine.runtime.sync import ensure_runtime_current
from k_machine.tuning.specs import load_spec, normalize_model_type


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict strikeouts for a selected pitcher vs team.")
    parser.add_argument("--pitcher", required=True, help='Pitcher name, for example "Zac Gallen".')
    parser.add_argument("--team", required=True, help='Opponent team code, for example "LAD".')
    parser.add_argument(
        "--cutoff-date",
        default=pd.Timestamp.today().strftime("%Y-%m-%d"),
        help="Prediction cutoff date in YYYY-MM-DD. Defaults to today.",
    )
    parser.add_argument(
        "--home-start",
        choices=["home", "away"],
        default="home",
        help="Whether to assume the selected pitcher is pitching at home or away.",
    )
    parser.add_argument(
        "--developer-mode",
        action="store_true",
        help="Developer mode for historical cutoff testing and feature inspection.",
    )
    parser.add_argument(
        "--compare-lines",
        action="store_true",
        help=(
            "Compare the prediction to a cached historical strikeout line for past dates, "
            "or to a live The Odds API line for today/future dates when ODDS_API_KEY is set."
        ),
    )
    parser.add_argument(
        "--model-type",
        action="append",
        dest="model_types",
        help=(
            "Model type to run. Repeat this flag to compare multiple models at once. "
            f"Available values: {', '.join(MODEL_CATALOG)}."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    active_spec = load_spec()
    default_model_type = normalize_model_type(active_spec.get("model_type", DEFAULT_MODEL_TYPE))
    selected_model_types = [
        normalize_model_type(model_type)
        for model_type in (args.model_types or [default_model_type])
    ]
    sync_result = ensure_runtime_current(requested_model_types=selected_model_types)
    starts = sync_result.starts
    cutoff_date = pd.to_datetime(args.cutoff_date)
    source_max_date = starts["game_date"].max()
    print(json.dumps({"sync": sync_result.message}, indent=2))
    if cutoff_date > source_max_date:
        print(
            json.dumps(
                {
                    "warning": (
                        f"Requested cutoff {cutoff_date.date()} is later than the latest local data "
                        f"point {source_max_date.date()}. Prediction will use all data currently cached."
                    )
                },
                indent=2,
            )
        )

    results: list[dict] = []
    line_context = None
    if args.compare_lines:
        line_context = build_matchup_line_context(
            starts=starts,
            pitcher=args.pitcher,
            opponent_team=args.team,
            game_date=cutoff_date,
            home_start=bool(1 if args.home_start == "home" else 0),
            refresh_live=pd.to_datetime(cutoff_date).normalize() >= pd.Timestamp.today().normalize(),
        )
    for model_type in selected_model_types:
        model, metadata = sync_result.models[model_type]
        result = predict_matchup(
            starts=starts,
            model=model,
            metadata=metadata,
            pitcher=args.pitcher,
            opponent_team=args.team,
            cutoff_date=cutoff_date,
            home_start=1 if args.home_start == "home" else 0,
        )
        result["developer_mode"] = args.developer_mode
        result["model_type"] = model_type
        result["model_label"] = MODEL_CATALOG[model_type]["label"]
        if args.compare_lines:
            result["line_comparison"] = line_context_to_comparison(
                line_context=line_context or {},
                predicted_strikeouts=float(result["predicted_strikeouts"]),
                game_date=cutoff_date,
            )
        results.append(result)
    print(json.dumps({"results": results}, indent=2))


if __name__ == "__main__":
    main()
