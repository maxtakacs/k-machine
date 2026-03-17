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

from k_machine.config import BASELINE_FEATURES, MODEL_CATALOG, OUTPUT_DIR
from k_machine.data.io import load_starter_table
from k_machine.models.training import train_feature_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare supported model types on the current starter table.")
    parser.add_argument(
        "--training-window",
        default="all_available",
        help="Training horizon preset, for example all_available, this_season, last_2_months, or last_2_years.",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.2,
        help="Time-based holdout fraction.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    starts = load_starter_table()
    cutoff_date = starts["game_date"].max()
    results: dict[str, dict] = {}

    for model_type in MODEL_CATALOG:
        _, metrics = train_feature_model(
            starts=starts,
            selected_features=BASELINE_FEATURES,
            training_cutoff=cutoff_date,
            training_window=args.training_window,
            model_type=model_type,
            test_fraction=args.test_fraction,
        )
        results[model_type] = metrics

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "model_comparison.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="ascii")
    print(json.dumps(results, indent=2))
    print(f"Saved model comparison to {output_path}")


if __name__ == "__main__":
    main()
