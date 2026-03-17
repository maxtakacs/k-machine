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

from k_machine.config import DEFAULT_MODEL_TYPE, MODEL_CATALOG, model_artifact_paths
from k_machine.data.io import ensure_model_dir, load_starter_table
from k_machine.models.training import train_baseline_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the baseline strikeout model.")
    parser.add_argument(
        "--cutoff-date",
        default=None,
        help="Optional YYYY-MM-DD training cutoff. Defaults to the latest date in the starter table.",
    )
    parser.add_argument(
        "--decay-days",
        type=float,
        default=90.0,
        help="Exponential recency decay constant in days for training sample weights.",
    )
    parser.add_argument(
        "--training-window",
        default="all_available",
        help="Training horizon preset, for example all_available, this_season, last_2_months, or last_2_years.",
    )
    parser.add_argument(
        "--model-type",
        default=DEFAULT_MODEL_TYPE,
        help=f"Model type to train. Available values: {', '.join(MODEL_CATALOG)}.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_model_dir()
    starts = load_starter_table()
    cutoff_date = pd.to_datetime(args.cutoff_date) if args.cutoff_date else starts["game_date"].max()
    model_path, metadata_path = model_artifact_paths(args.model_type)
    artifacts = train_baseline_model(
        starts=starts,
        model_path=model_path,
        metadata_path=metadata_path,
        training_cutoff=cutoff_date,
        decay_constant_days=args.decay_days,
        training_window=args.training_window,
        model_type=args.model_type,
    )
    print(json.dumps(artifacts.metrics, indent=2))
    print(f"Saved model to {artifacts.model_path}")
    print(f"Saved metadata to {artifacts.metadata_path}")


if __name__ == "__main__":
    main()
