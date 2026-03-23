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

from k_machine.config import DEFAULT_MODEL_TYPE, OUTPUT_DIR
from k_machine.data.io import load_starter_table
from k_machine.features.baseline import augment_baseline_features
from k_machine.models.optimization import build_feature_impact_report
from k_machine.tuning.specs import load_spec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the shared feature-impact ranking report for strikeout models."
    )
    parser.add_argument(
        "--spec-name",
        default="active",
        help="Saved spec to use as the anchor/reference for the shared feature-impact report.",
    )
    parser.add_argument(
        "--output-path",
        default=str(OUTPUT_DIR / "feature_impact_report.json"),
        help="Where to write the JSON feature-impact report.",
    )
    parser.add_argument(
        "--csv-path",
        default=str(OUTPUT_DIR / "feature_impact_report.csv"),
        help="Where to write the sorted per-feature CSV ranking.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = load_spec(args.spec_name)
    starts = load_starter_table()
    frame = augment_baseline_features(starts)
    cutoff_date = pd.to_datetime(starts["game_date"].max())
    split_date = frame["game_date"].quantile(0.8)
    train_frame = frame[frame["game_date"] < split_date].copy()
    test_frame = frame[frame["game_date"] >= split_date].copy()
    if train_frame.empty or test_frame.empty:
        raise ValueError("Unable to build a non-empty train/test split for feature analysis.")

    feature_impact, feature_groups = build_feature_impact_report(
        train_frame=train_frame,
        test_frame=test_frame,
        feature_pool=list(spec["features"]),
        training_cutoff=cutoff_date,
        anchor_model_type=str(spec.get("model_type", DEFAULT_MODEL_TYPE)),
        anchor_model_params=dict(spec.get("model_params", {})),
        decay_constant_days=float(spec.get("decay_constant_days", 90.0)),
    )

    output_path = Path(args.output_path)
    csv_path = Path(args.csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "spec_name": spec["name"],
        "model_type": spec.get("model_type", DEFAULT_MODEL_TYPE),
        "feature_count": len(spec["features"]),
        "feature_impact": feature_impact,
        "feature_groups": feature_groups,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="ascii")
    pd.DataFrame([row for row in feature_impact if row["feature"] != "__baseline__"]).to_csv(csv_path, index=False)

    print(json.dumps(payload, indent=2))
    print(f"Saved feature-impact report to {output_path}")
    print(f"Saved feature ranking CSV to {csv_path}")


if __name__ == "__main__":
    main()
