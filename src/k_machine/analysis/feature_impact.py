from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from k_machine.config import DEFAULT_MODEL_TYPE, OUTPUT_DIR
from k_machine.data.io import load_starter_table
from k_machine.features.baseline import augment_baseline_features
from k_machine.models.optimization import build_feature_impact_report
from k_machine.tuning.specs import load_spec


DEFAULT_FEATURE_IMPACT_JSON_PATH = OUTPUT_DIR / "extensive_feature_impact_report.json"
DEFAULT_FEATURE_IMPACT_CSV_PATH = OUTPUT_DIR / "extensive_feature_impact_report.csv"


def generate_feature_impact_report(
    *,
    spec_name: str = "active",
    output_path: Path | None = None,
    csv_path: Path | None = None,
) -> dict:
    spec = load_spec(spec_name)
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
    payload = {
        "spec_name": spec["name"],
        "model_type": spec.get("model_type", DEFAULT_MODEL_TYPE),
        "feature_count": len(spec["features"]),
        "feature_impact": feature_impact,
        "feature_groups": feature_groups,
    }
    resolved_output_path = output_path or DEFAULT_FEATURE_IMPACT_JSON_PATH
    resolved_csv_path = csv_path or DEFAULT_FEATURE_IMPACT_CSV_PATH
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_csv_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_output_path.write_text(json.dumps(payload, indent=2), encoding="ascii")
    pd.DataFrame([row for row in feature_impact if row["feature"] != "__baseline__"]).to_csv(
        resolved_csv_path,
        index=False,
    )
    return payload
