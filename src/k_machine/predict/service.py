from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from k_machine.config import BASELINE_FEATURES
from k_machine.features.baseline import build_prediction_feature_row, resolve_pitcher_name


def load_model_bundle(model_path: Path, metadata_path: Path) -> tuple[object, dict]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run scripts/train_model.py first."
        )
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found at {metadata_path}.")
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="ascii"))
    return model, metadata


def predict_matchup(
    starts: pd.DataFrame,
    model: object,
    metadata: dict,
    pitcher: str,
    opponent_team: str,
    cutoff_date: pd.Timestamp,
    home_start: int,
) -> dict:
    resolved_pitcher = resolve_pitcher_name(starts, pitcher)
    feature_row = build_prediction_feature_row(
        starts=starts,
        pitcher=resolved_pitcher,
        opponent_team=opponent_team,
        cutoff_date=cutoff_date,
        home_start=home_start,
    )
    expected_features = metadata.get("features", BASELINE_FEATURES)
    feature_row = feature_row.loc[:, expected_features]
    prediction = float(model.predict(feature_row)[0])
    history = starts[
        (starts["player_name"] == resolved_pitcher)
        & (pd.to_datetime(starts["game_date"]) < pd.to_datetime(cutoff_date))
    ].sort_values("game_date")
    pitcher_team = str(history.iloc[-1]["pitcher_team"]).upper() if not history.empty else None
    return {
        "pitcher": resolved_pitcher,
        "pitcher_team": pitcher_team,
        "opponent_team": opponent_team.upper(),
        "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "home_start": bool(home_start),
        "predicted_strikeouts": prediction,
        "feature_row": feature_row.to_dict(orient="records")[0],
        "model_metrics": metadata.get("metrics", {}),
    }
