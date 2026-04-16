from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from k_machine.config import (
    BASELINE_FEATURES,
    DEFAULT_MODEL_TYPE,
    LINEUP_MATCHUP_FEATURES,
    WEATHER_FEATURES,
    model_artifact_strategy,
    model_runtime_backend,
)
from k_machine.features.baseline import build_prediction_feature_row, resolve_pitcher_name
from k_machine.lineups.service import (
    LineupContext,
    build_fallback_lineup_context,
    build_matchup_lineup_context,
    lineup_feature_values,
)
from k_machine.models.h2o_backend import (
    H2O_ARTIFACT_STRATEGY,
    H2O_RUNTIME_BACKEND,
    load_h2o_mojo_model,
)
from k_machine.models.training import predict_with_model
from k_machine.odds.market import build_common_line_probabilities
from k_machine.weather.service import build_matchup_weather_context


def load_model_bundle(model_path: Path, metadata_path: Path) -> tuple[object, dict]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run scripts/train_model.py first."
        )
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found at {metadata_path}.")
    metadata = json.loads(metadata_path.read_text(encoding="ascii"))
    model_type = str(metadata.get("model_type", DEFAULT_MODEL_TYPE))
    runtime_backend = str(metadata.get("runtime_backend") or model_runtime_backend(model_type))
    artifact_strategy = str(metadata.get("artifact_strategy") or model_artifact_strategy(model_type))
    metadata["runtime_backend"] = runtime_backend
    metadata["artifact_strategy"] = artifact_strategy
    if runtime_backend == H2O_RUNTIME_BACKEND and artifact_strategy == H2O_ARTIFACT_STRATEGY:
        model = load_h2o_mojo_model(model_path)
    else:
        model = joblib.load(model_path)
    return model, metadata


def prepare_matchup_prediction_inputs(
    starts: pd.DataFrame,
    metadata: dict,
    pitcher: str,
    opponent_team: str,
    cutoff_date: pd.Timestamp,
    home_start: int,
    matchup_date: pd.Timestamp | None = None,
    pitcher_team: str | None = None,
    pitcher_hand: str | None = None,
    lineup_context: LineupContext | None = None,
) -> dict:
    resolved_pitcher = resolve_pitcher_name(starts, pitcher)
    resolved_matchup_date = pd.to_datetime(matchup_date or cutoff_date).normalize()
    expected_features = metadata.get("features", BASELINE_FEATURES)
    lineup_features_selected = any(feature in LINEUP_MATCHUP_FEATURES for feature in expected_features)
    weather_features_selected = any(feature in WEATHER_FEATURES for feature in expected_features)
    history = starts[
        (starts["player_name"] == resolved_pitcher)
        & (pd.to_datetime(starts["game_date"]) < pd.to_datetime(cutoff_date))
    ].sort_values("game_date")
    resolved_pitcher_team = (
        str(pitcher_team).upper()
        if pitcher_team is not None
        else (str(history.iloc[-1]["pitcher_team"]).upper() if not history.empty else None)
    )

    resolved_lineup_context = lineup_context
    if lineup_features_selected and resolved_lineup_context is None and resolved_pitcher_team is not None:
        resolved_lineup_context = build_matchup_lineup_context(
            starts=starts,
            pitcher=resolved_pitcher,
            pitcher_team=resolved_pitcher_team,
            opponent_team=opponent_team,
            game_date=resolved_matchup_date,
            home_start=bool(home_start),
        )
    if resolved_lineup_context is None:
        resolved_lineup_context = build_fallback_lineup_context("Lineup context was not requested for this spec.")

    lineup_overrides = resolved_lineup_context.overrides if resolved_lineup_context.available else None
    weather_context = (
        build_matchup_weather_context(
            pitcher_team=resolved_pitcher_team or "",
            opponent_team=opponent_team,
            game_date=resolved_matchup_date,
            home_start=bool(home_start),
        )
        if weather_features_selected and resolved_pitcher_team is not None
        else None
    )
    feature_row = build_prediction_feature_row(
        starts=starts,
        pitcher=resolved_pitcher,
        opponent_team=opponent_team,
        cutoff_date=cutoff_date,
        home_start=home_start,
        pitcher_hand=pitcher_hand,
        lineup_matchup_overrides=lineup_overrides,
        weather_matchup_overrides=(weather_context.feature_values if weather_context is not None else None),
    )
    feature_row = feature_row.loc[:, expected_features]
    lineup_values = lineup_feature_values(feature_row.to_dict(orient="records")[0])
    weather_values = {
        feature_name: float(feature_row.iloc[0][feature_name])
        for feature_name in WEATHER_FEATURES
        if feature_name in feature_row.columns and pd.notna(feature_row.iloc[0][feature_name])
    }
    return {
        "resolved_pitcher": resolved_pitcher,
        "resolved_pitcher_team": resolved_pitcher_team,
        "resolved_matchup_date": resolved_matchup_date,
        "feature_row": feature_row,
        "lineup_context": resolved_lineup_context,
        "lineup_values": lineup_values,
        "weather_context": weather_context,
        "weather_values": weather_values,
    }


def predict_matchup(
    starts: pd.DataFrame,
    model: object,
    metadata: dict,
    pitcher: str,
    opponent_team: str,
    cutoff_date: pd.Timestamp,
    home_start: int,
    matchup_date: pd.Timestamp | None = None,
    pitcher_team: str | None = None,
    pitcher_hand: str | None = None,
    lineup_context: LineupContext | None = None,
    prepared_inputs: dict | None = None,
) -> dict:
    prepared = prepared_inputs or prepare_matchup_prediction_inputs(
        starts=starts,
        metadata=metadata,
        pitcher=pitcher,
        opponent_team=opponent_team,
        cutoff_date=cutoff_date,
        home_start=home_start,
        matchup_date=matchup_date,
        pitcher_team=pitcher_team,
        pitcher_hand=pitcher_hand,
        lineup_context=lineup_context,
    )
    feature_row = prepared["feature_row"]
    prediction = float(
        predict_with_model(
            model=model,
            model_type=str(metadata.get("model_type", DEFAULT_MODEL_TYPE)),
            features=feature_row,
        )[0]
    )
    resolved_pitcher = str(prepared["resolved_pitcher"])
    resolved_pitcher_team = prepared["resolved_pitcher_team"]
    resolved_matchup_date = prepared["resolved_matchup_date"]
    resolved_lineup_context = prepared["lineup_context"]
    lineup_values = dict(prepared["lineup_values"])
    weather_context = prepared["weather_context"]
    weather_values = dict(prepared["weather_values"])
    return {
        "pitcher": resolved_pitcher,
        "pitcher_team": resolved_pitcher_team,
        "opponent_team": opponent_team.upper(),
        "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "home_start": bool(home_start),
        "predicted_strikeouts": prediction,
        "common_line_probabilities": build_common_line_probabilities(prediction),
        "feature_row": feature_row.to_dict(orient="records")[0],
        "lineup": {
            "available": bool(resolved_lineup_context.available),
            "status": resolved_lineup_context.status,
            "source": resolved_lineup_context.source,
            "message": resolved_lineup_context.message,
            "is_official": bool(resolved_lineup_context.is_official),
            "official_last_checked_at": resolved_lineup_context.official_last_checked_at,
            "official_last_check_result": resolved_lineup_context.official_last_check_result,
            "derived_from_game_pk": resolved_lineup_context.derived_from_game_pk,
            "derived_from_pitcher_hand": resolved_lineup_context.derived_from_pitcher_hand,
            "replacement_count": int(resolved_lineup_context.replacement_count),
            "replacement_details": list(resolved_lineup_context.replacement_details),
            "hitters": resolved_lineup_context.hitters,
            "used_lineup_features": bool(lineup_values),
            "lineup_feature_count": len(lineup_values),
            "lineup_feature_values": lineup_values,
        },
        "weather": {
            "available": bool(weather_context.available) if weather_context is not None else False,
            "source": (weather_context.source if weather_context is not None else "not_requested"),
            "message": (
                weather_context.message
                if weather_context is not None
                else "Weather context was not requested for this spec."
            ),
            "scheduled_start": (weather_context.scheduled_start if weather_context is not None else None),
            "venue_name": (weather_context.venue_name if weather_context is not None else None),
            "roof_type": (weather_context.roof_type if weather_context is not None else None),
            "weather_feature_count": len(weather_values),
            "weather_feature_values": weather_values,
        },
        "model_metrics": metadata.get("metrics", {}),
    }
