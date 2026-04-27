from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from k_machine.config import ATS_EDGE_BUCKETS, DEFAULT_MODEL_TYPE, MODEL_CATALOG, PREDICTION_ARCHIVE_PATH
from k_machine.odds.market import summarize_market_frame
from k_machine.odds.cache import load_selected_lines
from k_machine.odds.service import (
    compare_prediction_to_line,
    lookup_actual_strikeouts,
    normalize_game_day,
    normalize_pitcher_key,
    normalize_team_code,
)
from k_machine.predict.service import predict_matchup, prepare_matchup_prediction_inputs


WINDOW_DEFINITIONS = [
    {"key": "last_7_days", "label": "Last 7 Days", "days": 7},
    {"key": "last_30_days", "label": "Last 30 Days", "days": 30},
    {"key": "last_100_predictions", "label": "Last 100 Predictions", "count": 100},
]


def _archive_timestamp(value: pd.Timestamp | None = None) -> pd.Timestamp:
    timestamp = pd.to_datetime(value or pd.Timestamp.utcnow())
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _read_payload_rows(path: Path, payload_key: str) -> list[dict]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get(payload_key, [])


def _write_payload_rows(path: Path, payload_key: str, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        payload_key: rows,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _archive_sort_key(row: dict) -> tuple[str, str]:
    return (
        str(row.get("requested_at", "")),
        str(row.get("archive_id", "")),
    )


def load_prediction_archive(path: Path = PREDICTION_ARCHIVE_PATH) -> list[dict]:
    return sorted(_read_payload_rows(path, "rows"), key=_archive_sort_key)


def save_prediction_archive(rows: list[dict], path: Path = PREDICTION_ARCHIVE_PATH) -> None:
    _write_payload_rows(path, "rows", sorted(rows, key=_archive_sort_key))


def strikeout_bucket(value: float | int | None) -> str | None:
    if value is None or pd.isna(value):
        return None
    numeric_value = float(value)
    if numeric_value <= 2.0:
        return "0-2"
    if numeric_value <= 4.0:
        return "3-4"
    if numeric_value <= 6.0:
        return "5-6"
    if numeric_value <= 8.0:
        return "7-8"
    return "9+"


def classify_edge_bucket(predicted_edge: float | None) -> str | None:
    if predicted_edge is None or pd.isna(predicted_edge):
        return None
    absolute_edge = abs(float(predicted_edge))
    for bucket in ATS_EDGE_BUCKETS:
        min_exclusive = float(bucket["min_exclusive"])
        max_inclusive = bucket["max_inclusive"]
        if absolute_edge <= min_exclusive:
            continue
        if max_inclusive is None or absolute_edge <= float(max_inclusive):
            return str(bucket["label"])
    return None


def _feature_snapshot_meta(feature_row: dict) -> dict[str, object]:
    total_features = len(feature_row)
    missing_feature_count = sum(1 for value in feature_row.values() if pd.isna(value))
    return {
        "feature_count": total_features,
        "missing_feature_count": missing_feature_count,
        "present_feature_count": total_features - missing_feature_count,
    }


def _matchup_id(game_date: str, pitcher: str, opponent_team: str, home_start: bool) -> str:
    normalized_game_date = normalize_game_day(pd.to_datetime(game_date)).strftime("%Y-%m-%d")
    return "|".join(
        [
            normalized_game_date,
            normalize_pitcher_key(pitcher),
            normalize_team_code(opponent_team),
            str(int(bool(home_start))),
        ]
    )


def _line_matchup_map(selected_lines: list[dict] | None = None) -> dict[str, dict]:
    lines = selected_lines if selected_lines is not None else load_selected_lines()
    return {
        _matchup_id(
            str(line.get("game_date", "")),
            str(line.get("pitcher", "")),
            str(line.get("opponent_team", "")),
            bool(line.get("home_start")),
        ): line
        for line in lines
    }


def _archive_rows_by_spec_matchup(rows: Sequence[dict]) -> dict[tuple[str, str], dict]:
    latest_rows: dict[tuple[str, str], dict] = {}
    for row in rows:
        spec_name = str(row.get("spec_name") or "").strip()
        if not spec_name:
            continue
        lineup = row.get("lineup") or {}
        lineup_status = str(lineup.get("status") or "").strip().lower()
        lineup_features_used = bool(lineup.get("used_lineup_features"))
        reusable_lineup = lineup_status in {"projected", "confirmed", "historical_actual"} or (
            lineup_status == "fallback" and not lineup_features_used
        )
        if not reusable_lineup:
            continue
        if row.get("predicted_strikeouts") is None:
            continue
        matchup_id = str(row.get("matchup_id") or "").strip() or _matchup_id(
            str(row.get("game_date", "")),
            str(row.get("pitcher", "")),
            str(row.get("opponent_team", "")),
            bool(row.get("home_start")),
        )
        row_key = (matchup_id, spec_name)
        existing = latest_rows.get(row_key)
        if existing is None or str(row.get("requested_at", "")) >= str(existing.get("requested_at", "")):
            latest_rows[row_key] = row
    return latest_rows


def _line_snapshot(line_comparison: dict | None) -> dict | None:
    if not line_comparison:
        return None
    if not line_comparison.get("available"):
        return {
            "available": False,
            "lookup_mode": line_comparison.get("lookup_mode"),
            "message": line_comparison.get("message"),
        }
    return {
        "available": True,
        "lookup_mode": line_comparison.get("lookup_mode"),
        "line": line_comparison.get("line"),
        "bookmaker_count": line_comparison.get("bookmaker_count"),
        "line_min": line_comparison.get("line_min"),
        "line_max": line_comparison.get("line_max"),
        "source": line_comparison.get("source"),
        "retrieved_at": line_comparison.get("retrieved_at"),
        "predicted_side": line_comparison.get("predicted_side"),
        "predicted_edge": line_comparison.get("predicted_edge"),
        "clear_line_probability": line_comparison.get("clear_line_probability"),
        "over_probability": line_comparison.get("over_probability"),
        "under_probability": line_comparison.get("under_probability"),
        "push_probability": line_comparison.get("push_probability"),
        "fair_over_price": line_comparison.get("fair_over_price"),
        "fair_under_price": line_comparison.get("fair_under_price"),
        "best_over_price": line_comparison.get("best_over_price"),
        "best_under_price": line_comparison.get("best_under_price"),
        "market_over_probability": line_comparison.get("market_over_probability"),
        "market_under_probability": line_comparison.get("market_under_probability"),
        "over_expected_value": line_comparison.get("over_expected_value"),
        "under_expected_value": line_comparison.get("under_expected_value"),
        "recommended_bet_side": line_comparison.get("recommended_bet_side"),
        "recommended_bet_price": line_comparison.get("recommended_bet_price"),
        "recommended_bet_ev": line_comparison.get("recommended_bet_ev"),
        "recommended_bet_outcome": line_comparison.get("recommended_bet_outcome"),
        "recommended_bet_roi": line_comparison.get("recommended_bet_roi"),
        "actual_over_hit": line_comparison.get("actual_over_hit"),
        "actual_side": line_comparison.get("actual_side"),
        "ats_outcome": line_comparison.get("ats_outcome"),
        "actual_strikeouts": line_comparison.get("actual_strikeouts"),
    }


def _archive_row(
    *,
    request_id: str,
    requested_at: pd.Timestamp,
    request_origin: str,
    prediction_kind: str,
    game_date: str,
    cutoff_date: str,
    pitcher: str,
    pitcher_team: str | None,
    opponent_team: str,
    home_start: bool,
    spec_name: str,
    model_type: str,
    predicted_strikeouts: float | None,
    prediction_error: str | None,
    feature_row: dict,
    model_metrics: dict,
    lineup: dict,
    line_comparison: dict | None,
    request_context: dict,
    game_pk: int | None = None,
    slate_row_id: str | None = None,
) -> dict:
    normalized_requested_at = _archive_timestamp(requested_at)
    resolved_pitcher_team = normalize_team_code(pitcher_team or "") or None
    normalized_opponent = normalize_team_code(opponent_team)
    matchup_id = _matchup_id(game_date, pitcher, normalized_opponent, home_start)
    line_snapshot = _line_snapshot(line_comparison)
    return {
        "archive_id": uuid4().hex,
        "request_id": request_id,
        "requested_at": normalized_requested_at.isoformat(),
        "request_origin": request_origin,
        "prediction_kind": prediction_kind,
        "request_context": request_context,
        "game_pk": game_pk,
        "slate_row_id": slate_row_id,
        "matchup_id": matchup_id,
        "game_date": normalize_game_day(pd.to_datetime(game_date)).strftime("%Y-%m-%d"),
        "cutoff_date": pd.to_datetime(cutoff_date).strftime("%Y-%m-%d"),
        "pitcher": pitcher,
        "pitcher_team": resolved_pitcher_team,
        "opponent_team": normalized_opponent,
        "home_start": bool(home_start),
        "spec_name": spec_name,
        "model_type": model_type,
        "model_label": MODEL_CATALOG.get(model_type, {}).get("label", model_type),
        "predicted_strikeouts": (float(predicted_strikeouts) if predicted_strikeouts is not None else None),
        "prediction_error": prediction_error,
        "feature_row": feature_row,
        "feature_snapshot_meta": _feature_snapshot_meta(feature_row),
        "model_metrics": model_metrics,
        "lineup": lineup,
        "line_context": line_snapshot,
        "line_requested": bool(request_context.get("compare_to_line_requested")),
        "line_available": bool(line_snapshot and line_snapshot.get("available")),
        "line": line_snapshot.get("line") if line_snapshot else None,
        "predicted_side": line_snapshot.get("predicted_side") if line_snapshot else None,
        "predicted_edge": line_snapshot.get("predicted_edge") if line_snapshot else None,
        "clear_line_probability": line_snapshot.get("clear_line_probability") if line_snapshot else None,
        "over_probability": line_snapshot.get("over_probability") if line_snapshot else None,
        "under_probability": line_snapshot.get("under_probability") if line_snapshot else None,
        "push_probability": line_snapshot.get("push_probability") if line_snapshot else None,
        "fair_over_price": line_snapshot.get("fair_over_price") if line_snapshot else None,
        "fair_under_price": line_snapshot.get("fair_under_price") if line_snapshot else None,
        "best_over_price": line_snapshot.get("best_over_price") if line_snapshot else None,
        "best_under_price": line_snapshot.get("best_under_price") if line_snapshot else None,
        "market_over_probability": line_snapshot.get("market_over_probability") if line_snapshot else None,
        "market_under_probability": line_snapshot.get("market_under_probability") if line_snapshot else None,
        "over_expected_value": line_snapshot.get("over_expected_value") if line_snapshot else None,
        "under_expected_value": line_snapshot.get("under_expected_value") if line_snapshot else None,
        "recommended_bet_side": line_snapshot.get("recommended_bet_side") if line_snapshot else None,
        "recommended_bet_price": line_snapshot.get("recommended_bet_price") if line_snapshot else None,
        "recommended_bet_ev": line_snapshot.get("recommended_bet_ev") if line_snapshot else None,
        "edge_bucket": classify_edge_bucket(line_snapshot.get("predicted_edge") if line_snapshot else None),
        "actual_strikeouts": None,
        "actual_bucket": None,
        "prediction_signed_error": None,
        "prediction_abs_error": None,
        "prediction_squared_error": None,
        "actual_over_hit": None,
        "actual_side": line_snapshot.get("actual_side") if line_snapshot else None,
        "ats_outcome": line_snapshot.get("ats_outcome") if line_snapshot else None,
        "recommended_bet_outcome": None,
        "recommended_bet_roi": None,
        "realized_edge": None,
        "settlement_status": "pending",
        "settled_at": None,
    }


def build_single_prediction_archive_rows(
    *,
    results: list[dict],
    pitcher: str,
    opponent_team: str,
    cutoff_date: pd.Timestamp,
    home_start: bool,
    compare_to_line_requested: bool,
    developer_mode: bool,
    request_origin: str,
    requested_at: pd.Timestamp | None = None,
) -> list[dict]:
    timestamp = _archive_timestamp(requested_at)
    request_id = f"single_{timestamp.strftime('%Y%m%dT%H%M%S%fZ')}_{uuid4().hex[:8]}"
    rows: list[dict] = []
    for result in results:
        lineup = result.get("lineup", {}) or {}
        rows.append(
            _archive_row(
                request_id=request_id,
                requested_at=timestamp,
                request_origin=request_origin,
                prediction_kind="single_matchup",
                game_date=pd.to_datetime(cutoff_date).strftime("%Y-%m-%d"),
                cutoff_date=pd.to_datetime(cutoff_date).strftime("%Y-%m-%d"),
                pitcher=str(result.get("pitcher") or pitcher),
                pitcher_team=result.get("pitcher_team"),
                opponent_team=str(result.get("opponent_team") or opponent_team),
                home_start=bool(home_start),
                spec_name=str(result.get("spec_name", "active")),
                model_type=str(result.get("model_type", DEFAULT_MODEL_TYPE)),
                predicted_strikeouts=result.get("predicted_strikeouts"),
                prediction_error=result.get("error"),
                feature_row=result.get("feature_row", {}) or {},
                model_metrics=result.get("model_metrics", {}) or {},
                lineup={
                    "status": lineup.get("status"),
                    "source": lineup.get("source"),
                    "message": lineup.get("message"),
                    "is_official": bool(lineup.get("is_official")),
                    "official_last_checked_at": lineup.get("official_last_checked_at"),
                    "official_last_check_result": lineup.get("official_last_check_result"),
                    "derived_from_game_pk": lineup.get("derived_from_game_pk"),
                    "derived_from_pitcher_hand": lineup.get("derived_from_pitcher_hand"),
                    "replacement_count": int(lineup.get("replacement_count", 0)),
                    "used_lineup_features": bool(lineup.get("used_lineup_features")),
                    "lineup_feature_count": int(lineup.get("lineup_feature_count", 0)),
                },
                line_comparison=result.get("line_comparison"),
                request_context={
                    "compare_to_line_requested": bool(compare_to_line_requested),
                    "developer_mode": bool(developer_mode),
                },
            )
        )
    return rows


def build_slate_prediction_archive_rows(
    *,
    slate_result: dict,
    request_origin: str,
    requested_at: pd.Timestamp | None = None,
) -> list[dict]:
    if not slate_result.get("selected_date"):
        return []
    timestamp = _archive_timestamp(requested_at)
    request_id = f"slate_{timestamp.strftime('%Y%m%dT%H%M%S%fZ')}_{uuid4().hex[:8]}"
    selected_date = str(slate_result.get("selected_date"))
    rows: list[dict] = []
    for slate_row in slate_result.get("rows", []):
        for spec_name in slate_result.get("selected_spec_names", []):
            detail = slate_row.get("projection_details", {}).get(spec_name) or {}
            rows.append(
                _archive_row(
                    request_id=request_id,
                    requested_at=timestamp,
                    request_origin=request_origin,
                    prediction_kind="slate",
                    game_date=str(slate_row.get("game_date") or selected_date),
                    cutoff_date=str(slate_row.get("cutoff_date") or slate_result.get("cutoff_date") or selected_date),
                    pitcher=str(slate_row.get("pitcher") or "TBD"),
                    pitcher_team=slate_row.get("pitcher_team"),
                    opponent_team=str(slate_row.get("opponent_team") or ""),
                    home_start=bool(slate_row.get("home_start")),
                    spec_name=spec_name,
                    model_type=str(detail.get("model_type", DEFAULT_MODEL_TYPE)),
                    predicted_strikeouts=slate_row.get("projections", {}).get(spec_name),
                    prediction_error=detail.get("error"),
                    feature_row=detail.get("feature_row", {}) or {},
                    model_metrics=detail.get("model_metrics", {}) or {},
                    lineup={
                        "status": detail.get("lineup_status"),
                        "source": detail.get("lineup_source"),
                        "message": detail.get("lineup_message"),
                        "is_official": bool(detail.get("lineup_is_official")),
                        "official_last_check_result": detail.get("official_last_check_result"),
                        "replacement_count": int(detail.get("replacement_count", 0)),
                        "used_lineup_features": bool(detail.get("used_lineup_features")),
                        "lineup_feature_count": int(detail.get("lineup_feature_count", 0)),
                    },
                    line_comparison=slate_row.get("line_comparisons", {}).get(spec_name),
                    request_context={
                        "compare_to_line_requested": bool(slate_result.get("compare_to_line")),
                        "requested_date": slate_result.get("requested_date"),
                        "selected_date": slate_result.get("selected_date"),
                        "used_fallback_date": bool(slate_result.get("used_fallback_date")),
                    },
                    game_pk=slate_row.get("game_pk"),
                    slate_row_id=slate_row.get("row_id"),
                )
            )
    return rows


def backfill_prediction_archive_rows_for_lines(
    *,
    starts: pd.DataFrame,
    model_bundles: dict[str, tuple[object, dict]],
    spec_names: Sequence[str],
    selected_lines: Sequence[dict] | None = None,
    rows: Sequence[dict] | None = None,
    requested_at: pd.Timestamp | None = None,
) -> tuple[list[dict], dict[str, int]]:
    available_rows = list(rows) if rows is not None else load_prediction_archive()
    available_lines = list(selected_lines) if selected_lines is not None else load_selected_lines()
    archive_rows = _archive_rows_by_spec_matchup(available_rows)
    prepared_prediction_inputs_cache: dict[tuple, dict | None] = {}
    timestamp = _archive_timestamp(requested_at)
    request_id = f"leaderboard_{timestamp.strftime('%Y%m%dT%H%M%S%fZ')}_{uuid4().hex[:8]}"
    new_rows: list[dict] = []
    counts = {
        "eligible_matchups": 0,
        "created_rows": 0,
        "reused_rows": 0,
        "prediction_errors": 0,
    }

    for line in available_lines:
        game_date = normalize_game_day(pd.to_datetime(line["game_date"]))
        actual_strikeouts = lookup_actual_strikeouts(
            starts=starts,
            pitcher=str(line["pitcher"]),
            opponent_team=str(line["opponent_team"]),
            game_date=game_date,
            home_start=bool(line["home_start"]),
        )
        if actual_strikeouts is None:
            continue
        counts["eligible_matchups"] += 1
        matchup_id = _matchup_id(
            str(line["game_date"]),
            str(line["pitcher"]),
            str(line["opponent_team"]),
            bool(line["home_start"]),
        )
        cutoff_date = game_date - pd.Timedelta(days=1)
        for spec_name in spec_names:
            if (matchup_id, str(spec_name)) in archive_rows:
                counts["reused_rows"] += 1
                continue
            model_bundle = model_bundles.get(str(spec_name))
            if model_bundle is None:
                counts["prediction_errors"] += 1
                continue
            model, metadata = model_bundle
            expected_features = tuple(str(feature) for feature in metadata.get("features", []))
            prepared_inputs_key = (
                expected_features,
                str(line["pitcher"]),
                str(line["opponent_team"]),
                bool(line["home_start"]),
                game_date.strftime("%Y-%m-%d"),
            )
            try:
                prepared_inputs = prepared_prediction_inputs_cache.get(prepared_inputs_key)
                if prepared_inputs_key not in prepared_prediction_inputs_cache:
                    prepared_inputs = prepare_matchup_prediction_inputs(
                        starts=starts,
                        metadata=metadata,
                        pitcher=str(line["pitcher"]),
                        opponent_team=str(line["opponent_team"]),
                        cutoff_date=cutoff_date,
                        home_start=1 if bool(line["home_start"]) else 0,
                        matchup_date=game_date,
                    )
                    prepared_prediction_inputs_cache[prepared_inputs_key] = prepared_inputs
                prediction = predict_matchup(
                    starts=starts,
                    model=model,
                    metadata=metadata,
                    pitcher=str(line["pitcher"]),
                    opponent_team=str(line["opponent_team"]),
                    cutoff_date=cutoff_date,
                    home_start=1 if bool(line["home_start"]) else 0,
                    matchup_date=game_date,
                    prepared_inputs=prepared_inputs,
                )
            except Exception:
                counts["prediction_errors"] += 1
                continue

            predicted_strikeouts = prediction.get("predicted_strikeouts")
            line_comparison = (
                compare_prediction_to_line(
                    predicted_strikeouts=float(predicted_strikeouts),
                    line_summary=dict(line),
                    actual_strikeouts=float(actual_strikeouts),
                )
                if predicted_strikeouts is not None
                else None
            )
            new_row = _archive_row(
                request_id=request_id,
                requested_at=timestamp,
                request_origin="leaderboard_sync",
                prediction_kind="leaderboard_backfill",
                game_date=game_date.strftime("%Y-%m-%d"),
                cutoff_date=cutoff_date.strftime("%Y-%m-%d"),
                pitcher=str(prediction.get("pitcher") or line["pitcher"]),
                pitcher_team=prediction.get("pitcher_team"),
                opponent_team=str(prediction.get("opponent_team") or line["opponent_team"]),
                home_start=bool(line["home_start"]),
                spec_name=str(spec_name),
                model_type=str(metadata.get("model_type", DEFAULT_MODEL_TYPE)),
                predicted_strikeouts=predicted_strikeouts,
                prediction_error=None,
                feature_row=prediction.get("feature_row", {}) or {},
                model_metrics=prediction.get("model_metrics", {}) or {},
                lineup=prediction.get("lineup", {}) or {},
                line_comparison=line_comparison,
                request_context={
                    "backfill_source": "leaderboard_saved_lines",
                    "matchup_id": matchup_id,
                },
            )
            new_rows.append(new_row)
            archive_rows[(matchup_id, str(spec_name))] = new_row
            counts["created_rows"] += 1

    return new_rows, counts


def _settle_row(
    row: dict,
    *,
    starts: pd.DataFrame,
    line_map: dict[str, dict],
) -> dict:
    settled = dict(row)
    matchup_key = _matchup_id(
        str(settled.get("game_date", "")),
        str(settled.get("pitcher", "")),
        str(settled.get("opponent_team", "")),
        bool(settled.get("home_start")),
    )
    line_summary = None
    line_context = settled.get("line_context") or {}
    if line_context.get("available"):
        line_summary = {
            "line": line_context.get("line"),
            "bookmaker_count": line_context.get("bookmaker_count"),
            "line_min": line_context.get("line_min"),
            "line_max": line_context.get("line_max"),
            "source": line_context.get("source"),
            "retrieved_at": line_context.get("retrieved_at"),
        }
    if line_summary is None:
        selected_line = line_map.get(matchup_key)
        if selected_line is not None:
            line_summary = selected_line
            settled["line_context"] = {
                "available": True,
                "lookup_mode": "selected_line_store",
                "line": selected_line.get("line"),
                "bookmaker_count": selected_line.get("bookmaker_count"),
                "line_min": selected_line.get("line_min"),
                "line_max": selected_line.get("line_max"),
                "source": selected_line.get("source"),
                "retrieved_at": selected_line.get("retrieved_at"),
            }

    actual_strikeouts = lookup_actual_strikeouts(
        starts=starts,
        pitcher=str(settled.get("pitcher", "")),
        opponent_team=str(settled.get("opponent_team", "")),
        game_date=pd.to_datetime(settled.get("game_date")),
        home_start=bool(settled.get("home_start")),
    )
    if actual_strikeouts is not None:
        settled["actual_strikeouts"] = float(actual_strikeouts)
        settled["actual_bucket"] = strikeout_bucket(actual_strikeouts)

    predicted_strikeouts = settled.get("predicted_strikeouts")
    if predicted_strikeouts is not None and actual_strikeouts is not None:
        signed_error = float(predicted_strikeouts) - float(actual_strikeouts)
        settled["prediction_signed_error"] = signed_error
        settled["prediction_abs_error"] = abs(signed_error)
        settled["prediction_squared_error"] = signed_error**2

    if predicted_strikeouts is not None and line_summary is not None:
        comparison = compare_prediction_to_line(
            predicted_strikeouts=float(predicted_strikeouts),
            line_summary=line_summary,
            actual_strikeouts=(float(actual_strikeouts) if actual_strikeouts is not None else None),
        )
        if comparison is not None:
            settled["line_available"] = True
            settled["line"] = comparison.get("line")
            settled["predicted_side"] = comparison.get("predicted_side")
            settled["predicted_edge"] = comparison.get("predicted_edge")
            settled["clear_line_probability"] = comparison.get("clear_line_probability")
            settled["over_probability"] = comparison.get("over_probability")
            settled["under_probability"] = comparison.get("under_probability")
            settled["push_probability"] = comparison.get("push_probability")
            settled["fair_over_price"] = comparison.get("fair_over_price")
            settled["fair_under_price"] = comparison.get("fair_under_price")
            settled["best_over_price"] = comparison.get("best_over_price")
            settled["best_under_price"] = comparison.get("best_under_price")
            settled["market_over_probability"] = comparison.get("market_over_probability")
            settled["market_under_probability"] = comparison.get("market_under_probability")
            settled["over_expected_value"] = comparison.get("over_expected_value")
            settled["under_expected_value"] = comparison.get("under_expected_value")
            settled["recommended_bet_side"] = comparison.get("recommended_bet_side")
            settled["recommended_bet_price"] = comparison.get("recommended_bet_price")
            settled["recommended_bet_ev"] = comparison.get("recommended_bet_ev")
            settled["edge_bucket"] = classify_edge_bucket(comparison.get("predicted_edge"))
            settled["actual_over_hit"] = comparison.get("actual_over_hit")
            settled["actual_side"] = comparison.get("actual_side")
            settled["ats_outcome"] = comparison.get("ats_outcome")
            settled["recommended_bet_outcome"] = comparison.get("recommended_bet_outcome")
            settled["recommended_bet_roi"] = comparison.get("recommended_bet_roi")
            settled["realized_edge"] = (
                float(actual_strikeouts) - float(comparison["line"])
                if actual_strikeouts is not None and comparison.get("line") is not None
                else None
            )
            settled["line_context"] = {
                **(settled.get("line_context") or {}),
                "available": True,
                "lookup_mode": (
                    settled.get("line_context", {}).get("lookup_mode") or "selected_line_store"
                ),
                "line": comparison.get("line"),
                "bookmaker_count": comparison.get("bookmaker_count"),
                "line_min": comparison.get("line_min"),
                "line_max": comparison.get("line_max"),
                "source": comparison.get("source"),
                "retrieved_at": comparison.get("retrieved_at"),
                "predicted_side": comparison.get("predicted_side"),
                "predicted_edge": comparison.get("predicted_edge"),
                "clear_line_probability": comparison.get("clear_line_probability"),
                "over_probability": comparison.get("over_probability"),
                "under_probability": comparison.get("under_probability"),
                "push_probability": comparison.get("push_probability"),
                "fair_over_price": comparison.get("fair_over_price"),
                "fair_under_price": comparison.get("fair_under_price"),
                "best_over_price": comparison.get("best_over_price"),
                "best_under_price": comparison.get("best_under_price"),
                "market_over_probability": comparison.get("market_over_probability"),
                "market_under_probability": comparison.get("market_under_probability"),
                "over_expected_value": comparison.get("over_expected_value"),
                "under_expected_value": comparison.get("under_expected_value"),
                "recommended_bet_side": comparison.get("recommended_bet_side"),
                "recommended_bet_price": comparison.get("recommended_bet_price"),
                "recommended_bet_ev": comparison.get("recommended_bet_ev"),
                "recommended_bet_outcome": comparison.get("recommended_bet_outcome"),
                "recommended_bet_roi": comparison.get("recommended_bet_roi"),
                "actual_over_hit": comparison.get("actual_over_hit"),
                "actual_side": comparison.get("actual_side"),
                "ats_outcome": comparison.get("ats_outcome"),
                "actual_strikeouts": comparison.get("actual_strikeouts"),
            }

    if actual_strikeouts is not None:
        settled["settlement_status"] = "settled"
        settled["settled_at"] = settled.get("settled_at") or _archive_timestamp().isoformat()
    else:
        settled["settlement_status"] = "pending"
    return settled


def settle_prediction_archive_rows(
    *,
    starts: pd.DataFrame,
    rows: list[dict] | None = None,
    path: Path | None = None,
) -> list[dict]:
    target_rows = [dict(row) for row in (rows if rows is not None else load_prediction_archive(path or PREDICTION_ARCHIVE_PATH))]
    line_map = _line_matchup_map()
    settled_rows = [_settle_row(row, starts=starts, line_map=line_map) for row in target_rows]
    if rows is None:
        save_prediction_archive(settled_rows, path or PREDICTION_ARCHIVE_PATH)
    return settled_rows


def persist_prediction_archive_rows(
    *,
    starts: pd.DataFrame,
    new_rows: list[dict],
    path: Path = PREDICTION_ARCHIVE_PATH,
) -> dict[str, int]:
    existing_rows = load_prediction_archive(path)
    combined_rows = existing_rows + new_rows
    settled_rows = settle_prediction_archive_rows(starts=starts, rows=combined_rows)
    save_prediction_archive(settled_rows, path)
    pending_rows = sum(1 for row in settled_rows if row.get("settlement_status") != "settled")
    return {
        "new_rows": len(new_rows),
        "total_rows": len(settled_rows),
        "pending_rows": pending_rows,
        "settled_rows": len(settled_rows) - pending_rows,
    }


def _summary_frame(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["requested_at"] = pd.to_datetime(frame["requested_at"], utc=True, errors="coerce")
    frame["game_date"] = pd.to_datetime(frame["game_date"], errors="coerce")
    frame["predicted_strikeouts"] = pd.to_numeric(frame["predicted_strikeouts"], errors="coerce")
    frame["actual_strikeouts"] = pd.to_numeric(frame["actual_strikeouts"], errors="coerce")
    frame["prediction_abs_error"] = pd.to_numeric(frame["prediction_abs_error"], errors="coerce")
    frame["prediction_signed_error"] = pd.to_numeric(frame["prediction_signed_error"], errors="coerce")
    frame["predicted_edge"] = pd.to_numeric(frame["predicted_edge"], errors="coerce")
    frame["over_probability"] = pd.to_numeric(frame.get("over_probability"), errors="coerce")
    frame["under_probability"] = pd.to_numeric(frame.get("under_probability"), errors="coerce")
    frame["over_expected_value"] = pd.to_numeric(frame.get("over_expected_value"), errors="coerce")
    frame["under_expected_value"] = pd.to_numeric(frame.get("under_expected_value"), errors="coerce")
    frame["recommended_bet_ev"] = pd.to_numeric(frame.get("recommended_bet_ev"), errors="coerce")
    frame["recommended_bet_roi"] = pd.to_numeric(frame.get("recommended_bet_roi"), errors="coerce")
    frame["realized_edge"] = pd.to_numeric(frame.get("realized_edge"), errors="coerce")
    return frame


def _summarize_metrics(frame: pd.DataFrame) -> dict[str, object]:
    total_rows = int(len(frame))
    settled_rows = int(frame["actual_strikeouts"].notna().sum()) if not frame.empty else 0
    valid = frame[frame["predicted_strikeouts"].notna() & frame["actual_strikeouts"].notna()].copy() if not frame.empty else frame
    summary: dict[str, object] = {
        "total_rows": total_rows,
        "settled_rows": settled_rows,
        "pending_rows": total_rows - settled_rows,
        "completed_predictions": int(len(valid)),
        "prediction_failures": int(frame["prediction_error"].notna().sum()) if not frame.empty else 0,
        "mae": None,
        "rmse": None,
        "r2": None,
        "mean_signed_error": None,
        "bucket_accuracy": None,
        "line_coverage": 0.0,
        "line_available_rows": 0,
        "graded_bets": 0,
        "wins": 0,
        "losses": 0,
        "pushes": 0,
        "win_rate": None,
        "avg_predicted_edge": None,
        "market_rows": 0,
        "market_calibration_rows": 0,
        "market_brier_score": None,
        "market_log_loss": None,
        "avg_over_probability": None,
        "actual_over_rate": None,
        "positive_ev_rows": 0,
        "avg_over_ev": None,
        "avg_under_ev": None,
        "recommended_bets": 0,
        "recommended_pending": 0,
        "recommended_wins": 0,
        "recommended_losses": 0,
        "recommended_pushes": 0,
        "recommended_win_rate": None,
        "recommended_roi": None,
        "avg_recommended_ev": None,
        "avg_realized_edge": None,
        "market_calibration_buckets": [],
    }
    if valid.empty:
        return summary

    y_true = valid["actual_strikeouts"].astype(float)
    y_pred = valid["predicted_strikeouts"].astype(float)
    summary["mae"] = float(mean_absolute_error(y_true, y_pred))
    summary["rmse"] = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    summary["r2"] = float(r2_score(y_true, y_pred)) if len(valid) >= 2 else None
    summary["mean_signed_error"] = float(valid["prediction_signed_error"].mean())
    bucket_hits = (
        valid.apply(
            lambda row: strikeout_bucket(row["predicted_strikeouts"]) == strikeout_bucket(row["actual_strikeouts"]),
            axis=1,
        )
        if not valid.empty
        else pd.Series(dtype=bool)
    )
    summary["bucket_accuracy"] = float(bucket_hits.mean()) if not bucket_hits.empty else None

    line_rows = valid[valid["line_available"].fillna(False)].copy()
    summary["line_available_rows"] = int(len(line_rows))
    summary["line_coverage"] = float(len(line_rows) / len(valid)) if len(valid) else 0.0
    if line_rows.empty:
        return summary

    wins = int((line_rows["ats_outcome"] == "win").sum())
    losses = int((line_rows["ats_outcome"] == "loss").sum())
    pushes = int((line_rows["ats_outcome"] == "push").sum())
    graded = wins + losses
    summary.update(
        {
            "graded_bets": graded,
            "wins": wins,
            "losses": losses,
            "pushes": pushes,
            "win_rate": float(wins / graded) if graded else None,
            "avg_predicted_edge": float(line_rows["predicted_edge"].dropna().mean())
            if line_rows["predicted_edge"].notna().any()
            else None,
        }
    )
    market_summary = summarize_market_frame(line_rows.reset_index(drop=True))
    summary.update(
        {
            "market_rows": int(market_summary["market_rows"]),
            "market_calibration_rows": int(market_summary["calibration_rows"]),
            "market_brier_score": market_summary["brier_score"],
            "market_log_loss": market_summary["log_loss"],
            "avg_over_probability": market_summary["avg_over_probability"],
            "actual_over_rate": market_summary["actual_over_rate"],
            "positive_ev_rows": int(market_summary["positive_ev_rows"]),
            "avg_over_ev": market_summary["avg_over_ev"],
            "avg_under_ev": market_summary["avg_under_ev"],
            "recommended_bets": int(market_summary["recommended_bets"]),
            "recommended_pending": int(market_summary["recommended_pending"]),
            "recommended_wins": int(market_summary["recommended_wins"]),
            "recommended_losses": int(market_summary["recommended_losses"]),
            "recommended_pushes": int(market_summary["recommended_pushes"]),
            "recommended_win_rate": market_summary["recommended_win_rate"],
            "recommended_roi": market_summary["recommended_roi"],
            "avg_recommended_ev": market_summary["avg_recommended_ev"],
            "avg_realized_edge": market_summary["avg_realized_edge"],
            "market_calibration_buckets": market_summary["calibration_buckets"],
        }
    )
    return summary


def _group_summary(frame: pd.DataFrame, keys: Sequence[str]) -> list[dict]:
    if frame.empty:
        return []
    rows: list[dict] = []
    grouped = frame.groupby(list(keys), dropna=False, sort=True)
    for group_key, group_frame in grouped:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        entry = {key: value for key, value in zip(keys, group_key, strict=True)}
        entry.update(_summarize_metrics(group_frame.reset_index(drop=True)))
        rows.append(entry)
    rows.sort(key=lambda item: (-int(item["completed_predictions"]), str(tuple(item.get(key) for key in keys))))
    return rows


def _serialize_group_rows(rows: list[dict]) -> list[dict]:
    serialized: list[dict] = []
    for row in rows:
        entry = dict(row)
        for key, value in entry.items():
            if isinstance(value, pd.Timestamp):
                entry[key] = value.strftime("%Y-%m-%d")
        serialized.append(entry)
    return serialized


def _bucket_performance(frame: pd.DataFrame) -> list[dict]:
    line_rows = frame[frame["line_available"].fillna(False)].copy()
    if line_rows.empty:
        return []
    return _group_summary(line_rows, ["spec_name", "edge_bucket", "predicted_side"])


def _window_rows(frame: pd.DataFrame, window: dict) -> pd.DataFrame:
    if frame.empty:
        return frame
    if "count" in window:
        ordered = frame.sort_values("requested_at", ascending=False)
        return ordered.head(int(window["count"])).reset_index(drop=True)
    as_of_date = frame["game_date"].max()
    if pd.isna(as_of_date):
        return frame.iloc[0:0]
    start = pd.to_datetime(as_of_date).normalize() - pd.Timedelta(days=int(window["days"]) - 1)
    mask = frame["game_date"].dt.normalize().between(start, pd.to_datetime(as_of_date).normalize())
    return frame.loc[mask].reset_index(drop=True)


def build_prediction_archive_review(
    archive_rows: list[dict],
    *,
    date_from: pd.Timestamp | None = None,
    date_to: pd.Timestamp | None = None,
    pitcher: str | None = None,
    opponent_team: str | None = None,
    spec_name: str | None = None,
) -> dict[str, object]:
    frame = _summary_frame(archive_rows)
    if frame.empty:
        return {
            "generated_at": _archive_timestamp().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "filters": {
                "date_from": None,
                "date_to": None,
                "pitcher": pitcher,
                "opponent_team": normalize_team_code(opponent_team) if opponent_team else None,
                "spec_name": spec_name,
            },
            "row_count": 0,
            "rows": [],
            "summary": {
                "overall": _summarize_metrics(frame),
                "by_spec": [],
                "by_game_date": [],
                "by_pitcher": [],
                "by_prediction_kind": [],
                "by_market_context": [],
                "by_slate_date": [],
                "recent_windows": [],
            },
        }

    filtered = frame.copy()
    if date_from is not None:
        filtered = filtered[filtered["game_date"] >= pd.to_datetime(date_from).normalize()]
    if date_to is not None:
        filtered = filtered[filtered["game_date"] <= pd.to_datetime(date_to).normalize()]
    if pitcher:
        filtered = filtered[filtered["pitcher"] == pitcher]
    if opponent_team:
        filtered = filtered[filtered["opponent_team"] == normalize_team_code(opponent_team)]
    if spec_name:
        filtered = filtered[filtered["spec_name"] == spec_name]
    filtered = filtered.sort_values(["requested_at", "game_date", "spec_name"], ascending=[False, False, True]).reset_index(drop=True)

    summary = {
        "overall": _summarize_metrics(filtered),
        "by_spec": _group_summary(filtered, ["spec_name"]),
        "by_game_date": _serialize_group_rows(_group_summary(filtered, ["game_date"])),
        "by_pitcher": _group_summary(filtered, ["spec_name", "pitcher"]),
        "by_prediction_kind": _group_summary(filtered, ["prediction_kind"]),
        "by_market_context": _bucket_performance(filtered),
        "by_slate_date": _serialize_group_rows(
            _group_summary(filtered[filtered["prediction_kind"] == "slate"], ["game_date"])
        ),
        "recent_windows": [],
    }
    for window in WINDOW_DEFINITIONS:
        window_frame = _window_rows(filtered, window)
        summary["recent_windows"].append(
            {
                "key": str(window["key"]),
                "label": str(window["label"]),
                "summary": _summarize_metrics(window_frame),
            }
        )

    rows = filtered.to_dict(orient="records")
    for row in rows:
        if pd.notna(row.get("requested_at")):
            row["requested_at"] = pd.to_datetime(row["requested_at"]).strftime("%Y-%m-%dT%H:%M:%SZ")
        if pd.notna(row.get("game_date")):
            row["game_date"] = pd.to_datetime(row["game_date"]).strftime("%Y-%m-%d")
    return {
        "generated_at": _archive_timestamp().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "filters": {
            "date_from": (pd.to_datetime(date_from).strftime("%Y-%m-%d") if date_from is not None else None),
            "date_to": (pd.to_datetime(date_to).strftime("%Y-%m-%d") if date_to is not None else None),
            "pitcher": pitcher,
            "opponent_team": normalize_team_code(opponent_team) if opponent_team else None,
            "spec_name": spec_name,
        },
        "row_count": len(rows),
        "rows": rows,
        "summary": summary,
    }
