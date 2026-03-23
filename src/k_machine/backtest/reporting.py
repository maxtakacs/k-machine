from __future__ import annotations

import json
import re

import pandas as pd

from k_machine.config import BACKTEST_REPORT_DIR


def _slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-_.").lower() or "backtest"


def _saved_timestamp(saved_at: pd.Timestamp | None = None) -> pd.Timestamp:
    timestamp = pd.to_datetime(saved_at or pd.Timestamp.utcnow())
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _report_file_stem(backtest_result: dict, saved_at: pd.Timestamp) -> str:
    date_from = str(backtest_result.get("requested_date_from") or "unknown-start")
    date_to = str(backtest_result.get("requested_date_to") or date_from)
    spec_slug = _slugify("-".join(backtest_result.get("selected_spec_names", [])) or "active")
    return f"backtest_{date_from}_to_{date_to}_{saved_at.strftime('%Y%m%dT%H%M%SZ')}_{spec_slug}"


def build_backtest_report_payload(
    backtest_result: dict,
    saved_spec_lookup: dict[str, dict],
    *,
    saved_at: pd.Timestamp | None = None,
) -> dict:
    timestamp = _saved_timestamp(saved_at)
    stem = _report_file_stem(backtest_result, timestamp)
    return {
        "report_id": stem,
        "report_saved_at": timestamp.isoformat(),
        "requested_date_from": backtest_result.get("requested_date_from"),
        "requested_date_to": backtest_result.get("requested_date_to"),
        "selected_spec_names": list(backtest_result.get("selected_spec_names", [])),
        "saved_specs": {
            spec_name: saved_spec_lookup.get(spec_name, {})
            for spec_name in backtest_result.get("selected_spec_names", [])
        },
        "backtest_result": backtest_result,
    }


def build_backtest_export_frame(
    backtest_result: dict,
    *,
    saved_at: pd.Timestamp | None = None,
) -> pd.DataFrame:
    timestamp = _saved_timestamp(saved_at)
    rows: list[dict] = []
    for row in backtest_result.get("rows", []):
        feature_meta = row.get("feature_snapshot_meta", {}) or {}
        line_comparison = row.get("line_comparison", {}) or {}
        rows.append(
            {
                "report_saved_at": timestamp.isoformat(),
                "row_id": row.get("row_id"),
                "matchup_id": row.get("matchup_id"),
                "game_pk": row.get("game_pk"),
                "game_date": row.get("game_date"),
                "cutoff_date": row.get("cutoff_date"),
                "pitcher": row.get("pitcher"),
                "pitcher_id": row.get("pitcher_id"),
                "pitcher_team": row.get("pitcher_team"),
                "opponent_team": row.get("opponent_team"),
                "home_start": bool(row.get("home_start")),
                "spec_name": row.get("spec_name"),
                "model_type": row.get("model_type"),
                "model_label": row.get("model_label"),
                "actual_strikeouts": row.get("actual_strikeouts"),
                "predicted_strikeouts": row.get("predicted_strikeouts"),
                "signed_error": row.get("signed_error"),
                "abs_error": row.get("abs_error"),
                "squared_error": row.get("squared_error"),
                "actual_bucket": row.get("actual_bucket"),
                "predicted_bucket": row.get("predicted_bucket"),
                "bucket_hit": row.get("bucket_hit"),
                "prediction_error": row.get("prediction_error"),
                "lineup_status": row.get("lineup_status"),
                "lineup_source": row.get("lineup_source"),
                "lineup_message": row.get("lineup_message"),
                "lineup_feature_count": row.get("lineup_feature_count"),
                "used_lineup_features": row.get("used_lineup_features"),
                "feature_count": feature_meta.get("feature_count"),
                "missing_feature_count": feature_meta.get("missing_feature_count"),
                "present_feature_count": feature_meta.get("present_feature_count"),
                "line_available": row.get("line_available"),
                "line": row.get("line"),
                "predicted_side": row.get("predicted_side"),
                "predicted_edge": row.get("predicted_edge"),
                "clear_line_probability": row.get("clear_line_probability"),
                "over_probability": row.get("over_probability"),
                "under_probability": row.get("under_probability"),
                "push_probability": row.get("push_probability"),
                "fair_over_price": row.get("fair_over_price"),
                "fair_under_price": row.get("fair_under_price"),
                "best_over_price": row.get("best_over_price"),
                "best_under_price": row.get("best_under_price"),
                "market_over_probability": row.get("market_over_probability"),
                "market_under_probability": row.get("market_under_probability"),
                "over_expected_value": row.get("over_expected_value"),
                "under_expected_value": row.get("under_expected_value"),
                "recommended_bet_side": row.get("recommended_bet_side"),
                "recommended_bet_price": row.get("recommended_bet_price"),
                "recommended_bet_ev": row.get("recommended_bet_ev"),
                "recommended_bet_outcome": row.get("recommended_bet_outcome"),
                "recommended_bet_roi": row.get("recommended_bet_roi"),
                "realized_edge": row.get("realized_edge"),
                "actual_side": row.get("actual_side"),
                "ats_outcome": row.get("ats_outcome"),
                "lookup_mode": row.get("lookup_mode"),
                "feature_snapshot_meta_json": json.dumps(feature_meta, sort_keys=True),
                "line_comparison_json": json.dumps(line_comparison, sort_keys=True),
                "feature_row_json": json.dumps(row.get("feature_row", {}), sort_keys=True),
                "model_metrics_json": json.dumps(row.get("model_metrics", {}), sort_keys=True),
            }
        )
    return pd.DataFrame(rows)


def save_backtest_report_bundle(
    backtest_result: dict,
    saved_spec_lookup: dict[str, dict],
    *,
    saved_at: pd.Timestamp | None = None,
) -> dict[str, str]:
    timestamp = _saved_timestamp(saved_at)
    report_payload = build_backtest_report_payload(backtest_result, saved_spec_lookup, saved_at=timestamp)
    report_dir = BACKTEST_REPORT_DIR / f"{backtest_result.get('requested_date_from')}_to_{backtest_result.get('requested_date_to')}"
    report_dir.mkdir(parents=True, exist_ok=True)
    stem = report_payload["report_id"]

    json_path = report_dir / f"{stem}.json"
    csv_path = report_dir / f"{stem}.csv"

    json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    build_backtest_export_frame(backtest_result, saved_at=timestamp).to_csv(csv_path, index=False)

    return {
        "report_id": stem,
        "saved_at": timestamp.isoformat(),
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "directory": str(report_dir),
    }
