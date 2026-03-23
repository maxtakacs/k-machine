from __future__ import annotations

import json
import re

import pandas as pd

from k_machine.config import PREDICTION_REVIEW_DIR


def _slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-_.").lower() or "archive"


def _saved_timestamp(saved_at: pd.Timestamp | None = None) -> pd.Timestamp:
    timestamp = pd.to_datetime(saved_at or pd.Timestamp.utcnow())
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _report_file_stem(review_result: dict, saved_at: pd.Timestamp) -> str:
    filters = review_result.get("filters", {})
    spec_slug = _slugify(str(filters.get("spec_name") or "all-specs"))
    date_from = str(filters.get("date_from") or "all-dates")
    date_to = str(filters.get("date_to") or date_from)
    return f"archive_review_{date_from}_to_{date_to}_{saved_at.strftime('%Y%m%dT%H%M%SZ')}_{spec_slug}"


def build_prediction_review_payload(
    review_result: dict,
    *,
    saved_at: pd.Timestamp | None = None,
) -> dict:
    timestamp = _saved_timestamp(saved_at)
    return {
        "report_id": _report_file_stem(review_result, timestamp),
        "report_saved_at": timestamp.isoformat(),
        "review_result": review_result,
    }


def build_prediction_review_export_frame(
    review_result: dict,
    *,
    saved_at: pd.Timestamp | None = None,
) -> pd.DataFrame:
    timestamp = _saved_timestamp(saved_at)
    rows: list[dict] = []
    for row in review_result.get("rows", []):
        rows.append(
            {
                "report_saved_at": timestamp.isoformat(),
                "archive_id": row.get("archive_id"),
                "request_id": row.get("request_id"),
                "requested_at": row.get("requested_at"),
                "request_origin": row.get("request_origin"),
                "prediction_kind": row.get("prediction_kind"),
                "game_pk": row.get("game_pk"),
                "slate_row_id": row.get("slate_row_id"),
                "matchup_id": row.get("matchup_id"),
                "game_date": row.get("game_date"),
                "cutoff_date": row.get("cutoff_date"),
                "pitcher": row.get("pitcher"),
                "pitcher_team": row.get("pitcher_team"),
                "opponent_team": row.get("opponent_team"),
                "home_start": bool(row.get("home_start")),
                "spec_name": row.get("spec_name"),
                "model_type": row.get("model_type"),
                "model_label": row.get("model_label"),
                "predicted_strikeouts": row.get("predicted_strikeouts"),
                "actual_strikeouts": row.get("actual_strikeouts"),
                "prediction_abs_error": row.get("prediction_abs_error"),
                "prediction_signed_error": row.get("prediction_signed_error"),
                "settlement_status": row.get("settlement_status"),
                "settled_at": row.get("settled_at"),
                "line_requested": row.get("line_requested"),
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
                "edge_bucket": row.get("edge_bucket"),
                "actual_side": row.get("actual_side"),
                "ats_outcome": row.get("ats_outcome"),
                "realized_edge": row.get("realized_edge"),
                "prediction_error": row.get("prediction_error"),
                "request_context_json": json.dumps(row.get("request_context", {}), sort_keys=True),
                "lineup_json": json.dumps(row.get("lineup", {}), sort_keys=True),
                "line_context_json": json.dumps(row.get("line_context", {}), sort_keys=True),
                "feature_snapshot_meta_json": json.dumps(row.get("feature_snapshot_meta", {}), sort_keys=True),
                "feature_row_json": json.dumps(row.get("feature_row", {}), sort_keys=True),
                "model_metrics_json": json.dumps(row.get("model_metrics", {}), sort_keys=True),
            }
        )
    return pd.DataFrame(rows)


def save_prediction_review_bundle(
    review_result: dict,
    *,
    saved_at: pd.Timestamp | None = None,
) -> dict[str, str]:
    timestamp = _saved_timestamp(saved_at)
    payload = build_prediction_review_payload(review_result, saved_at=timestamp)
    report_dir = PREDICTION_REVIEW_DIR / (
        f"{review_result.get('filters', {}).get('date_from') or 'all-dates'}"
        f"_to_{review_result.get('filters', {}).get('date_to') or 'all-dates'}"
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    stem = payload["report_id"]

    json_path = report_dir / f"{stem}.json"
    csv_path = report_dir / f"{stem}.csv"

    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    build_prediction_review_export_frame(review_result, saved_at=timestamp).to_csv(csv_path, index=False)

    return {
        "report_id": stem,
        "saved_at": timestamp.isoformat(),
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "directory": str(report_dir),
    }
