from __future__ import annotations

import json
import re

import pandas as pd

from k_machine.config import SLATE_REPORT_DIR


def _slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-_.").lower() or "slate"


def _saved_timestamp(saved_at: pd.Timestamp | None = None) -> pd.Timestamp:
    timestamp = pd.to_datetime(saved_at or pd.Timestamp.utcnow())
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _report_file_stem(slate_result: dict, saved_at: pd.Timestamp) -> str:
    slate_date = str(slate_result.get("selected_date") or slate_result.get("requested_date") or "unknown-date")
    spec_slug = _slugify("-".join(slate_result.get("selected_spec_names", [])) or "active")
    return f"slate_{slate_date}_{saved_at.strftime('%Y%m%dT%H%M%SZ')}_{spec_slug}"


def build_slate_report_payload(
    slate_result: dict,
    saved_spec_lookup: dict[str, dict],
    *,
    saved_at: pd.Timestamp | None = None,
) -> dict:
    timestamp = _saved_timestamp(saved_at)
    stem = _report_file_stem(slate_result, timestamp)
    return {
        "report_id": stem,
        "report_saved_at": timestamp.isoformat(),
        "selected_date": slate_result.get("selected_date"),
        "requested_date": slate_result.get("requested_date"),
        "selected_spec_names": list(slate_result.get("selected_spec_names", [])),
        "saved_specs": {
            spec_name: saved_spec_lookup.get(spec_name, {})
            for spec_name in slate_result.get("selected_spec_names", [])
        },
        "slate_result": slate_result,
    }


def build_slate_export_frame(slate_result: dict) -> pd.DataFrame:
    saved_at = _saved_timestamp()
    rows: list[dict] = []
    selected_specs = list(slate_result.get("selected_spec_names", []))
    for row in slate_result.get("rows", []):
        warning_messages = [warning.get("message") for warning in row.get("warnings", []) if warning.get("message")]
        entry = {
            "report_saved_at": saved_at.isoformat(),
            "row_id": row.get("row_id"),
            "game_pk": row.get("game_pk"),
            "game_date": row.get("game_date"),
            "game_status": row.get("status"),
            "pitcher": row.get("pitcher"),
            "pitcher_id": row.get("pitcher_profile", {}).get("id"),
            "opponent_team": row.get("opponent_team"),
            "home_start": bool(row.get("home_start")),
            "cutoff_date": row.get("cutoff_date"),
            "warning_count": row.get("warning_count", 0),
            "warning_messages": " | ".join(warning_messages),
            "notes": row.get("notes_text"),
        }
        for spec_name in selected_specs:
            safe_spec = _slugify(spec_name)
            detail = row.get("projection_details", {}).get(spec_name) or {}
            line = row.get("line_comparisons", {}).get(spec_name) or {}
            entry[f"{safe_spec}_projection"] = row.get("projections", {}).get(spec_name)
            entry[f"{safe_spec}_lineup_status"] = detail.get("lineup_status")
            entry[f"{safe_spec}_lineup_source"] = detail.get("lineup_source")
            entry[f"{safe_spec}_projection_error"] = detail.get("error")
            entry[f"{safe_spec}_line"] = line.get("line")
            entry[f"{safe_spec}_predicted_side"] = line.get("predicted_side")
            entry[f"{safe_spec}_predicted_edge"] = line.get("predicted_edge")
            entry[f"{safe_spec}_actual_strikeouts"] = line.get("actual_strikeouts")
            entry[f"{safe_spec}_ats_outcome"] = line.get("ats_outcome")
        rows.append(entry)
    return pd.DataFrame(rows)


def slate_report_json_bytes(
    slate_result: dict,
    saved_spec_lookup: dict[str, dict],
    *,
    saved_at: pd.Timestamp | None = None,
) -> tuple[bytes, str]:
    payload = build_slate_report_payload(slate_result, saved_spec_lookup, saved_at=saved_at)
    return json.dumps(payload, indent=2).encode("utf-8"), f"{payload['report_id']}.json"


def slate_report_csv_bytes(
    slate_result: dict,
    *,
    saved_at: pd.Timestamp | None = None,
) -> tuple[bytes, str]:
    timestamp = _saved_timestamp(saved_at)
    frame = build_slate_export_frame(slate_result)
    frame["report_saved_at"] = timestamp.isoformat()
    stem = _report_file_stem(slate_result, timestamp)
    return frame.to_csv(index=False).encode("utf-8"), f"{stem}.csv"


def save_slate_report_bundle(
    slate_result: dict,
    saved_spec_lookup: dict[str, dict],
    *,
    saved_at: pd.Timestamp | None = None,
) -> dict[str, str]:
    timestamp = _saved_timestamp(saved_at)
    report_payload = build_slate_report_payload(slate_result, saved_spec_lookup, saved_at=timestamp)
    report_dir = SLATE_REPORT_DIR / str(slate_result.get("selected_date") or "unscheduled")
    report_dir.mkdir(parents=True, exist_ok=True)
    stem = report_payload["report_id"]

    json_path = report_dir / f"{stem}.json"
    csv_path = report_dir / f"{stem}.csv"

    json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    build_slate_export_frame(slate_result).assign(report_saved_at=timestamp.isoformat()).to_csv(csv_path, index=False)

    return {
        "report_id": stem,
        "saved_at": timestamp.isoformat(),
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "directory": str(report_dir),
    }
