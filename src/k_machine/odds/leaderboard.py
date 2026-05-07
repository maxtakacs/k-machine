from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
from k_machine.config import ATS_EDGE_BUCKETS, DEFAULT_MODEL_TYPE, MODEL_CATALOG
from k_machine.odds.cache import load_line_history, load_selected_lines
from k_machine.odds.service import (
    compare_prediction_to_line,
    filter_line_summary_to_bookmaker,
    bookmaker_filter_matches,
    normalize_bookmaker_filter,
    lookup_actual_strikeouts,
    normalize_game_day,
    normalize_pitcher_key,
    normalize_team_code,
)
from k_machine.predict.service import predict_matchup, prepare_matchup_prediction_inputs


WINDOW_DEFINITIONS = [
    {"key": "all_time", "label": "All Time", "days": None},
    {"key": "last_30_days", "label": "Last 30 Days", "days": 30},
    {"key": "last_7_days", "label": "Last 7 Days", "days": 7},
    {"key": "yesterday", "label": "Yesterday's Results", "days": 1, "end_offset_days": 1},
]
CONSENSUS_EDGE_THRESHOLDS = [0.1, 0.5, 1.0, 2.0, 4.0]


def _generated_at() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _matchup_id(game_date: pd.Timestamp | str, pitcher: str, opponent_team: str, home_start: bool) -> str:
    return "|".join(
        [
            normalize_game_day(pd.to_datetime(game_date)).strftime("%Y-%m-%d"),
            normalize_pitcher_key(pitcher),
            normalize_team_code(opponent_team),
            str(int(bool(home_start))),
        ]
    )


def _bucket_labels() -> list[str]:
    return [str(bucket["label"]) for bucket in ATS_EDGE_BUCKETS]


def collect_ats_evaluation_rows(
    *,
    starts: pd.DataFrame,
    selected_lines: list[dict] | None = None,
    line_history: list[dict] | None = None,
    bookmaker_filter: str | None = None,
) -> tuple[list[dict], dict[str, int]]:
    available_selected_lines = selected_lines if selected_lines is not None else load_selected_lines()
    available_line_history = line_history if line_history is not None else load_line_history()
    filtered_selected_lines = [
        filtered_line
        for line in available_selected_lines
        if (filtered_line := filter_line_summary_to_bookmaker(line, bookmaker_filter)) is not None
    ]
    normalized_filter = normalize_bookmaker_filter(bookmaker_filter)
    filtered_line_history = (
        available_line_history
        if normalized_filter == "all"
        else [
            quote
            for quote in available_line_history
            if bookmaker_filter_matches(
                quote.get("bookmaker_key"),
                quote.get("bookmaker_title"),
                normalized_filter,
            )
        ]
    )
    evaluation_rows: list[dict] = []
    for line in filtered_selected_lines:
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
        evaluation_rows.append(
            {
                "line": line,
                "game_date": game_date,
                "actual_strikeouts": actual_strikeouts,
            }
        )
    return evaluation_rows, summarize_ats_line_database_rows(
        selected_lines=filtered_selected_lines,
        line_history=filtered_line_history,
        evaluation_rows=evaluation_rows,
    )


def summarize_ats_line_database_rows(
    *,
    selected_lines: list[dict],
    line_history: list[dict],
    evaluation_rows: list[dict],
) -> dict[str, int]:
    return {
        "history_quotes": len(line_history),
        "selected_lines": len(selected_lines),
        "settled_matchups": len(evaluation_rows),
        "unsettled_matchups": max(len(selected_lines) - len(evaluation_rows), 0),
    }


def summarize_ats_line_database(
    *,
    starts: pd.DataFrame,
    selected_lines: list[dict] | None = None,
    line_history: list[dict] | None = None,
    bookmaker_filter: str | None = None,
) -> dict[str, int]:
    _, summary = collect_ats_evaluation_rows(
        starts=starts,
        selected_lines=selected_lines,
        line_history=line_history,
        bookmaker_filter=bookmaker_filter,
    )
    return summary


def classify_edge_bucket(predicted_edge: float) -> str | None:
    absolute_edge = abs(float(predicted_edge))
    for bucket in ATS_EDGE_BUCKETS:
        min_exclusive = float(bucket["min_exclusive"])
        max_inclusive = bucket["max_inclusive"]
        if absolute_edge <= min_exclusive:
            continue
        if max_inclusive is None or absolute_edge <= float(max_inclusive):
            return str(bucket["label"])
    return None


def _empty_bucket_payload() -> dict[str, dict[str, float | int | None]]:
    return {
        label: {
            "eligible": 0,
            "graded": 0,
            "wins": 0,
            "losses": 0,
            "pushes": 0,
            "win_rate": None,
        }
        for label in _bucket_labels()
    }


def _archive_rows_by_spec_matchup(archive_rows: list[dict]) -> dict[tuple[str, str], dict]:
    latest_rows: dict[tuple[str, str], dict] = {}
    for row in archive_rows:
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
        matchup_id = _matchup_id(
            row.get("game_date", ""),
            str(row.get("pitcher", "")),
            str(row.get("opponent_team", "")),
            bool(row.get("home_start")),
        )
        row_key = (matchup_id, spec_name)
        existing = latest_rows.get(row_key)
        if existing is None or str(row.get("requested_at", "")) >= str(existing.get("requested_at", "")):
            latest_rows[row_key] = row
    return latest_rows


def _line_summary_from_archive_row(row: dict, fallback_line: dict, bookmaker_filter: str | None) -> dict | None:
    filtered_fallback = filter_line_summary_to_bookmaker(fallback_line, bookmaker_filter)
    if filtered_fallback is None:
        return None
    if normalize_bookmaker_filter(bookmaker_filter) != "all":
        return filtered_fallback
    if row.get("line") is not None:
        return {
            "line": float(row["line"]),
            "bookmaker_count": row.get("bookmaker_count"),
            "line_min": row.get("line_min"),
            "line_max": row.get("line_max"),
            "source": row.get("line_source") or row.get("source"),
            "retrieved_at": row.get("line_retrieved_at") or row.get("retrieved_at"),
        }
    return filtered_fallback


def _record_from_prediction(
    *,
    matchup_id: str,
    game_date: pd.Timestamp,
    pitcher: str,
    opponent_team: str,
    predicted_strikeouts: float,
    actual_strikeouts: float,
    line_value: float,
    comparison: dict,
) -> dict:
    return {
        "matchup_id": matchup_id,
        "game_date": game_date,
        "pitcher": pitcher,
        "opponent_team": opponent_team,
        "predicted_strikeouts": float(predicted_strikeouts),
        "actual_strikeouts": float(actual_strikeouts),
        "line": float(line_value),
        "predicted_side": comparison["predicted_side"],
        "predicted_edge": float(comparison["predicted_edge"]),
        "ats_outcome": comparison["ats_outcome"],
        "edge_bucket": classify_edge_bucket(float(comparison["predicted_edge"])),
        "abs_error": abs(float(predicted_strikeouts) - float(actual_strikeouts)),
        "signed_error": float(predicted_strikeouts) - float(actual_strikeouts),
    }


def _window_end(as_of_date: pd.Timestamp, end_offset_days: int | None = None) -> pd.Timestamp:
    normalized_as_of_date = pd.to_datetime(as_of_date).normalize()
    if not end_offset_days:
        return normalized_as_of_date
    return normalized_as_of_date - pd.Timedelta(days=int(end_offset_days))


def _window_start(
    as_of_date: pd.Timestamp,
    days: int | None,
    end_offset_days: int | None = None,
) -> pd.Timestamp | None:
    if days is None:
        return None
    return _window_end(as_of_date, end_offset_days) - pd.Timedelta(days=days - 1)


def _within_window(
    game_date: pd.Timestamp,
    *,
    as_of_date: pd.Timestamp,
    days: int | None,
    end_offset_days: int | None = None,
) -> bool:
    start = _window_start(as_of_date, days, end_offset_days)
    if start is None:
        return True
    normalized_game_date = pd.to_datetime(game_date).normalize()
    end = _window_end(as_of_date, end_offset_days)
    return start <= normalized_game_date <= end


def _summarize_spec_records(records: list[dict], spec_name: str, model_type: str) -> dict:
    wins = sum(1 for record in records if record["ats_outcome"] == "win")
    losses = sum(1 for record in records if record["ats_outcome"] == "loss")
    pushes = sum(1 for record in records if record["ats_outcome"] == "push")
    graded = wins + losses
    buckets = _empty_bucket_payload()
    for record in records:
        bucket_label = record.get("edge_bucket")
        if bucket_label is None:
            continue
        bucket = buckets[bucket_label]
        bucket["eligible"] += 1
        if record["ats_outcome"] == "win":
            bucket["wins"] += 1
            bucket["graded"] += 1
        elif record["ats_outcome"] == "loss":
            bucket["losses"] += 1
            bucket["graded"] += 1
        elif record["ats_outcome"] == "push":
            bucket["pushes"] += 1

    for bucket in buckets.values():
        graded_bucket = int(bucket["graded"])
        bucket["win_rate"] = float(bucket["wins"] / graded_bucket) if graded_bucket else None

    avg_edge = float(sum(record["predicted_edge"] for record in records) / len(records)) if records else None
    avg_abs_edge = (
        float(sum(abs(record["predicted_edge"]) for record in records) / len(records)) if records else None
    )
    last_game_date = max((record["game_date"] for record in records), default=None)
    return {
        "spec_name": spec_name,
        "model_type": model_type,
        "model_label": MODEL_CATALOG.get(model_type, {}).get("label", model_type),
        "sample_size": len(records),
        "graded": graded,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "win_rate": float(wins / graded) if graded else None,
        "avg_edge": avg_edge,
        "avg_abs_edge": avg_abs_edge,
        "last_game_date": (pd.to_datetime(last_game_date).strftime("%Y-%m-%d") if last_game_date is not None else None),
        "buckets": buckets,
    }


def _summarize_book_records(records: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    labels: dict[str, tuple[str | None, str | None]] = {}
    for record in records:
        bookmaker_key = str(record.get("bookmaker_key") or "").strip()
        bookmaker_title = str(record.get("bookmaker_title") or "").strip()
        group_key = bookmaker_key or bookmaker_title or "unknown_book"
        grouped.setdefault(group_key, []).append(record)
        labels[group_key] = (bookmaker_key or None, bookmaker_title or None)

    rows: list[dict] = []
    for group_key, group_records in grouped.items():
        wins = sum(1 for record in group_records if record["ats_outcome"] == "win")
        losses = sum(1 for record in group_records if record["ats_outcome"] == "loss")
        pushes = sum(1 for record in group_records if record["ats_outcome"] == "push")
        graded = wins + losses
        avg_edge = (
            float(sum(float(record["predicted_edge"]) for record in group_records) / len(group_records))
            if group_records
            else None
        )
        avg_abs_edge = (
            float(sum(abs(float(record["predicted_edge"])) for record in group_records) / len(group_records))
            if group_records
            else None
        )
        last_game_date = max((record["game_date"] for record in group_records), default=None)
        bookmaker_key, bookmaker_title = labels[group_key]
        rows.append(
            {
                "bookmaker_key": bookmaker_key,
                "bookmaker_title": bookmaker_title or bookmaker_key or "Unknown book",
                "sample_size": len(group_records),
                "graded": graded,
                "wins": wins,
                "losses": losses,
                "pushes": pushes,
                "win_rate": float(wins / graded) if graded else None,
                "avg_edge": avg_edge,
                "avg_abs_edge": avg_abs_edge,
                "last_game_date": (
                    pd.to_datetime(last_game_date).strftime("%Y-%m-%d") if last_game_date is not None else None
                ),
            }
        )

    return sorted(
        rows,
        key=lambda row: (
            row["win_rate"] is None,
            -(row["win_rate"] or 0.0),
            -int(row["graded"]),
            -int(row["sample_size"]),
            str(row["bookmaker_title"]),
        ),
    )


def _consensus_spec_names(spec_names: list[str], selected_spec_names: list[str] | None) -> list[str]:
    if not selected_spec_names:
        return []
    available = set(spec_names)
    ordered: list[str] = []
    for spec_name in selected_spec_names:
        normalized = str(spec_name)
        if normalized in available and normalized not in ordered:
            ordered.append(normalized)
    return ordered


def _summarize_consensus_records(
    records: list[dict],
    *,
    selected_spec_names: list[str],
    requested_spec_names: list[str] | None = None,
    name: str | None = None,
    group_id: str | None = None,
) -> dict:
    requested_specs = requested_spec_names or selected_spec_names
    missing_specs = [spec_name for spec_name in requested_specs if spec_name not in selected_spec_names]
    wins = sum(1 for record in records if record["ats_outcome"] == "win")
    losses = sum(1 for record in records if record["ats_outcome"] == "loss")
    pushes = sum(1 for record in records if record["ats_outcome"] == "push")
    graded = wins + losses
    over_count = sum(1 for record in records if record["predicted_side"] == "over")
    under_count = sum(1 for record in records if record["predicted_side"] == "under")
    avg_edge = float(sum(record["consensus_edge"] for record in records) / len(records)) if records else None
    avg_abs_edge = float(sum(record["consensus_abs_edge"] for record in records) / len(records)) if records else None
    min_abs_edge = float(min((record["min_abs_edge"] for record in records), default=0.0)) if records else None
    last_game_date = max((record["game_date"] for record in records), default=None)
    thresholds: list[dict[str, float | int | None | str]] = []
    for threshold in CONSENSUS_EDGE_THRESHOLDS:
        eligible = [record for record in records if float(record["min_abs_edge"]) >= float(threshold)]
        threshold_wins = sum(1 for record in eligible if record["ats_outcome"] == "win")
        threshold_losses = sum(1 for record in eligible if record["ats_outcome"] == "loss")
        threshold_pushes = sum(1 for record in eligible if record["ats_outcome"] == "push")
        threshold_graded = threshold_wins + threshold_losses
        thresholds.append(
            {
                "label": f"{threshold:g}+",
                "threshold": float(threshold),
                "eligible": len(eligible),
                "wins": threshold_wins,
                "losses": threshold_losses,
                "pushes": threshold_pushes,
                "win_rate": float(threshold_wins / threshold_graded) if threshold_graded else None,
            }
        )
    return {
        "group_id": group_id,
        "name": name,
        "requested_specs": requested_specs,
        "selected_specs": selected_spec_names,
        "missing_specs": missing_specs,
        "requested_count": len(requested_specs),
        "selected_count": len(selected_spec_names),
        "sample_size": len(records),
        "graded": graded,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "win_rate": float(wins / graded) if graded else None,
        "avg_edge": avg_edge,
        "avg_abs_edge": avg_abs_edge,
        "min_abs_edge": min_abs_edge,
        "thresholds": thresholds,
        "over_count": over_count,
        "under_count": under_count,
        "last_game_date": (pd.to_datetime(last_game_date).strftime("%Y-%m-%d") if last_game_date is not None else None),
    }


def _build_consensus_overlap_records(
    *,
    spec_records: dict[str, list[dict]],
    selected_spec_names: list[str],
) -> list[dict]:
    if len(selected_spec_names) < 2:
        return []
    overlap_records: list[dict] = []
    grouped_by_matchup: dict[str, dict[str, dict]] = {}
    for spec_name in selected_spec_names:
        for record in spec_records.get(spec_name, []):
            grouped_by_matchup.setdefault(str(record["matchup_id"]), {})[spec_name] = record

    for matchup_id, per_spec_records in grouped_by_matchup.items():
        if len(per_spec_records) != len(selected_spec_names):
            continue
        records = [per_spec_records[spec_name] for spec_name in selected_spec_names]
        predicted_sides = {str(record["predicted_side"]) for record in records}
        if len(predicted_sides) != 1:
            continue
        predicted_side = predicted_sides.pop()
        if predicted_side not in {"over", "under"}:
            continue
        overlap_records.append(
            {
                "matchup_id": matchup_id,
                "game_date": records[0]["game_date"],
                "pitcher": records[0]["pitcher"],
                "opponent_team": records[0]["opponent_team"],
                "line": float(records[0]["line"]),
                "predicted_side": predicted_side,
                "ats_outcome": records[0]["ats_outcome"],
                "consensus_edge": float(sum(float(record["predicted_edge"]) for record in records) / len(records)),
                "consensus_abs_edge": float(sum(abs(float(record["predicted_edge"])) for record in records) / len(records)),
                "min_abs_edge": float(min(abs(float(record["predicted_edge"])) for record in records)),
                "predicted_strikeouts": float(
                    sum(float(record["predicted_strikeouts"]) for record in records) / len(records)
                ),
                "actual_strikeouts": float(records[0]["actual_strikeouts"]),
                "abs_error": abs(
                    float(sum(float(record["predicted_strikeouts"]) for record in records) / len(records))
                    - float(records[0]["actual_strikeouts"])
                ),
                "signed_error": float(sum(float(record["predicted_strikeouts"]) for record in records) / len(records))
                - float(records[0]["actual_strikeouts"]),
            }
        )
    return overlap_records


def _build_consensus_windows(
    *,
    spec_records: dict[str, list[dict]],
    selected_spec_names: list[str],
    as_of_date: pd.Timestamp,
    requested_spec_names: list[str] | None = None,
    name: str | None = None,
    group_id: str | None = None,
) -> list[dict]:
    overlap_records = _build_consensus_overlap_records(
        spec_records=spec_records,
        selected_spec_names=selected_spec_names,
    )
    windows: list[dict] = []
    for window in WINDOW_DEFINITIONS:
        filtered_records = [
            record
            for record in overlap_records
            if _within_window(
                record["game_date"],
                as_of_date=as_of_date,
                days=window["days"],
                end_offset_days=window.get("end_offset_days"),
            )
        ]
        windows.append(
            {
                "key": str(window["key"]),
                "label": str(window["label"]),
                "summary": _summarize_consensus_records(
                    filtered_records,
                    selected_spec_names=selected_spec_names,
                    requested_spec_names=requested_spec_names,
                    name=name,
                    group_id=group_id,
                ),
            }
        )
    return windows


def _consensus_bucket_summary(
    records: list[dict],
    *,
    edge_field: str,
) -> dict[str, dict[str, float | int | None]]:
    buckets = _empty_bucket_payload()
    for record in records:
        bucket_label = classify_edge_bucket(float(record.get(edge_field, 0.0)))
        if bucket_label is None:
            continue
        bucket = buckets[bucket_label]
        bucket["eligible"] += 1
        if record["ats_outcome"] == "win":
            bucket["wins"] += 1
            bucket["graded"] += 1
        elif record["ats_outcome"] == "loss":
            bucket["losses"] += 1
            bucket["graded"] += 1
        elif record["ats_outcome"] == "push":
            bucket["pushes"] += 1
    for bucket in buckets.values():
        graded_bucket = int(bucket["graded"])
        bucket["win_rate"] = float(bucket["wins"] / graded_bucket) if graded_bucket else None
    return buckets


def _filter_records_for_window(
    records: list[dict],
    *,
    as_of_date: pd.Timestamp,
    days: int | None,
    end_offset_days: int | None = None,
) -> list[dict]:
    return [
        record
        for record in records
        if _within_window(
            record["game_date"],
            as_of_date=as_of_date,
            days=days,
            end_offset_days=end_offset_days,
        )
    ]


def _rank_pitcher_ats_rows(records: list[dict], *, minimum_sample_size: int = 3) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(str(record["pitcher"]), []).append(record)

    rows: list[dict] = []
    for pitcher, pitcher_records in grouped.items():
        sample_size = len(pitcher_records)
        if sample_size < minimum_sample_size:
            continue
        wins = sum(1 for record in pitcher_records if record["ats_outcome"] == "win")
        losses = sum(1 for record in pitcher_records if record["ats_outcome"] == "loss")
        pushes = sum(1 for record in pitcher_records if record["ats_outcome"] == "push")
        graded = wins + losses
        avg_edge = float(sum(float(record["predicted_edge"]) for record in pitcher_records) / sample_size)
        avg_abs_edge = float(sum(abs(float(record["predicted_edge"])) for record in pitcher_records) / sample_size)
        avg_abs_error = float(sum(float(record["abs_error"]) for record in pitcher_records) / sample_size)
        last_game_date = max((record["game_date"] for record in pitcher_records), default=None)
        rows.append(
            {
                "pitcher": pitcher,
                "sample_size": sample_size,
                "graded": graded,
                "wins": wins,
                "losses": losses,
                "pushes": pushes,
                "win_rate": float(wins / graded) if graded else None,
                "avg_edge": avg_edge,
                "avg_abs_edge": avg_abs_edge,
                "avg_abs_error": avg_abs_error,
                "last_game_date": (
                    pd.to_datetime(last_game_date).strftime("%Y-%m-%d") if last_game_date is not None else None
                ),
            }
        )

    best_rows = sorted(
        rows,
        key=lambda row: (
            row["win_rate"] is None,
            -(row["win_rate"] or 0.0),
            -int(row["graded"]),
            -int(row["sample_size"]),
            float(row["avg_abs_error"]),
            str(row["pitcher"]),
        ),
    )
    worst_rows = sorted(
        rows,
        key=lambda row: (
            row["win_rate"] is None,
            (row["win_rate"] or 1.0),
            -int(row["graded"]),
            -int(row["sample_size"]),
            -float(row["avg_abs_error"]),
            str(row["pitcher"]),
        ),
    )
    return {
        "minimum_sample_size": minimum_sample_size,
        "eligible_count": len(rows),
        "most_accurate": best_rows,
        "least_accurate": worst_rows,
    }


def _rank_pitcher_proximity_rows(records: list[dict], *, minimum_sample_size: int = 3) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for record in records:
        grouped.setdefault(str(record["pitcher"]), []).append(record)

    rows: list[dict] = []
    for pitcher, pitcher_records in grouped.items():
        sample_size = len(pitcher_records)
        if sample_size < minimum_sample_size:
            continue
        avg_abs_error = float(sum(float(record["abs_error"]) for record in pitcher_records) / sample_size)
        avg_signed_error = float(sum(float(record["signed_error"]) for record in pitcher_records) / sample_size)
        avg_predicted = float(sum(float(record["predicted_strikeouts"]) for record in pitcher_records) / sample_size)
        avg_actual = float(sum(float(record["actual_strikeouts"]) for record in pitcher_records) / sample_size)
        last_game_date = max((record["game_date"] for record in pitcher_records), default=None)
        rows.append(
            {
                "pitcher": pitcher,
                "sample_size": sample_size,
                "avg_abs_error": avg_abs_error,
                "avg_signed_error": avg_signed_error,
                "avg_predicted_strikeouts": avg_predicted,
                "avg_actual_strikeouts": avg_actual,
                "last_game_date": (
                    pd.to_datetime(last_game_date).strftime("%Y-%m-%d") if last_game_date is not None else None
                ),
            }
        )

    best_rows = sorted(
        rows,
        key=lambda row: (
            float(row["avg_abs_error"]),
            abs(float(row["avg_signed_error"])),
            -int(row["sample_size"]),
            str(row["pitcher"]),
        ),
    )
    worst_rows = sorted(
        rows,
        key=lambda row: (
            -float(row["avg_abs_error"]),
            -abs(float(row["avg_signed_error"])),
            -int(row["sample_size"]),
            str(row["pitcher"]),
        ),
    )
    return {
        "minimum_sample_size": minimum_sample_size,
        "eligible_count": len(rows),
        "most_accurate": best_rows,
        "least_accurate": worst_rows,
    }


def _build_saved_consensus_windows(
    *,
    spec_records: dict[str, list[dict]],
    spec_names: list[str],
    saved_groups: list[dict],
    as_of_date: pd.Timestamp,
) -> list[dict]:
    if not saved_groups:
        return []
    grouped_rows: dict[str, list[dict]] = {str(window["key"]): [] for window in WINDOW_DEFINITIONS}
    for group in saved_groups:
        requested_spec_names = [str(spec_name) for spec_name in group.get("spec_names", [])]
        selected_spec_names = _consensus_spec_names(spec_names, requested_spec_names)
        windows = _build_consensus_windows(
            spec_records=spec_records,
            selected_spec_names=selected_spec_names,
            requested_spec_names=requested_spec_names,
            as_of_date=as_of_date,
            name=str(group.get("name") or ""),
            group_id=str(group.get("id") or ""),
        )
        for window in windows:
            grouped_rows[str(window["key"])].append(window["summary"])

    rows_by_window: list[dict] = []
    for window in WINDOW_DEFINITIONS:
        key = str(window["key"])
        rows = sorted(
            grouped_rows[key],
            key=lambda row: (
                row["win_rate"] is None,
                -(row["win_rate"] or 0.0),
                -int(row["graded"]),
                -int(row["sample_size"]),
                str(row["name"] or ""),
            ),
        )
        rows_by_window.append(
            {
                "key": key,
                "label": str(window["label"]),
                "rows": rows,
            }
        )
    return rows_by_window


def _collect_leaderboard_prediction_sets(
    *,
    starts: pd.DataFrame,
    model_bundles: dict[str, tuple[object, dict]],
    spec_names: list[str],
    archive_rows: list[dict] | None = None,
    evaluation_rows: list[dict] | None = None,
    line_database: dict[str, int] | None = None,
    recompute_missing_predictions: bool = True,
    bookmaker_filter: str | None = None,
) -> tuple[dict[str, int], dict[str, list[dict]], dict[str, list[dict]], dict[str, int]]:
    resolved_evaluation_rows = evaluation_rows
    resolved_line_database = line_database
    if resolved_evaluation_rows is None or resolved_line_database is None:
        selected_lines = load_selected_lines()
        line_history = load_line_history()
        resolved_evaluation_rows, resolved_line_database = collect_ats_evaluation_rows(
            starts=starts,
            selected_lines=selected_lines,
            line_history=line_history,
            bookmaker_filter=bookmaker_filter,
        )

    archived_predictions = _archive_rows_by_spec_matchup(archive_rows or [])
    prepared_prediction_inputs_cache: dict[tuple, dict] = {}
    spec_records: dict[str, list[dict]] = {spec_name: [] for spec_name in spec_names}
    spec_book_records: dict[str, list[dict]] = {spec_name: [] for spec_name in spec_names}
    prediction_errors: dict[str, int] = {spec_name: 0 for spec_name in spec_names}
    for row in resolved_evaluation_rows:
        game_date = row["game_date"]
        line = row["line"]
        actual_strikeouts = row["actual_strikeouts"]
        matchup_id = _matchup_id(
            game_date,
            str(line["pitcher"]),
            str(line["opponent_team"]),
            bool(line["home_start"]),
        )
        for spec_name in spec_names:
            archived_row = archived_predictions.get((matchup_id, spec_name))
            predicted_strikeouts: float | None = None
            metadata = {}
            if archived_row is not None and archived_row.get("predicted_strikeouts") is not None:
                predicted_strikeouts = float(archived_row["predicted_strikeouts"])
                line_summary = _line_summary_from_archive_row(archived_row, line, bookmaker_filter)
                if line_summary is None:
                    prediction_errors[spec_name] += 1
                    continue
                comparison = compare_prediction_to_line(
                    predicted_strikeouts=predicted_strikeouts,
                    line_summary=line_summary,
                    actual_strikeouts=float(actual_strikeouts),
                )
                model_bundle = model_bundles.get(spec_name)
                if model_bundle is not None:
                    metadata = model_bundle[1]
            else:
                if not recompute_missing_predictions:
                    prediction_errors[spec_name] += 1
                    continue
                model_bundle = model_bundles.get(spec_name)
                if model_bundle is None:
                    prediction_errors[spec_name] += 1
                    continue
                model, metadata = model_bundle
                expected_features = tuple(str(feature) for feature in metadata.get("features", []))
                cutoff_date = pd.to_datetime(game_date) - pd.Timedelta(days=1)
                prepared_inputs_key = (
                    expected_features,
                    str(line["pitcher"]),
                    str(line["opponent_team"]),
                    bool(line["home_start"]),
                    pd.to_datetime(game_date).strftime("%Y-%m-%d"),
                )
                try:
                    prepared_inputs = prepared_prediction_inputs_cache.get(prepared_inputs_key)
                    if prepared_inputs is None:
                        try:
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
                        except Exception:  # noqa: BLE001
                            prepared_inputs = None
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
                    predicted_strikeouts = float(prediction["predicted_strikeouts"])
                    comparison = compare_prediction_to_line(
                        predicted_strikeouts=predicted_strikeouts,
                        line_summary=line,
                        actual_strikeouts=float(actual_strikeouts),
                    )
                except Exception:  # noqa: BLE001
                    prediction_errors[spec_name] += 1
                    continue
            if comparison is None or predicted_strikeouts is None:
                prediction_errors[spec_name] += 1
                continue
            spec_records[spec_name].append(
                _record_from_prediction(
                    matchup_id=matchup_id,
                    game_date=game_date,
                    pitcher=str(line["pitcher"]),
                    opponent_team=str(line["opponent_team"]),
                    predicted_strikeouts=predicted_strikeouts,
                    actual_strikeouts=float(actual_strikeouts),
                    line_value=float(line["line"]),
                    comparison=comparison,
                )
            )
            for bookmaker in line.get("bookmakers", []):
                bookmaker_line = bookmaker.get("line")
                if bookmaker_line is None:
                    continue
                bookmaker_summary = {
                    "line": float(bookmaker_line),
                    "bookmaker_count": 1,
                    "line_min": float(bookmaker_line),
                    "line_max": float(bookmaker_line),
                    "bookmakers": [dict(bookmaker)],
                    "source": line.get("source"),
                    "retrieved_at": line.get("retrieved_at"),
                }
                bookmaker_comparison = compare_prediction_to_line(
                    predicted_strikeouts=predicted_strikeouts,
                    line_summary=bookmaker_summary,
                    actual_strikeouts=float(actual_strikeouts),
                )
                if bookmaker_comparison is None:
                    continue
                spec_book_records[spec_name].append(
                    {
                        "game_date": game_date,
                        "bookmaker_key": bookmaker.get("key"),
                        "bookmaker_title": bookmaker.get("title"),
                        "predicted_edge": float(bookmaker_comparison["predicted_edge"]),
                        "ats_outcome": bookmaker_comparison["ats_outcome"],
                    }
                )
    return resolved_line_database, spec_records, spec_book_records, prediction_errors


def build_ats_leaderboard(
    *,
    starts: pd.DataFrame,
    model_bundles: dict[str, tuple[object, dict]],
    spec_names: list[str],
    consensus_spec_names: list[str] | None = None,
    saved_consensus_groups: list[dict] | None = None,
    archive_rows: list[dict] | None = None,
    evaluation_rows: list[dict] | None = None,
    line_database: dict[str, int] | None = None,
    recompute_missing_predictions: bool = True,
    bookmaker_filter: str | None = None,
) -> dict:
    if not spec_names:
        return {
            "generated_at": _generated_at(),
            "line_database": line_database or summarize_ats_line_database(starts=starts),
            "bucket_labels": _bucket_labels(),
            "consensus": {
                "selected_specs": [],
                "windows": [],
            },
            "saved_consensuses": {
                "windows": [],
            },
            "windows": [],
        }
    resolved_line_database, spec_records, spec_book_records, prediction_errors = _collect_leaderboard_prediction_sets(
        starts=starts,
        model_bundles=model_bundles,
        spec_names=spec_names,
        archive_rows=archive_rows,
        evaluation_rows=evaluation_rows,
        line_database=line_database,
        recompute_missing_predictions=recompute_missing_predictions,
        bookmaker_filter=bookmaker_filter,
    )
    today = pd.Timestamp.today().normalize()
    selected_consensus_specs = _consensus_spec_names(spec_names, consensus_spec_names)

    windows: list[dict] = []
    for window in WINDOW_DEFINITIONS:
        rows: list[dict] = []
        for spec_name in spec_names:
            metadata = {}
            model_bundle = model_bundles.get(spec_name)
            if model_bundle is not None:
                metadata = model_bundle[1]
            filtered_records = [
                record
                for record in spec_records.get(spec_name, [])
                if _within_window(
                    record["game_date"],
                    as_of_date=today,
                    days=window["days"],
                    end_offset_days=window.get("end_offset_days"),
                )
            ]
            filtered_book_records = [
                record
                for record in spec_book_records.get(spec_name, [])
                if _within_window(
                    record["game_date"],
                    as_of_date=today,
                    days=window["days"],
                    end_offset_days=window.get("end_offset_days"),
                )
            ]
            row = _summarize_spec_records(
                filtered_records,
                spec_name=spec_name,
                model_type=str(metadata.get("model_type", DEFAULT_MODEL_TYPE)),
            )
            row["prediction_errors"] = prediction_errors.get(spec_name, 0)
            row["book_rows"] = _summarize_book_records(filtered_book_records)
            rows.append(row)
        windows.append(
            {
                "key": str(window["key"]),
                "label": str(window["label"]),
                "rows": sorted(
                    rows,
                    key=lambda row: (
                        row["win_rate"] is None,
                        -(row["win_rate"] or 0.0),
                        -int(row["graded"]),
                        -int(row["sample_size"]),
                    ),
                ),
            }
        )

    return {
        "generated_at": _generated_at(),
        "line_database": resolved_line_database,
        "bucket_labels": _bucket_labels(),
        "consensus": {
            "selected_specs": selected_consensus_specs,
            "windows": _build_consensus_windows(
                spec_records=spec_records,
                selected_spec_names=selected_consensus_specs,
                as_of_date=today,
                requested_spec_names=consensus_spec_names or selected_consensus_specs,
            ),
        },
        "saved_consensuses": {
            "windows": _build_saved_consensus_windows(
                spec_records=spec_records,
                spec_names=spec_names,
                saved_groups=saved_consensus_groups or [],
                as_of_date=today,
            ),
        },
        "windows": windows,
    }


def build_model_detail(
    *,
    starts: pd.DataFrame,
    model_bundles: dict[str, tuple[object, dict]],
    target_kind: str,
    target_name: str,
    target_spec_names: list[str],
    requested_spec_names: list[str] | None = None,
    target_group_id: str | None = None,
    archive_rows: list[dict] | None = None,
    evaluation_rows: list[dict] | None = None,
    line_database: dict[str, int] | None = None,
    recompute_missing_predictions: bool = False,
    bookmaker_filter: str | None = None,
) -> dict:
    available_spec_names = list(dict.fromkeys(str(spec_name) for spec_name in target_spec_names if str(spec_name)))
    resolved_line_database, spec_records, spec_book_records, prediction_errors = _collect_leaderboard_prediction_sets(
        starts=starts,
        model_bundles=model_bundles,
        spec_names=available_spec_names,
        archive_rows=archive_rows,
        evaluation_rows=evaluation_rows,
        line_database=line_database,
        recompute_missing_predictions=recompute_missing_predictions,
        bookmaker_filter=bookmaker_filter,
    )
    today = pd.Timestamp.today().normalize()

    if target_kind == "spec":
        target_spec_name = str(target_name)
        records = list(spec_records.get(target_spec_name, []))
        metadata = (model_bundles.get(target_spec_name) or (None, {}))[1]
        windows = []
        for window in WINDOW_DEFINITIONS:
            filtered_records = _filter_records_for_window(
                records,
                as_of_date=today,
                days=window["days"],
                end_offset_days=window.get("end_offset_days"),
            )
            filtered_book_records = _filter_records_for_window(
                spec_book_records.get(target_spec_name, []),
                as_of_date=today,
                days=window["days"],
                end_offset_days=window.get("end_offset_days"),
            )
            summary = _summarize_spec_records(
                filtered_records,
                spec_name=target_spec_name,
                model_type=str(metadata.get("model_type", DEFAULT_MODEL_TYPE)),
            )
            summary["prediction_errors"] = prediction_errors.get(target_spec_name, 0)
            summary["book_rows"] = _summarize_book_records(filtered_book_records)
            windows.append(
                {
                    "key": str(window["key"]),
                    "label": str(window["label"]),
                    "summary": summary,
                }
            )
        return {
            "generated_at": _generated_at(),
            "kind": "spec",
            "name": target_spec_name,
            "model_type": str(metadata.get("model_type", DEFAULT_MODEL_TYPE)),
            "model_label": MODEL_CATALOG.get(
                str(metadata.get("model_type", DEFAULT_MODEL_TYPE)),
                {},
            ).get("label", str(metadata.get("model_type", DEFAULT_MODEL_TYPE))),
            "line_database": resolved_line_database,
            "bucket_labels": _bucket_labels(),
            "windows": windows,
            "pitcher_side_accuracy": _rank_pitcher_ats_rows(records),
            "pitcher_proximity": _rank_pitcher_proximity_rows(records),
        }

    selected_spec_names = _consensus_spec_names(available_spec_names, target_spec_names)
    overlap_records = _build_consensus_overlap_records(
        spec_records=spec_records,
        selected_spec_names=selected_spec_names,
    )
    windows = []
    for window in WINDOW_DEFINITIONS:
        filtered_records = _filter_records_for_window(
            overlap_records,
            as_of_date=today,
            days=window["days"],
            end_offset_days=window.get("end_offset_days"),
        )
        summary = _summarize_consensus_records(
            filtered_records,
            selected_spec_names=selected_spec_names,
            requested_spec_names=requested_spec_names or target_spec_names,
            name=target_name,
            group_id=target_group_id,
        )
        summary["buckets"] = _consensus_bucket_summary(
            filtered_records,
            edge_field="consensus_abs_edge",
        )
        windows.append(
            {
                "key": str(window["key"]),
                "label": str(window["label"]),
                "summary": summary,
            }
        )
    return {
        "generated_at": _generated_at(),
        "kind": "consensus",
        "name": target_name,
        "group_id": target_group_id,
        "requested_specs": requested_spec_names or target_spec_names,
        "selected_specs": selected_spec_names,
        "missing_specs": [spec_name for spec_name in (requested_spec_names or target_spec_names) if spec_name not in selected_spec_names],
        "line_database": resolved_line_database,
        "bucket_labels": _bucket_labels(),
        "windows": windows,
        "pitcher_side_accuracy": _rank_pitcher_ats_rows(
            [
                {
                    **record,
                    "predicted_edge": record["consensus_edge"],
                }
                for record in overlap_records
            ]
        ),
        "pitcher_proximity": _rank_pitcher_proximity_rows(overlap_records),
    }
