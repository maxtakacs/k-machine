from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from k_machine.config import ATS_EDGE_BUCKETS, DEFAULT_MODEL_TYPE, MODEL_CATALOG
from k_machine.odds.cache import load_line_history, load_selected_lines
from k_machine.odds.service import compare_prediction_to_line, lookup_actual_strikeouts, normalize_game_day
from k_machine.predict.service import predict_matchup


WINDOW_DEFINITIONS = [
    {"key": "all_time", "label": "All Time", "days": None},
    {"key": "last_30_days", "label": "Last 30 Days", "days": 30},
    {"key": "last_7_days", "label": "Last 7 Days", "days": 7},
    {"key": "last_1_day", "label": "Last 1 Day", "days": 1},
]


def _generated_at() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _bucket_labels() -> list[str]:
    return [str(bucket["label"]) for bucket in ATS_EDGE_BUCKETS]


def collect_ats_evaluation_rows(
    *,
    starts: pd.DataFrame,
    selected_lines: list[dict] | None = None,
    line_history: list[dict] | None = None,
) -> tuple[list[dict], dict[str, int]]:
    available_selected_lines = selected_lines if selected_lines is not None else load_selected_lines()
    available_line_history = line_history if line_history is not None else load_line_history()
    evaluation_rows: list[dict] = []
    for line in available_selected_lines:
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
    return evaluation_rows, {
        "history_quotes": len(available_line_history),
        "selected_lines": len(available_selected_lines),
        "settled_matchups": len(evaluation_rows),
        "unsettled_matchups": max(len(available_selected_lines) - len(evaluation_rows), 0),
    }


def summarize_ats_line_database(
    *,
    starts: pd.DataFrame,
    selected_lines: list[dict] | None = None,
    line_history: list[dict] | None = None,
) -> dict[str, int]:
    _, summary = collect_ats_evaluation_rows(
        starts=starts,
        selected_lines=selected_lines,
        line_history=line_history,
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


def _window_start(as_of_date: pd.Timestamp, days: int | None) -> pd.Timestamp | None:
    if days is None:
        return None
    return pd.to_datetime(as_of_date).normalize() - pd.Timedelta(days=days - 1)


def _within_window(game_date: pd.Timestamp, *, as_of_date: pd.Timestamp, days: int | None) -> bool:
    start = _window_start(as_of_date, days)
    if start is None:
        return True
    normalized_game_date = pd.to_datetime(game_date).normalize()
    normalized_as_of_date = pd.to_datetime(as_of_date).normalize()
    return start <= normalized_game_date <= normalized_as_of_date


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


def build_ats_leaderboard(
    *,
    starts: pd.DataFrame,
    model_bundles: dict[str, tuple[object, dict]],
    spec_names: list[str],
) -> dict:
    selected_lines = load_selected_lines()
    line_history = load_line_history()
    evaluation_rows, line_database = collect_ats_evaluation_rows(
        starts=starts,
        selected_lines=selected_lines,
        line_history=line_history,
    )
    if not spec_names:
        return {
            "generated_at": _generated_at(),
            "line_database": line_database,
            "bucket_labels": _bucket_labels(),
            "windows": [],
        }
    today = pd.Timestamp.today().normalize()

    spec_records: dict[str, list[dict]] = {spec_name: [] for spec_name in spec_names}
    spec_book_records: dict[str, list[dict]] = {spec_name: [] for spec_name in spec_names}
    prediction_errors: dict[str, int] = {spec_name: 0 for spec_name in spec_names}
    for row in evaluation_rows:
        game_date = row["game_date"]
        line = row["line"]
        actual_strikeouts = row["actual_strikeouts"]
        for spec_name in spec_names:
            model_bundle = model_bundles.get(spec_name)
            if model_bundle is None:
                prediction_errors[spec_name] += 1
                continue
            model, metadata = model_bundle
            try:
                prediction = predict_matchup(
                    starts=starts,
                    model=model,
                    metadata=metadata,
                    pitcher=str(line["pitcher"]),
                    opponent_team=str(line["opponent_team"]),
                    cutoff_date=game_date,
                    home_start=1 if bool(line["home_start"]) else 0,
                    matchup_date=game_date,
                )
                comparison = compare_prediction_to_line(
                    predicted_strikeouts=float(prediction["predicted_strikeouts"]),
                    line_summary=line,
                    actual_strikeouts=float(actual_strikeouts),
                )
                if comparison is None:
                    prediction_errors[spec_name] += 1
                    continue
                spec_records[spec_name].append(
                    {
                        "game_date": game_date,
                        "pitcher": str(line["pitcher"]),
                        "opponent_team": str(line["opponent_team"]),
                        "predicted_edge": float(comparison["predicted_edge"]),
                        "ats_outcome": comparison["ats_outcome"],
                        "edge_bucket": classify_edge_bucket(float(comparison["predicted_edge"])),
                    }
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
                        predicted_strikeouts=float(prediction["predicted_strikeouts"]),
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
            except Exception:  # noqa: BLE001
                prediction_errors[spec_name] += 1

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
                if _within_window(record["game_date"], as_of_date=today, days=window["days"])
            ]
            filtered_book_records = [
                record
                for record in spec_book_records.get(spec_name, [])
                if _within_window(record["game_date"], as_of_date=today, days=window["days"])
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
        "line_database": line_database,
        "bucket_labels": _bucket_labels(),
        "windows": windows,
    }
