from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from k_machine.config import ODDS_LINE_CACHE_PATH, ODDS_LINE_HISTORY_PATH, ODDS_SELECTED_LINES_PATH


@dataclass(frozen=True)
class LinePersistenceResult:
    cache_quotes: list[dict]
    history_quotes: list[dict]
    selected_lines: list[dict]
    new_history_quotes: int
    new_selected_lines: int


def _read_payload_rows(path: Path, payload_key: str) -> list[dict]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="ascii"))
    return payload.get(payload_key, [])


def _write_payload_rows(path: Path, payload_key: str, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {payload_key: rows}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="ascii")


def quote_storage_key(quote: dict) -> str:
    return "|".join(
        [
            str(quote["game_date"]),
            str(quote["pitcher_key"]),
            str(quote["opponent_team"]).upper(),
            str(int(bool(quote["home_start"]))),
            str(quote.get("bookmaker_key") or "").lower(),
        ]
    )


def quote_matchup_key(quote: dict) -> str:
    return "|".join(
        [
            str(quote["game_date"]),
            str(quote["pitcher_key"]),
            str(quote["opponent_team"]).upper(),
            str(int(bool(quote["home_start"]))),
        ]
    )


def selected_line_storage_key(line: dict) -> str:
    return "|".join(
        [
            str(line["game_date"]),
            str(line["pitcher_key"]),
            str(line["opponent_team"]).upper(),
            str(int(bool(line["home_start"]))),
        ]
    )


def history_quote_storage_key(quote: dict) -> str:
    return "|".join(
        [
            quote_storage_key(quote),
            str(quote.get("source", "")),
            str(quote.get("line", "")),
            str(quote.get("over_price", "")),
            str(quote.get("under_price", "")),
            str(quote.get("retrieved_at", "")),
        ]
    )


def _sorted_quotes(quotes: list[dict]) -> list[dict]:
    return sorted(
        quotes,
        key=lambda quote: (
            str(quote.get("game_date", "")),
            str(quote.get("pitcher_key", "")),
            str(quote.get("opponent_team", "")),
            int(bool(quote.get("home_start"))),
            str(quote.get("bookmaker_key", "")),
            str(quote.get("retrieved_at", "")),
        ),
    )


def _sorted_selected_lines(lines: list[dict]) -> list[dict]:
    return sorted(
        lines,
        key=lambda line: (
            str(line.get("game_date", "")),
            str(line.get("pitcher_key", "")),
            str(line.get("opponent_team", "")),
            int(bool(line.get("home_start"))),
        ),
    )


def _selection_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def summarize_quotes_for_selected_line(quotes: list[dict]) -> dict:
    if not quotes:
        raise ValueError("Cannot summarize an empty quote set.")
    ordered_quotes = _sorted_quotes(quotes)
    lines = sorted(float(quote["line"]) for quote in ordered_quotes)
    first_quote = ordered_quotes[0]
    return {
        "game_date": str(first_quote["game_date"]),
        "pitcher": str(first_quote["pitcher"]),
        "pitcher_key": str(first_quote["pitcher_key"]),
        "pitcher_team": str(first_quote.get("pitcher_team", "")).upper(),
        "opponent_team": str(first_quote["opponent_team"]).upper(),
        "home_start": bool(first_quote["home_start"]),
        "event_id": str(first_quote.get("event_id", "")),
        "line": float(statistics.median(lines)),
        "bookmaker_count": len(ordered_quotes),
        "line_min": float(min(lines)),
        "line_max": float(max(lines)),
        "source": str(first_quote.get("source", "cache")),
        "retrieved_at": str(first_quote.get("retrieved_at", "")),
        "selected_at": _selection_timestamp(),
        "bookmakers": [
            {
                "key": quote.get("bookmaker_key"),
                "title": quote.get("bookmaker_title"),
                "line": float(quote["line"]),
                "over_price": quote.get("over_price"),
                "under_price": quote.get("under_price"),
            }
            for quote in ordered_quotes
        ],
    }


def _build_selected_lines_from_quotes(quotes: list[dict]) -> list[dict]:
    grouped_quotes: dict[str, list[dict]] = {}
    for quote in quotes:
        grouped_quotes.setdefault(quote_matchup_key(quote), []).append(quote)
    return _sorted_selected_lines(
        [summarize_quotes_for_selected_line(group_quotes) for group_quotes in grouped_quotes.values()]
    )


def _bootstrap_saved_line_storage(
    *,
    cache_path: Path = ODDS_LINE_CACHE_PATH,
    history_path: Path = ODDS_LINE_HISTORY_PATH,
    selected_lines_path: Path = ODDS_SELECTED_LINES_PATH,
) -> None:
    existing_quotes = _read_payload_rows(cache_path, "quotes")
    if not existing_quotes:
        return
    if not history_path.exists():
        _write_payload_rows(history_path, "quotes", _sorted_quotes(existing_quotes))
    if not selected_lines_path.exists():
        _write_payload_rows(selected_lines_path, "lines", _build_selected_lines_from_quotes(existing_quotes))


def load_line_cache(cache_path: Path = ODDS_LINE_CACHE_PATH) -> list[dict]:
    return _read_payload_rows(cache_path, "quotes")


def save_line_cache(quotes: list[dict], cache_path: Path = ODDS_LINE_CACHE_PATH) -> None:
    _write_payload_rows(cache_path, "quotes", _sorted_quotes(quotes))


def load_line_history(history_path: Path = ODDS_LINE_HISTORY_PATH) -> list[dict]:
    _bootstrap_saved_line_storage(history_path=history_path)
    return _read_payload_rows(history_path, "quotes")


def save_line_history(quotes: list[dict], history_path: Path = ODDS_LINE_HISTORY_PATH) -> None:
    _write_payload_rows(history_path, "quotes", _sorted_quotes(quotes))


def load_selected_lines(selected_lines_path: Path = ODDS_SELECTED_LINES_PATH) -> list[dict]:
    _bootstrap_saved_line_storage(selected_lines_path=selected_lines_path)
    return _read_payload_rows(selected_lines_path, "lines")


def save_selected_lines(lines: list[dict], selected_lines_path: Path = ODDS_SELECTED_LINES_PATH) -> None:
    _write_payload_rows(selected_lines_path, "lines", _sorted_selected_lines(lines))


def persist_line_quotes(
    new_quotes: list[dict],
    *,
    cache_path: Path = ODDS_LINE_CACHE_PATH,
    history_path: Path = ODDS_LINE_HISTORY_PATH,
    selected_lines_path: Path = ODDS_SELECTED_LINES_PATH,
) -> LinePersistenceResult:
    _bootstrap_saved_line_storage(
        cache_path=cache_path,
        history_path=history_path,
        selected_lines_path=selected_lines_path,
    )
    existing_quotes = load_line_cache(cache_path)
    existing_history = load_line_history(history_path)
    existing_selected_lines = load_selected_lines(selected_lines_path)

    cache_map = {quote_storage_key(quote): quote for quote in existing_quotes}
    for quote in new_quotes:
        cache_map[quote_storage_key(quote)] = quote
    updated_cache = _sorted_quotes(list(cache_map.values()))

    history_map = {history_quote_storage_key(quote): quote for quote in existing_history}
    new_history_quotes = 0
    for quote in new_quotes:
        storage_key = history_quote_storage_key(quote)
        if storage_key not in history_map:
            new_history_quotes += 1
        history_map[storage_key] = quote
    updated_history = _sorted_quotes(list(history_map.values()))

    selected_map = {selected_line_storage_key(line): line for line in existing_selected_lines}
    new_selected_lines = 0
    for matchup_key in sorted({quote_matchup_key(quote) for quote in new_quotes}):
        if matchup_key in selected_map:
            continue
        matchup_quotes = [quote for quote in updated_cache if quote_matchup_key(quote) == matchup_key]
        if not matchup_quotes:
            continue
        selected_map[matchup_key] = summarize_quotes_for_selected_line(matchup_quotes)
        new_selected_lines += 1
    updated_selected_lines = _sorted_selected_lines(list(selected_map.values()))

    save_line_cache(updated_cache, cache_path)
    save_line_history(updated_history, history_path)
    save_selected_lines(updated_selected_lines, selected_lines_path)
    return LinePersistenceResult(
        cache_quotes=updated_cache,
        history_quotes=updated_history,
        selected_lines=updated_selected_lines,
        new_history_quotes=new_history_quotes,
        new_selected_lines=new_selected_lines,
    )


def upsert_line_quotes(new_quotes: list[dict], cache_path: Path = ODDS_LINE_CACHE_PATH) -> list[dict]:
    return persist_line_quotes(new_quotes, cache_path=cache_path).cache_quotes
