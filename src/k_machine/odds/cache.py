from __future__ import annotations

import json
from pathlib import Path

from k_machine.config import ODDS_LINE_CACHE_PATH


def load_line_cache(cache_path: Path = ODDS_LINE_CACHE_PATH) -> list[dict]:
    if not cache_path.exists():
        return []
    payload = json.loads(cache_path.read_text(encoding="ascii"))
    return payload.get("quotes", [])


def save_line_cache(quotes: list[dict], cache_path: Path = ODDS_LINE_CACHE_PATH) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"quotes": quotes}
    cache_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="ascii")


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


def upsert_line_quotes(new_quotes: list[dict], cache_path: Path = ODDS_LINE_CACHE_PATH) -> list[dict]:
    existing_quotes = load_line_cache(cache_path)
    merged = {quote_storage_key(quote): quote for quote in existing_quotes}
    for quote in new_quotes:
        merged[quote_storage_key(quote)] = quote
    updated_quotes = sorted(
        merged.values(),
        key=lambda quote: (
            str(quote.get("game_date", "")),
            str(quote.get("pitcher_key", "")),
            str(quote.get("opponent_team", "")),
            int(bool(quote.get("home_start"))),
            str(quote.get("bookmaker_key", "")),
        ),
    )
    save_line_cache(updated_quotes, cache_path)
    return updated_quotes
