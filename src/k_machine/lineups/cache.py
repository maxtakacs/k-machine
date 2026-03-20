from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from k_machine.config import LINEUP_CACHE_PATH


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def lineup_storage_key(lineup: dict) -> str:
    return "|".join(
        [
            str(lineup["game_date"]),
            str(lineup["team"]).upper(),
            str(lineup["opponent_team"]).upper(),
            str(int(bool(lineup["home_start"]))),
        ]
    )


def load_lineup_cache(path: Path = LINEUP_CACHE_PATH) -> list[dict]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="ascii"))
    return payload.get("lineups", [])


def save_lineup_cache(lineups: list[dict], path: Path = LINEUP_CACHE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        lineups,
        key=lambda lineup: (
            str(lineup.get("game_date", "")),
            str(lineup.get("team", "")),
            str(lineup.get("opponent_team", "")),
            int(bool(lineup.get("home_start"))),
            str(lineup.get("retrieved_at", "")),
        ),
    )
    payload = {"saved_at": _timestamp(), "lineups": ordered}
    path.write_text(json.dumps(payload, indent=2), encoding="ascii")


def persist_lineup_snapshot(snapshot: dict, path: Path = LINEUP_CACHE_PATH) -> dict:
    existing = load_lineup_cache(path)
    cache = {lineup_storage_key(lineup): lineup for lineup in existing}
    snapshot = dict(snapshot)
    snapshot.setdefault("retrieved_at", _timestamp())
    cache[lineup_storage_key(snapshot)] = snapshot
    updated = list(cache.values())
    save_lineup_cache(updated, path)
    return snapshot


def find_cached_lineup(
    *,
    game_date: str,
    team: str,
    opponent_team: str,
    home_start: bool,
    path: Path = LINEUP_CACHE_PATH,
) -> dict | None:
    key = "|".join([game_date, team.upper(), opponent_team.upper(), str(int(bool(home_start)))])
    for lineup in load_lineup_cache(path):
        if lineup_storage_key(lineup) == key:
            return lineup
    return None
