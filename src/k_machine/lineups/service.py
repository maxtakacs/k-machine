from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import requests

from k_machine.config import LINEUP_CACHE_PATH, LINEUP_MATCHUP_FEATURES, RAW_DATA_DIR
from k_machine.data.io import read_parquet_quietly
from k_machine.features.baseline import resolve_pitcher_name
from k_machine.lineups.cache import find_cached_lineup, persist_lineup_snapshot


MLB_SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"
MLB_BOXSCORE_URL = "https://statsapi.mlb.com/api/v1/game/{game_pk}/boxscore"
MLB_TEAMS_URL = "https://statsapi.mlb.com/api/v1/teams"
MLB_TEAM_ROSTER_URL = "https://statsapi.mlb.com/api/v1/teams/{team_id}/roster"
STATCAST_MONTHLY_DIR = RAW_DATA_DIR / "statcast_monthly"
LINEUP_WINDOWS = {"365d": 365, "730d": 730}
STRIKEOUT_EVENTS = {"strikeout", "strikeout_double_play"}
LINEUP_LOOKUP_RETRY_ATTEMPTS = 4
LINEUP_LOOKUP_RETRY_BACKOFF_SECONDS = 1.5
POSITION_ALIASES = {
    "CATCHER": "C",
    "FIRST BASE": "1B",
    "SECOND BASE": "2B",
    "THIRD BASE": "3B",
    "SHORTSTOP": "SS",
    "LEFT FIELD": "LF",
    "CENTER FIELD": "CF",
    "RIGHT FIELD": "RF",
    "DESIGNATED HITTER": "DH",
    "OUTFIELD": "OF",
    "INFIELD": "IF",
}
SIMILAR_POSITIONS = {
    "C": ["C", "1B"],
    "1B": ["1B", "DH", "3B"],
    "2B": ["2B", "SS", "3B"],
    "3B": ["3B", "SS", "2B", "1B"],
    "SS": ["SS", "2B", "3B"],
    "LF": ["LF", "RF", "CF", "OF"],
    "CF": ["CF", "LF", "RF", "OF"],
    "RF": ["RF", "CF", "LF", "OF"],
    "OF": ["OF", "LF", "CF", "RF"],
    "DH": ["DH", "1B", "LF", "RF", "OF"],
}


@dataclass(frozen=True)
class LineupContext:
    available: bool
    status: str
    source: str
    message: str
    hitters: list[dict]
    overrides: dict[str, float]
    is_official: bool = False
    official_last_checked_at: str | None = None
    official_last_check_result: str | None = None
    derived_from_game_pk: int | None = None
    derived_from_pitcher_hand: str | None = None
    replacement_count: int = 0
    replacement_details: list[dict] = field(default_factory=list)


def _timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _default_lineup_snapshot() -> dict[str, float]:
    snapshot: dict[str, float] = {}
    for suffix in LINEUP_WINDOWS:
        snapshot[f"lineup_bvp_batters_seen_last_{suffix}"] = 0.0
        snapshot[f"lineup_bvp_pas_last_{suffix}"] = 0.0
        snapshot[f"lineup_bvp_strikeouts_last_{suffix}"] = 0.0
        snapshot[f"lineup_bvp_k_rate_last_{suffix}"] = np.nan
        snapshot[f"lineup_bvp_avg_batter_k_rate_last_{suffix}"] = np.nan
        snapshot[f"lineup_batters_with_pitcher_hand_history_last_{suffix}"] = 0.0
        snapshot[f"lineup_avg_batter_k_rate_vs_pitcher_hand_last_{suffix}"] = np.nan
        snapshot[f"lineup_lefty_batter_k_rate_vs_pitcher_hand_last_{suffix}"] = np.nan
        snapshot[f"lineup_righty_batter_k_rate_vs_pitcher_hand_last_{suffix}"] = np.nan
    snapshot["lineup_lefty_share"] = np.nan
    snapshot["lineup_righty_share"] = np.nan
    return snapshot


def _get_json_with_retries(
    url: str,
    *,
    params: dict | None = None,
    timeout: int = 30,
    attempts: int = LINEUP_LOOKUP_RETRY_ATTEMPTS,
    backoff_seconds: float = LINEUP_LOOKUP_RETRY_BACKOFF_SECONDS,
) -> dict:
    last_error: Exception | None = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            last_error = exc
            if attempt >= max(1, attempts):
                break
            time.sleep(backoff_seconds * attempt)
    assert last_error is not None
    raise last_error


def _normalize_position(raw_position: object) -> str | None:
    position = str(raw_position or "").strip().upper()
    if not position:
        return None
    position = POSITION_ALIASES.get(position, position)
    if position in {"P", "PH", "PR"}:
        return None
    return position


def _snapshot_is_official(snapshot: dict | None) -> bool:
    status = str((snapshot or {}).get("status", "")).strip().lower()
    return status in {"confirmed", "historical_actual"}


def _official_check_metadata(*, result: str) -> dict[str, str]:
    return {
        "official_last_checked_at": _timestamp(),
        "official_last_check_result": result,
    }


def _with_snapshot_metadata(snapshot: dict, **metadata: object) -> dict:
    updated = dict(snapshot)
    for key, value in metadata.items():
        if value is not None:
            updated[key] = value
    return updated


def _mark_projected_snapshot_official_attempt(snapshot: dict, *, result: str) -> dict:
    return _with_snapshot_metadata(snapshot, **_official_check_metadata(result=result))


def _normalize_lineup_stand(raw_stand: object, pitcher_hand: str) -> str | None:
    stand = str(raw_stand or "").upper()
    if stand in {"L", "R"}:
        return stand
    if stand == "S":
        return "L" if str(pitcher_hand).upper() == "R" else "R"
    return None


def _lineup_override_snapshot(
    *,
    hitters: list[dict],
    pitcher_id: int,
    pitcher_hand: str,
    history_frame: pd.DataFrame,
    cutoff_date: pd.Timestamp,
) -> dict[str, float]:
    snapshot = _default_lineup_snapshot()
    if not hitters or history_frame.empty:
        return snapshot

    normalized_hitters = [
        {
            **hitter,
            "stand": _normalize_lineup_stand(hitter.get("stand"), pitcher_hand),
        }
        for hitter in hitters
        if hitter.get("batter") is not None
    ]
    valid_stands = [str(hitter["stand"]) for hitter in normalized_hitters if hitter.get("stand") in {"L", "R"}]
    if valid_stands:
        lefty_count = sum(1 for stand in valid_stands if stand == "L")
        righty_count = sum(1 for stand in valid_stands if stand == "R")
        total_count = len(valid_stands)
        snapshot["lineup_lefty_share"] = float(lefty_count / total_count)
        snapshot["lineup_righty_share"] = float(righty_count / total_count)

    bvp_history_lookup: dict[int, list[tuple[pd.Timestamp, int]]] = {}
    for batter_id, group in history_frame.loc[history_frame["pitcher"] == int(pitcher_id)].groupby("batter", sort=False):
        bvp_history_lookup[int(batter_id)] = [
            (pd.Timestamp(row.game_date), int(row.is_strikeout))
            for row in group.sort_values(["game_date", "game_pk", "at_bat_number"]).itertuples(index=False)
        ]
    hand_history_lookup: dict[int, list[tuple[pd.Timestamp, int]]] = {}
    for batter_id, group in history_frame.loc[
        history_frame["p_throws"].astype(str).str.upper() == str(pitcher_hand).upper()
    ].groupby("batter", sort=False):
        hand_history_lookup[int(batter_id)] = [
            (pd.Timestamp(row.game_date), int(row.is_strikeout))
            for row in group.sort_values(["game_date", "game_pk", "at_bat_number"]).itertuples(index=False)
        ]

    for suffix, window_days in LINEUP_WINDOWS.items():
        window_start = pd.to_datetime(cutoff_date).normalize() - pd.Timedelta(days=window_days)
        batters_seen = 0
        total_pas = 0
        total_strikeouts = 0
        batter_k_rates: list[float] = []
        hand_batters_seen = 0
        hand_k_rates: list[float] = []
        hand_lefty_k_rates: list[float] = []
        hand_righty_k_rates: list[float] = []
        for hitter in normalized_hitters:
            batter_id = int(hitter["batter"])
            matchup_history = bvp_history_lookup.get(batter_id, [])
            window_history = [entry for entry in matchup_history if entry[0] >= window_start]
            if window_history:
                pa_count = len(window_history)
                strikeouts = sum(entry[1] for entry in window_history)
                batters_seen += 1
                total_pas += pa_count
                total_strikeouts += strikeouts
                batter_k_rates.append(strikeouts / pa_count)
            hand_history = hand_history_lookup.get(batter_id, [])
            hand_window_history = [entry for entry in hand_history if entry[0] >= window_start]
            if not hand_window_history:
                continue
            hand_pa_count = len(hand_window_history)
            hand_rate = sum(entry[1] for entry in hand_window_history) / hand_pa_count
            hand_batters_seen += 1
            hand_k_rates.append(hand_rate)
            if hitter.get("stand") == "L":
                hand_lefty_k_rates.append(hand_rate)
            elif hitter.get("stand") == "R":
                hand_righty_k_rates.append(hand_rate)

        snapshot[f"lineup_bvp_batters_seen_last_{suffix}"] = float(batters_seen)
        snapshot[f"lineup_bvp_pas_last_{suffix}"] = float(total_pas)
        snapshot[f"lineup_bvp_strikeouts_last_{suffix}"] = float(total_strikeouts)
        snapshot[f"lineup_bvp_k_rate_last_{suffix}"] = (
            float(total_strikeouts / total_pas) if total_pas else np.nan
        )
        snapshot[f"lineup_bvp_avg_batter_k_rate_last_{suffix}"] = (
            float(np.mean(batter_k_rates)) if batter_k_rates else np.nan
        )
        snapshot[f"lineup_batters_with_pitcher_hand_history_last_{suffix}"] = float(hand_batters_seen)
        snapshot[f"lineup_avg_batter_k_rate_vs_pitcher_hand_last_{suffix}"] = (
            float(np.mean(hand_k_rates)) if hand_k_rates else np.nan
        )
        snapshot[f"lineup_lefty_batter_k_rate_vs_pitcher_hand_last_{suffix}"] = (
            float(np.mean(hand_lefty_k_rates)) if hand_lefty_k_rates else np.nan
        )
        snapshot[f"lineup_righty_batter_k_rate_vs_pitcher_hand_last_{suffix}"] = (
            float(np.mean(hand_righty_k_rates)) if hand_righty_k_rates else np.nan
        )
    return snapshot


def _month_chunks(start_date: pd.Timestamp, end_date: pd.Timestamp) -> list[tuple[str, str]]:
    start = pd.to_datetime(start_date).normalize()
    end = pd.to_datetime(end_date).normalize()
    chunks: list[tuple[str, str]] = []
    cursor = start.replace(day=1)
    while cursor <= end:
        chunk_end = min(cursor + pd.offsets.MonthEnd(0), end.replace(day=1) + pd.offsets.MonthEnd(0))
        chunks.append((cursor.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))
        cursor = chunk_end + pd.Timedelta(days=1)
    return chunks


def _monthly_cache_path(chunk_start: str, chunk_end: str) -> Path:
    return STATCAST_MONTHLY_DIR / f"statcast_{chunk_start}_{chunk_end}.parquet"


_MONTHLY_CACHE_FILENAME_PATTERN = re.compile(r"^statcast_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})\.parquet$")


@lru_cache(maxsize=256)
def _resolved_monthly_cache_path(chunk_start: str, chunk_end: str) -> Path:
    exact_path = _monthly_cache_path(chunk_start, chunk_end)
    if exact_path.exists():
        return exact_path

    available_matches: list[tuple[pd.Timestamp, Path]] = []
    for candidate in STATCAST_MONTHLY_DIR.glob(f"statcast_{chunk_start}_*.parquet"):
        match = _MONTHLY_CACHE_FILENAME_PATTERN.match(candidate.name)
        if not match or match.group(1) != chunk_start:
            continue
        available_matches.append((pd.to_datetime(match.group(2)).normalize(), candidate))
    if not available_matches:
        return exact_path

    requested_end = pd.to_datetime(chunk_end).normalize()
    covering_matches = [entry for entry in available_matches if entry[0] >= requested_end]
    if covering_matches:
        return min(covering_matches, key=lambda entry: entry[0])[1]
    return max(available_matches, key=lambda entry: entry[0])[1]


def _load_cached_statcast_window(start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    normalized_start = pd.to_datetime(start_date).normalize()
    normalized_end = pd.to_datetime(end_date).normalize()
    for chunk_start, chunk_end in _month_chunks(start_date, end_date):
        path = _resolved_monthly_cache_path(chunk_start, chunk_end)
        if not path.exists():
            continue
        try:
            frame = read_parquet_quietly(
                path,
                columns=[
                    "game_date",
                    "game_pk",
                    "at_bat_number",
                    "pitcher",
                    "batter",
                    "stand",
                    "p_throws",
                    "events",
                    "inning_topbot",
                    "home_team",
                    "away_team",
                ],
            )
        except Exception:  # noqa: BLE001
            continue
        if frame.empty:
            continue
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True)
    frame["game_date"] = pd.to_datetime(frame["game_date"]).dt.normalize()
    frame["batting_team"] = np.where(
        frame["inning_topbot"].astype(str).str.casefold() == "top",
        frame["away_team"].astype(str).str.upper(),
        frame["home_team"].astype(str).str.upper(),
    )
    return frame[(frame["game_date"] >= normalized_start) & (frame["game_date"] <= normalized_end)].copy()


def _historical_actual_lineup(
    *,
    game_date: pd.Timestamp,
    opponent_team: str,
    pitcher_id: int,
    home_start: bool,
    pitcher_team: str,
) -> dict | None:
    raw = _load_cached_statcast_window(game_date, game_date)
    if raw.empty:
        return None
    game_rows = raw[
        (raw["game_date"] == pd.to_datetime(game_date).normalize())
        & (raw["batting_team"].astype(str).str.upper() == opponent_team.upper())
        & (raw["pitcher"] == int(pitcher_id))
    ].copy()
    if game_rows.empty:
        return None
    lineup_rows = (
        game_rows.sort_values(["game_pk", "at_bat_number"])
        .drop_duplicates(subset=["game_pk", "batter"], keep="first")
        .groupby("game_pk", sort=False)
        .head(9)
    )
    if lineup_rows.empty:
        return None
    first_game_pk = int(lineup_rows.iloc[0]["game_pk"])
    hitters = []
    for slot, row in enumerate(
        lineup_rows[lineup_rows["game_pk"] == first_game_pk].sort_values("at_bat_number").itertuples(index=False),
        start=1,
    ):
        hitters.append(
            {
                "batter": int(row.batter),
                "name": None,
                "stand": str(row.stand) if pd.notna(row.stand) else None,
                "lineup_slot": slot,
            }
        )
    if not hitters:
        return None
    return {
        "game_date": pd.to_datetime(game_date).strftime("%Y-%m-%d"),
        "game_pk": first_game_pk,
        "team": opponent_team.upper(),
        "opponent_team": pitcher_team.upper(),
        "home_start": bool(home_start),
        "status": "historical_actual",
        "source": "statcast_actual",
        "retrieved_at": _timestamp(),
        "hitters": hitters,
    }


def _fetch_schedule_games(game_date: pd.Timestamp) -> list[dict]:
    payload = _get_json_with_retries(
        MLB_SCHEDULE_URL,
        params={"sportId": 1, "date": pd.to_datetime(game_date).strftime("%Y-%m-%d")},
        timeout=30,
    )
    dates = payload.get("dates", [])
    if not dates:
        return []
    return dates[0].get("games", [])


def _match_scheduled_game(
    *,
    games: list[dict],
    pitcher_team: str,
    opponent_team: str,
    home_start: bool,
) -> dict | None:
    for game in games:
        away_team = resolve_team_code_from_api_team(game.get("teams", {}).get("away", {}).get("team", {}))
        home_team = resolve_team_code_from_api_team(game.get("teams", {}).get("home", {}).get("team", {}))
        if home_start and home_team == pitcher_team.upper() and away_team == opponent_team.upper():
            return game
        if not home_start and away_team == pitcher_team.upper() and home_team == opponent_team.upper():
            return game
    return None


def _resolve_game_pk(
    *,
    game_date: pd.Timestamp,
    pitcher_team: str,
    opponent_team: str,
    home_start: bool,
) -> int | None:
    games = _fetch_schedule_games(game_date)
    matched_game = _match_scheduled_game(
        games=games,
        pitcher_team=pitcher_team,
        opponent_team=opponent_team,
        home_start=home_start,
    )
    return int(matched_game["gamePk"]) if matched_game is not None else None


def _resolve_scheduled_matchup_game(
    *,
    game_date: pd.Timestamp,
    pitcher_team: str,
    opponent_team: str,
    home_start: bool,
) -> dict | None:
    games = _fetch_schedule_games(game_date)
    return _match_scheduled_game(
        games=games,
        pitcher_team=pitcher_team,
        opponent_team=opponent_team,
        home_start=home_start,
    )


def _fetch_boxscore_payload(game_pk: int) -> dict:
    return _get_json_with_retries(MLB_BOXSCORE_URL.format(game_pk=game_pk), timeout=30)


def _extract_lineup_hitters_from_team_payload(team_payload: dict) -> list[dict]:
    batters = team_payload.get("batters", []) or []
    if len(batters) < 9:
        return []
    players = team_payload.get("players", {})
    hitters: list[dict] = []
    for slot, batter_id in enumerate(batters[:9], start=1):
        player = players.get(f"ID{batter_id}", {})
        person = player.get("person", {})
        bat_side = player.get("batSide", {})
        position = player.get("position", {})
        hitters.append(
            {
                "batter": int(batter_id),
                "name": str(person.get("fullName", "")).strip() or None,
                "stand": str(bat_side.get("code", "")).strip() or None,
                "lineup_slot": slot,
                "position": _normalize_position(position.get("abbreviation") or position.get("name")),
            }
        )
    return hitters


def _team_payload_for_code(boxscore_payload: dict, team_code: str) -> dict | None:
    for team_payload in (boxscore_payload.get("teams", {}) or {}).values():
        abbreviation = resolve_team_code_from_api_team(team_payload.get("team", {}))
        if abbreviation == team_code.upper():
            return team_payload
    return None


@lru_cache(maxsize=1)
def _team_lookup_maps() -> tuple[dict[str, int], dict[int, str], dict[str, str]]:
    teams = _get_json_with_retries(MLB_TEAMS_URL, params={"sportId": 1}, timeout=30).get("teams", [])
    code_to_id: dict[str, int] = {}
    id_to_code: dict[int, str] = {}
    name_to_code: dict[str, str] = {}
    for team in teams:
        team_id = team.get("id")
        team_code = str(team.get("abbreviation", "")).strip().upper()
        if team_id is None or not team_code:
            continue
        normalized_team_id = int(team_id)
        code_to_id[team_code] = normalized_team_id
        id_to_code[normalized_team_id] = team_code
        team_name = str(team.get("name", "")).strip()
        if team_name:
            name_to_code[team_name.casefold()] = team_code
    return code_to_id, id_to_code, name_to_code


def resolve_team_code_from_api_team(team_payload: dict) -> str:
    team_code = str(team_payload.get("abbreviation", "")).strip().upper()
    if team_code:
        return team_code
    _, id_to_code, name_to_code = _team_lookup_maps()
    team_id = team_payload.get("id")
    if team_id is not None:
        resolved_from_id = id_to_code.get(int(team_id))
        if resolved_from_id:
            return resolved_from_id
    team_name = str(team_payload.get("name", "")).strip()
    if team_name:
        return name_to_code.get(team_name.casefold(), "")
    return ""


def _resolve_team_id(team_code: str) -> int | None:
    code_to_id, _, _ = _team_lookup_maps()
    return code_to_id.get(str(team_code or "").upper())


def _fetch_active_roster(team_id: int) -> list[dict]:
    roster = _get_json_with_retries(
        MLB_TEAM_ROSTER_URL.format(team_id=team_id),
        params={"rosterType": "active", "hydrate": "person"},
        timeout=30,
    ).get("roster", [])
    players: list[dict] = []
    for row in roster:
        person = row.get("person", {})
        person_id = person.get("id")
        if person_id is None:
            continue
        position = row.get("position", {}) or {}
        normalized_position = _normalize_position(position.get("abbreviation") or position.get("name"))
        if normalized_position is None:
            continue
        players.append(
            {
                "batter": int(person_id),
                "name": str(person.get("fullName", "")).strip() or None,
                "position": normalized_position,
            }
        )
    return players


@lru_cache(maxsize=2048)
def _fetch_player_bat_side(player_id: int) -> str | None:
    people = _get_json_with_retries(f"https://statsapi.mlb.com/api/v1/people/{int(player_id)}", timeout=30).get(
        "people", []
    )
    if not people:
        return None
    bat_side = people[0].get("batSide", {}) or {}
    code = str(bat_side.get("code", "")).strip().upper()
    return code or None


def _fetch_confirmed_lineup(
    *,
    game_date: pd.Timestamp,
    pitcher_team: str,
    opponent_team: str,
    home_start: bool,
) -> dict | None:
    game_pk = _resolve_game_pk(
        game_date=game_date,
        pitcher_team=pitcher_team,
        opponent_team=opponent_team,
        home_start=home_start,
    )
    if game_pk is None:
        return None
    payload = _fetch_boxscore_payload(game_pk)
    team_key = "away" if home_start else "home"
    team_payload = payload.get("teams", {}).get(team_key, {})
    hitters = _extract_lineup_hitters_from_team_payload(team_payload)
    if len(hitters) < 9:
        return None
    return {
        "game_date": pd.to_datetime(game_date).strftime("%Y-%m-%d"),
        "game_pk": int(game_pk),
        "team": opponent_team.upper(),
        "opponent_team": pitcher_team.upper(),
        "home_start": bool(home_start),
        "status": "confirmed",
        "source": "statsapi_confirmed",
        "retrieved_at": _timestamp(),
        "hitters": hitters,
    }


def _lineup_from_game(
    *,
    game_date: pd.Timestamp,
    game_pk: int,
    batting_team: str,
) -> dict | None:
    raw = _load_cached_statcast_window(game_date, game_date)
    if raw.empty:
        return None
    lineup_rows = (
        raw[
            (raw["game_date"] == pd.to_datetime(game_date).normalize())
            & (raw["game_pk"] == int(game_pk))
            & (raw["batting_team"].astype(str).str.upper() == batting_team.upper())
        ]
        .sort_values("at_bat_number")
        .drop_duplicates(subset=["game_pk", "batter"], keep="first")
        .head(9)
    )
    if len(lineup_rows) < 9:
        return None
    hitters = [
        {
            "batter": int(row.batter),
            "name": None,
            "stand": str(row.stand).strip().upper() if pd.notna(row.stand) else None,
            "lineup_slot": slot,
            "position": None,
        }
        for slot, row in enumerate(lineup_rows.itertuples(index=False), start=1)
    ]
    try:
        payload = _fetch_boxscore_payload(int(game_pk))
    except Exception:  # noqa: BLE001
        payload = {}
    team_payload = _team_payload_for_code(payload, batting_team) if payload else None
    players = (team_payload or {}).get("players", {})
    for hitter in hitters:
        player = players.get(f"ID{hitter['batter']}", {})
        person = player.get("person", {}) or {}
        bat_side = player.get("batSide", {}) or {}
        position = player.get("position", {}) or {}
        hitter["name"] = str(person.get("fullName", "")).strip() or hitter["name"]
        hitter["stand"] = str(bat_side.get("code", "")).strip() or hitter["stand"]
        hitter["position"] = _normalize_position(position.get("abbreviation") or position.get("name"))
    return {
        "game_date": pd.to_datetime(game_date).strftime("%Y-%m-%d"),
        "game_pk": int(game_pk),
        "team": batting_team.upper(),
        "hitters": hitters,
    }


def _most_recent_same_hand_game(
    *,
    starts: pd.DataFrame,
    opponent_team: str,
    pitcher_hand: str,
    game_date: pd.Timestamp,
) -> pd.Series | None:
    normalized_date = pd.to_datetime(game_date).normalize()
    target_season = normalized_date.year
    candidates = starts[
        (starts["batting_team"].astype(str).str.upper() == opponent_team.upper())
        & (starts["p_throws"].astype(str).str.upper() == str(pitcher_hand).upper())
        & (pd.to_datetime(starts["game_date"]) < normalized_date)
        & (pd.to_datetime(starts["game_date"]).dt.year == target_season)
    ].sort_values(["game_date", "game_pk"])
    if candidates.empty:
        return None
    return candidates.iloc[-1]


def _replacement_search_positions(position: str | None) -> list[str]:
    normalized = _normalize_position(position)
    if normalized is None:
        return []
    return list(dict.fromkeys(SIMILAR_POSITIONS.get(normalized, [normalized])))


def _select_replacement_hitter(
    *,
    target_hitter: dict,
    active_roster: list[dict],
    used_batter_ids: set[int],
) -> dict | None:
    search_positions = _replacement_search_positions(target_hitter.get("position"))
    if not search_positions:
        return None
    available = [player for player in active_roster if int(player["batter"]) not in used_batter_ids]
    for position in search_positions:
        matches = [player for player in available if _normalize_position(player.get("position")) == position]
        if matches:
            return sorted(matches, key=lambda player: (str(player.get("name") or ""), int(player["batter"])))[0]
    return None


def _build_projected_lineup_from_recent_game(
    *,
    starts: pd.DataFrame,
    pitcher_team: str,
    opponent_team: str,
    pitcher_hand: str,
    game_date: pd.Timestamp,
    home_start: bool,
) -> dict | None:
    recent_game = _most_recent_same_hand_game(
        starts=starts,
        opponent_team=opponent_team,
        pitcher_hand=pitcher_hand,
        game_date=game_date,
    )
    if recent_game is None or pd.isna(recent_game.get("game_pk")):
        return None
    prior_lineup = _lineup_from_game(
        game_date=pd.to_datetime(recent_game["game_date"]).normalize(),
        game_pk=int(recent_game["game_pk"]),
        batting_team=opponent_team,
    )
    if prior_lineup is None:
        return None
    team_id = _resolve_team_id(opponent_team)
    if team_id is None:
        return None
    active_roster = _fetch_active_roster(team_id)
    if not active_roster:
        return None

    active_by_id = {int(player["batter"]): player for player in active_roster}
    used_batter_ids: set[int] = set()
    replacement_details: list[dict] = []
    projected_hitters: list[dict] = []

    for hitter in sorted(prior_lineup["hitters"], key=lambda row: int(row["lineup_slot"])):
        batter_id = int(hitter["batter"])
        active_player = active_by_id.get(batter_id)
        if active_player is not None and batter_id not in used_batter_ids:
            projected_hitters.append(
                {
                    **hitter,
                    "name": active_player.get("name") or hitter.get("name"),
                    "position": _normalize_position(hitter.get("position") or active_player.get("position")),
                }
            )
            used_batter_ids.add(batter_id)
            continue

        replacement = _select_replacement_hitter(
            target_hitter=hitter,
            active_roster=active_roster,
            used_batter_ids=used_batter_ids,
        )
        if replacement is None:
            return None
        replacement_batter_id = int(replacement["batter"])
        try:
            replacement_stand = _fetch_player_bat_side(replacement_batter_id)
        except Exception:  # noqa: BLE001
            replacement_stand = None
        projected_hitters.append(
            {
                "batter": replacement_batter_id,
                "name": replacement.get("name"),
                "stand": replacement_stand,
                "lineup_slot": int(hitter["lineup_slot"]),
                "position": _normalize_position(replacement.get("position")),
            }
        )
        used_batter_ids.add(replacement_batter_id)
        replacement_details.append(
            {
                "lineup_slot": int(hitter["lineup_slot"]),
                "replaced_batter": batter_id,
                "replaced_name": hitter.get("name"),
                "replaced_position": _normalize_position(hitter.get("position")),
                "replacement_batter": replacement_batter_id,
                "replacement_name": replacement.get("name"),
                "replacement_position": _normalize_position(replacement.get("position")),
            }
        )

    scheduled_game = _resolve_scheduled_matchup_game(
        game_date=game_date,
        pitcher_team=pitcher_team,
        opponent_team=opponent_team,
        home_start=home_start,
    )
    return {
        "game_date": pd.to_datetime(game_date).strftime("%Y-%m-%d"),
        "game_pk": int(scheduled_game["gamePk"]) if scheduled_game is not None else None,
        "team": opponent_team.upper(),
        "opponent_team": pitcher_team.upper(),
        "home_start": bool(home_start),
        "status": "projected",
        "source": "same_hand_recent_game",
        "retrieved_at": _timestamp(),
        "hitters": projected_hitters,
        "derived_from_game_pk": int(prior_lineup["game_pk"]),
        "derived_from_pitcher_hand": str(pitcher_hand).upper(),
        "replacement_count": len(replacement_details),
        "replacement_details": replacement_details,
    }


def resolve_matchup_lineup(
    *,
    starts: pd.DataFrame,
    pitcher: str,
    pitcher_team: str,
    opponent_team: str,
    game_date: pd.Timestamp,
    home_start: bool,
    attempt_final_confirmation: bool = True,
) -> dict | None:
    normalized_date = pd.to_datetime(game_date).normalize()
    normalized_pitcher_team = pitcher_team.upper()
    normalized_opponent = opponent_team.upper()
    today = pd.Timestamp.today().normalize()

    resolved_pitcher = resolve_pitcher_name(starts, pitcher)
    pitcher_history = starts[
        (starts["player_name"] == resolved_pitcher)
        & (pd.to_datetime(starts["game_date"]) <= normalized_date)
    ].sort_values("game_date")
    if pitcher_history.empty:
        return None
    if not normalized_pitcher_team:
        normalized_pitcher_team = str(pitcher_history.iloc[-1].get("pitcher_team") or "").upper()
    pitcher_id = int(pitcher_history.iloc[-1]["pitcher"])
    pitcher_hand = str(pitcher_history.iloc[-1]["p_throws"]).upper()
    cached = find_cached_lineup(
        game_date=normalized_date.strftime("%Y-%m-%d"),
        team=normalized_opponent,
        opponent_team=normalized_pitcher_team,
        home_start=home_start,
        path=LINEUP_CACHE_PATH,
    )
    if cached is not None and _snapshot_is_official(cached):
        return cached

    if normalized_date < today:
        historical = _historical_actual_lineup(
            game_date=normalized_date,
            opponent_team=normalized_opponent,
            pitcher_id=pitcher_id,
            home_start=home_start,
            pitcher_team=normalized_pitcher_team,
        )
        if historical is not None:
            return persist_lineup_snapshot(historical, LINEUP_CACHE_PATH)
        return None

    official_check_result = "not_attempted"
    try:
        confirmed = (
            _fetch_confirmed_lineup(
                game_date=normalized_date,
                pitcher_team=normalized_pitcher_team,
                opponent_team=normalized_opponent,
                home_start=home_start,
            )
            if attempt_final_confirmation
            else None
        )
        if attempt_final_confirmation:
            official_check_result = "confirmed" if confirmed is not None else "not_found"
    except Exception:  # noqa: BLE001
        confirmed = None
        if attempt_final_confirmation:
            official_check_result = "lookup_error"
    if confirmed is not None:
        return persist_lineup_snapshot(confirmed, LINEUP_CACHE_PATH)

    if cached is not None:
        if attempt_final_confirmation and not _snapshot_is_official(cached):
            cached = persist_lineup_snapshot(
                _mark_projected_snapshot_official_attempt(cached, result=official_check_result),
                LINEUP_CACHE_PATH,
            )
        return cached

    projected = _build_projected_lineup_from_recent_game(
        starts=starts,
        pitcher_team=normalized_pitcher_team,
        opponent_team=normalized_opponent,
        pitcher_hand=pitcher_hand,
        game_date=normalized_date,
        home_start=home_start,
    )
    if projected is None:
        return None
    if attempt_final_confirmation:
        projected = _mark_projected_snapshot_official_attempt(projected, result=official_check_result)
    return persist_lineup_snapshot(projected, LINEUP_CACHE_PATH)


def build_matchup_lineup_context(
    *,
    starts: pd.DataFrame,
    pitcher: str,
    pitcher_team: str,
    opponent_team: str,
    game_date: pd.Timestamp,
    home_start: bool,
    attempt_final_confirmation: bool = True,
) -> LineupContext:
    normalized_date = pd.to_datetime(game_date).normalize()
    resolved_pitcher = resolve_pitcher_name(starts, pitcher)
    pitcher_history = starts[
        (starts["player_name"] == resolved_pitcher)
        & (pd.to_datetime(starts["game_date"]) < normalized_date)
    ].sort_values("game_date")
    if pitcher_history.empty:
        return LineupContext(
            available=False,
            status="missing",
            source="none",
            message=f"No historical rows were found for pitcher '{resolved_pitcher}' before {normalized_date.date()}.",
            hitters=[],
            overrides=_default_lineup_snapshot(),
            official_last_check_result="not_attempted",
        )

    lineup_snapshot = resolve_matchup_lineup(
        starts=starts,
        pitcher=resolved_pitcher,
        pitcher_team=pitcher_team,
        opponent_team=opponent_team,
        game_date=normalized_date,
        home_start=home_start,
        attempt_final_confirmation=attempt_final_confirmation,
    )
    if lineup_snapshot is None:
        return LineupContext(
            available=False,
            status="missing",
            source="none",
            message="No projected, confirmed, or historical actual lineup was available for this matchup.",
            hitters=[],
            overrides=_default_lineup_snapshot(),
            official_last_check_result=("not_found" if attempt_final_confirmation else "not_attempted"),
        )

    pitcher_id = int(pitcher_history.iloc[-1]["pitcher"])
    pitcher_hand = str(pitcher_history.iloc[-1]["p_throws"])
    hitters = [dict(hitter) for hitter in lineup_snapshot.get("hitters", []) if hitter.get("batter") is not None]
    batter_ids = [int(hitter["batter"]) for hitter in hitters]
    history_start = normalized_date - pd.Timedelta(days=max(LINEUP_WINDOWS.values()))
    raw = _load_cached_statcast_window(history_start, normalized_date)
    if raw.empty:
        overrides = _default_lineup_snapshot()
    else:
        pa_history = (
            raw[
                (raw["batter"].isin(batter_ids))
                & (pd.to_datetime(raw["game_date"]) < normalized_date)
            ]
            .sort_values(["game_date", "game_pk", "at_bat_number"])
            .drop_duplicates(subset=["game_pk", "at_bat_number"], keep="last")
            .copy()
        )
        if pa_history.empty:
            overrides = _default_lineup_snapshot()
        else:
            pa_history["is_strikeout"] = pa_history["events"].isin(STRIKEOUT_EVENTS).astype(int)
            overrides = _lineup_override_snapshot(
                hitters=hitters,
                pitcher_id=pitcher_id,
                pitcher_hand=pitcher_hand,
                history_frame=pa_history.loc[
                    :,
                    ["game_date", "game_pk", "at_bat_number", "pitcher", "batter", "p_throws", "is_strikeout"],
                ],
                cutoff_date=normalized_date,
            )

    status = str(lineup_snapshot.get("status", "unknown"))
    is_official = _snapshot_is_official(lineup_snapshot)
    replacement_count = int(lineup_snapshot.get("replacement_count", 0) or 0)
    derived_from_game_pk = (
        int(lineup_snapshot["derived_from_game_pk"])
        if lineup_snapshot.get("derived_from_game_pk") is not None
        else None
    )
    derived_from_pitcher_hand = (
        str(lineup_snapshot.get("derived_from_pitcher_hand")).upper()
        if lineup_snapshot.get("derived_from_pitcher_hand") is not None
        else None
    )
    if is_official:
        message = f"{len(batter_ids)} hitters loaded from official {status.replace('_', ' ')} lineup."
    elif status == "projected":
        message = (
            f"{len(batter_ids)} projected hitters built from most recent same-season {derived_from_pitcher_hand or '?'}HP game"
            f"{f' with {replacement_count} active-roster replacement(s)' if replacement_count else ''}."
        )
    else:
        message = f"{len(batter_ids)} hitters loaded from {status.replace('_', ' ')} lineup cache."

    return LineupContext(
        available=True,
        status=status,
        source=str(lineup_snapshot.get("source", "unknown")),
        message=message,
        hitters=list(lineup_snapshot.get("hitters", [])),
        overrides=overrides,
        is_official=is_official,
        official_last_checked_at=lineup_snapshot.get("official_last_checked_at"),
        official_last_check_result=lineup_snapshot.get("official_last_check_result"),
        derived_from_game_pk=derived_from_game_pk,
        derived_from_pitcher_hand=derived_from_pitcher_hand,
        replacement_count=replacement_count,
        replacement_details=list(lineup_snapshot.get("replacement_details", [])),
    )


def build_fallback_lineup_context(reason: str) -> LineupContext:
    return LineupContext(
        available=False,
        status="fallback",
        source="none",
        message=reason,
        hitters=[],
        overrides=_default_lineup_snapshot(),
        official_last_check_result="not_attempted",
    )


def lineup_feature_values(feature_row: dict) -> dict[str, float]:
    return {
        feature_name: float(feature_row[feature_name])
        for feature_name in LINEUP_MATCHUP_FEATURES
        if feature_name in feature_row and pd.notna(feature_row[feature_name])
    }
