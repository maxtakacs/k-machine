from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from k_machine.config import LINEUP_CACHE_PATH, LINEUP_MATCHUP_FEATURES, RAW_DATA_DIR
from k_machine.data.io import read_parquet_quietly
from k_machine.features.baseline import resolve_pitcher_name
from k_machine.lineups.cache import find_cached_lineup, persist_lineup_snapshot


MLB_SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"
MLB_BOXSCORE_URL = "https://statsapi.mlb.com/api/v1/game/{game_pk}/boxscore"
STATCAST_MONTHLY_DIR = RAW_DATA_DIR / "statcast_monthly"
LINEUP_WINDOWS = {"365d": 365, "730d": 730}
STRIKEOUT_EVENTS = {"strikeout", "strikeout_double_play"}


@dataclass(frozen=True)
class LineupContext:
    available: bool
    status: str
    source: str
    message: str
    hitters: list[dict]
    overrides: dict[str, float]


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


def _load_cached_statcast_window(start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    normalized_start = pd.to_datetime(start_date).normalize()
    normalized_end = pd.to_datetime(end_date).normalize()
    for chunk_start, chunk_end in _month_chunks(start_date, end_date):
        path = _monthly_cache_path(chunk_start, chunk_end)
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
    response = requests.get(
        MLB_SCHEDULE_URL,
        params={"sportId": 1, "date": pd.to_datetime(game_date).strftime("%Y-%m-%d")},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    dates = payload.get("dates", [])
    if not dates:
        return []
    return dates[0].get("games", [])


def _resolve_game_pk(
    *,
    game_date: pd.Timestamp,
    pitcher_team: str,
    opponent_team: str,
    home_start: bool,
) -> int | None:
    games = _fetch_schedule_games(game_date)
    for game in games:
        away_team = str(game.get("teams", {}).get("away", {}).get("team", {}).get("abbreviation", "")).upper()
        home_team = str(game.get("teams", {}).get("home", {}).get("team", {}).get("abbreviation", "")).upper()
        if home_start and home_team == pitcher_team.upper() and away_team == opponent_team.upper():
            return int(game["gamePk"])
        if not home_start and away_team == pitcher_team.upper() and home_team == opponent_team.upper():
            return int(game["gamePk"])
    return None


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
    response = requests.get(MLB_BOXSCORE_URL.format(game_pk=game_pk), timeout=30)
    response.raise_for_status()
    payload = response.json()
    team_key = "away" if home_start else "home"
    team_payload = payload.get("teams", {}).get(team_key, {})
    batters = team_payload.get("batters", []) or []
    if len(batters) < 9:
        return None
    players = team_payload.get("players", {})
    hitters = []
    for slot, batter_id in enumerate(batters[:9], start=1):
        player = players.get(f"ID{batter_id}", {})
        person = player.get("person", {})
        bat_side = player.get("batSide", {})
        hitters.append(
            {
                "batter": int(batter_id),
                "name": str(person.get("fullName", "")) or None,
                "stand": str(bat_side.get("code", "")) or None,
                "lineup_slot": slot,
            }
        )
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


def resolve_matchup_lineup(
    *,
    starts: pd.DataFrame,
    pitcher: str,
    pitcher_team: str,
    opponent_team: str,
    game_date: pd.Timestamp,
    home_start: bool,
) -> dict | None:
    normalized_date = pd.to_datetime(game_date).normalize()
    normalized_pitcher_team = pitcher_team.upper()
    normalized_opponent = opponent_team.upper()
    cached = find_cached_lineup(
        game_date=normalized_date.strftime("%Y-%m-%d"),
        team=normalized_opponent,
        opponent_team=normalized_pitcher_team,
        home_start=home_start,
        path=LINEUP_CACHE_PATH,
    )
    if cached is not None:
        return cached

    resolved_pitcher = resolve_pitcher_name(starts, pitcher)
    pitcher_history = starts[
        (starts["player_name"] == resolved_pitcher)
        & (pd.to_datetime(starts["game_date"]) <= normalized_date)
    ].sort_values("game_date")
    if pitcher_history.empty:
        return None
    pitcher_id = int(pitcher_history.iloc[-1]["pitcher"])

    if normalized_date < pd.Timestamp.today().normalize():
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

    try:
        confirmed = _fetch_confirmed_lineup(
            game_date=normalized_date,
            pitcher_team=normalized_pitcher_team,
            opponent_team=normalized_opponent,
            home_start=home_start,
        )
    except Exception:  # noqa: BLE001
        confirmed = None
    if confirmed is None:
        return None
    return persist_lineup_snapshot(confirmed, LINEUP_CACHE_PATH)


def build_matchup_lineup_context(
    *,
    starts: pd.DataFrame,
    pitcher: str,
    pitcher_team: str,
    opponent_team: str,
    game_date: pd.Timestamp,
    home_start: bool,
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
        )

    lineup_snapshot = resolve_matchup_lineup(
        starts=starts,
        pitcher=resolved_pitcher,
        pitcher_team=pitcher_team,
        opponent_team=opponent_team,
        game_date=normalized_date,
        home_start=home_start,
    )
    if lineup_snapshot is None:
        return LineupContext(
            available=False,
            status="missing",
            source="none",
            message="No projected, confirmed, or historical actual lineup was available for this matchup.",
            hitters=[],
            overrides=_default_lineup_snapshot(),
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

    return LineupContext(
        available=True,
        status=str(lineup_snapshot.get("status", "unknown")),
        source=str(lineup_snapshot.get("source", "unknown")),
        message=(
            f"{len(batter_ids)} hitters loaded from {lineup_snapshot.get('status', 'saved')} lineup cache."
        ),
        hitters=list(lineup_snapshot.get("hitters", [])),
        overrides=overrides,
    )


def build_fallback_lineup_context(reason: str) -> LineupContext:
    return LineupContext(
        available=False,
        status="fallback",
        source="none",
        message=reason,
        hitters=[],
        overrides=_default_lineup_snapshot(),
    )


def lineup_feature_values(feature_row: dict) -> dict[str, float]:
    return {
        feature_name: float(feature_row[feature_name])
        for feature_name in LINEUP_MATCHUP_FEATURES
        if feature_name in feature_row and pd.notna(feature_row[feature_name])
    }
