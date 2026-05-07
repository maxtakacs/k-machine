from __future__ import annotations

import io
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import pandas as pd
import requests

from k_machine.config import DEFAULT_MODEL_TYPE, PYBASEBALL_CACHE_DIR
from k_machine.dates import human_date
from k_machine.odds.service import (
    MatchupRequest,
    build_line_comparison,
    build_slate_line_contexts,
    line_matchup_key,
    line_context_to_comparison,
)
from k_machine.lineups.service import build_matchup_lineup_context, resolve_team_code_from_api_team
from k_machine.predict.service import predict_matchup
from k_machine.features.baseline import resolve_pitcher_name


SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"
ELIGIBLE_GAME_TYPES = {"R", "F", "D", "L", "W", "C"}
DEFAULT_UPCOMING_SEARCH_DAYS = 30
MLB_LOCAL_TIMEZONE = "America/New_York"
CHADWICK_REGISTER_PATH = PYBASEBALL_CACHE_DIR / "chadwick-register.csv"
CHADWICK_REGISTER_URL = "https://github.com/chadwickbureau/register/archive/refs/heads/master.zip"
PLAYER_PAGE_URL = "https://www.baseball-reference.com/players/{prefix}/{bbref_id}.shtml"
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"
    )
}
HEADSHOT_PATTERN = re.compile(
    r'<img[^>]+alt="Photo of [^"]+"[^>]+src="([^"]+)"|<img[^>]+src="([^"]+)"[^>]+alt="Photo of [^"]+"',
    re.IGNORECASE,
)
PEOPLE_FILE_PATTERN = re.compile(r"/people.+csv$")


@dataclass
class SlateGame:
    game_pk: int
    game_date: pd.Timestamp
    local_game_date: pd.Timestamp
    status: str
    game_type: str
    game_number: int | None
    doubleheader: str | None
    away_team: str
    home_team: str
    away_pitcher_id: int | None
    away_pitcher: str | None
    away_pitcher_note: str | None
    home_pitcher_id: int | None
    home_pitcher: str | None
    home_pitcher_note: str | None


@dataclass
class SlateSearchResult:
    requested_date: pd.Timestamp
    selected_date: pd.Timestamp | None
    search_end_date: pd.Timestamp
    used_fallback_date: bool
    search_upcoming: bool
    games: list[SlateGame]


def _normalized_date(value: pd.Timestamp) -> pd.Timestamp:
    return pd.to_datetime(value).normalize()


def _local_game_date(value: pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.to_datetime(value)
    if timestamp.tzinfo is None:
        return timestamp.normalize()
    return timestamp.tz_convert(MLB_LOCAL_TIMEZONE).normalize().tz_localize(None)


def _resolved_slate_date(games: list[SlateGame]) -> pd.Timestamp | None:
    if not games:
        return None
    return min(game.local_game_date for game in games)


def _fetched_at_label(timestamp: pd.Timestamp) -> str:
    localized = pd.to_datetime(timestamp)
    if localized.tzinfo is None:
        localized = localized.tz_localize(MLB_LOCAL_TIMEZONE)
    else:
        localized = localized.tz_convert(MLB_LOCAL_TIMEZONE)
    return localized.strftime("%Y-%m-%d %I:%M %p %Z")


def _extract_people_table(zip_bytes: bytes) -> pd.DataFrame:
    archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    frames: list[pd.DataFrame] = []
    for zip_info in archive.infolist():
        if not re.search(PEOPLE_FILE_PATTERN, zip_info.filename):
            continue
        frames.append(pd.read_csv(io.BytesIO(archive.read(zip_info.filename)), low_memory=False))
    if not frames:
        raise ValueError("Could not find Chadwick register people files.")
    return pd.concat(frames, axis=0, ignore_index=True)


def _download_chadwick_register() -> pd.DataFrame:
    response = requests.get(CHADWICK_REGISTER_URL, headers=REQUEST_HEADERS, timeout=60)
    response.raise_for_status()
    table = _extract_people_table(response.content)
    cols_to_keep = [
        "name_last",
        "name_first",
        "key_mlbam",
        "key_bbref",
        "mlb_played_first",
        "mlb_played_last",
    ]
    filtered = table.loc[:, cols_to_keep].dropna(subset=["key_mlbam", "key_bbref"])
    filtered["key_mlbam"] = filtered["key_mlbam"].astype(int)
    CHADWICK_REGISTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(CHADWICK_REGISTER_PATH, index=False)
    return filtered


@lru_cache(maxsize=1)
def _load_chadwick_register() -> pd.DataFrame:
    if CHADWICK_REGISTER_PATH.exists():
        table = pd.read_csv(CHADWICK_REGISTER_PATH)
    else:
        table = _download_chadwick_register()
    return table.dropna(subset=["key_mlbam", "key_bbref"]).copy()


@lru_cache(maxsize=512)
def _bbref_id_for_mlbam(player_id: int) -> str | None:
    table = _load_chadwick_register()
    matches = table.loc[table["key_mlbam"] == int(player_id), "key_bbref"]
    if matches.empty:
        return None
    return str(matches.iloc[0]).strip() or None


@lru_cache(maxsize=512)
def _fetch_pitcher_headshot_url(player_id: int) -> str | None:
    bbref_id = _bbref_id_for_mlbam(player_id)
    if not bbref_id:
        return None
    response = requests.get(
        PLAYER_PAGE_URL.format(prefix=bbref_id[0], bbref_id=bbref_id),
        headers=REQUEST_HEADERS,
        timeout=30,
    )
    response.raise_for_status()
    match = HEADSHOT_PATTERN.search(response.text)
    if not match:
        return None
    return match.group(1) or match.group(2)


@lru_cache(maxsize=1024)
def _fetch_pitcher_stats(player_id: int, season: int) -> dict | None:
    response = requests.get(
        f"https://statsapi.mlb.com/api/v1/people/{player_id}/stats",
        params={"stats": "season", "group": "pitching", "season": season},
        headers=REQUEST_HEADERS,
        timeout=30,
    )
    response.raise_for_status()
    stats = response.json().get("stats", [])
    if not stats:
        return None
    splits = stats[0].get("splits", [])
    if not splits:
        return None
    stat_row = splits[0].get("stat", {})
    if not stat_row:
        return None
    return {
        "season": str(splits[0].get("season", season)),
        "era": stat_row.get("era"),
        "k_per_9": stat_row.get("strikeoutsPer9Inn"),
        "whip": stat_row.get("whip"),
    }


def _resolve_pitcher_stats(player_id: int | None, target_date: pd.Timestamp) -> dict | None:
    if player_id is None:
        return None
    target_season = _normalized_date(target_date).year
    for season in range(target_season, target_season - 4, -1):
        try:
            stats = _fetch_pitcher_stats(player_id, season)
        except Exception:  # noqa: BLE001
            stats = None
        if stats:
            return stats
    return None


def _load_pitcher_profile(player_id: int | None, target_date: pd.Timestamp) -> dict:
    if player_id is None:
        return {"headshot_url": None, "season_stats": None}
    try:
        headshot_url = _fetch_pitcher_headshot_url(player_id)
    except Exception:  # noqa: BLE001
        headshot_url = None
    season_stats = _resolve_pitcher_stats(player_id, target_date)
    return {
        "headshot_url": headshot_url,
        "season_stats": season_stats,
    }


def _build_pitcher_profiles(games: list[SlateGame], target_date: pd.Timestamp) -> dict[int, dict]:
    pitcher_ids = {
        pitcher_id
        for game in games
        for pitcher_id in (game.away_pitcher_id, game.home_pitcher_id)
        if pitcher_id is not None
    }
    if not pitcher_ids:
        return {}

    profiles: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=min(8, len(pitcher_ids))) as executor:
        future_map = {
            executor.submit(_load_pitcher_profile, pitcher_id, target_date): pitcher_id
            for pitcher_id in pitcher_ids
        }
        for future, pitcher_id in future_map.items():
            try:
                profiles[pitcher_id] = future.result()
            except Exception:  # noqa: BLE001
                profiles[pitcher_id] = {"headshot_url": None, "season_stats": None}
    return profiles


def fetch_daily_slate(game_date: pd.Timestamp) -> list[SlateGame]:
    normalized_date = _normalized_date(game_date)
    response = requests.get(
        SCHEDULE_URL,
        params={
            "sportId": 1,
            "date": normalized_date.strftime("%Y-%m-%d"),
            "hydrate": "probablePitcher(note),team",
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    dates = payload.get("dates", [])
    if not dates:
        return []

    games: list[SlateGame] = []
    for game in dates[0].get("games", []):
        game_type = str(game.get("gameType", "")).upper()
        if game_type not in ELIGIBLE_GAME_TYPES:
            continue
        raw_game_date = pd.to_datetime(game.get("gameDate"))
        away = game.get("teams", {}).get("away", {})
        home = game.get("teams", {}).get("home", {})
        away_pitcher = away.get("probablePitcher") or {}
        home_pitcher = home.get("probablePitcher") or {}
        games.append(
            SlateGame(
                game_pk=int(game["gamePk"]),
                game_date=raw_game_date,
                local_game_date=_local_game_date(raw_game_date),
                status=str(game.get("status", {}).get("detailedState", "Unknown")),
                game_type=game_type,
                game_number=(int(game["gameNumber"]) if game.get("gameNumber") is not None else None),
                doubleheader=str(game.get("doubleHeader") or ""),
                away_team=resolve_team_code_from_api_team(away.get("team", {})),
                home_team=resolve_team_code_from_api_team(home.get("team", {})),
                away_pitcher_id=(int(away_pitcher["id"]) if away_pitcher.get("id") is not None else None),
                away_pitcher=away_pitcher.get("fullName"),
                away_pitcher_note=away_pitcher.get("note"),
                home_pitcher_id=(int(home_pitcher["id"]) if home_pitcher.get("id") is not None else None),
                home_pitcher=home_pitcher.get("fullName"),
                home_pitcher_note=home_pitcher.get("note"),
            )
        )
    return games


def find_next_available_slate(
    start_date: pd.Timestamp,
    max_days_ahead: int = DEFAULT_UPCOMING_SEARCH_DAYS,
) -> SlateSearchResult:
    requested_date = _normalized_date(start_date)
    search_end_date = requested_date + pd.Timedelta(days=max_days_ahead)
    for day_offset in range(max_days_ahead + 1):
        candidate_date = requested_date + pd.Timedelta(days=day_offset)
        games = fetch_daily_slate(candidate_date)
        if games:
            resolved_date = _resolved_slate_date(games) or candidate_date
            return SlateSearchResult(
                requested_date=requested_date,
                selected_date=resolved_date,
                search_end_date=search_end_date,
                used_fallback_date=resolved_date > requested_date,
                search_upcoming=True,
                games=games,
            )
    return SlateSearchResult(
        requested_date=requested_date,
        selected_date=None,
        search_end_date=search_end_date,
        used_fallback_date=False,
        search_upcoming=True,
        games=[],
    )


def _resolve_slate_search(
    game_date: pd.Timestamp,
    *,
    search_upcoming: bool,
    max_days_ahead: int,
) -> SlateSearchResult:
    requested_date = _normalized_date(game_date)
    if search_upcoming:
        return find_next_available_slate(requested_date, max_days_ahead=max_days_ahead)

    exact_games = fetch_daily_slate(requested_date)
    return SlateSearchResult(
        requested_date=requested_date,
        selected_date=_resolved_slate_date(exact_games),
        search_end_date=requested_date,
        used_fallback_date=False,
        search_upcoming=False,
        games=exact_games,
    )


def _status_message(slate_search: SlateSearchResult) -> str:
    selected_date = slate_search.selected_date
    if selected_date is None:
        return (
            "No upcoming games"
            if slate_search.search_upcoming
            else f"No games were scheduled for {human_date(slate_search.requested_date)}."
        )
    if slate_search.used_fallback_date:
        return (
            "No eligible regular-season or postseason games were found for "
            f"{human_date(slate_search.requested_date)}. "
            f"Showing the next available slate on {human_date(selected_date)}."
        )
    return f"Showing slate for {human_date(selected_date)}."


def _warning_entry(code: str, message: str, *, severity: str = "warning") -> dict:
    return {
        "code": code,
        "severity": severity,
        "message": message,
    }


def _pitcher_side_warnings(side_label: str, pitcher_name: str | None, pitcher_id: int | None, note: str | None) -> list[dict]:
    warnings: list[dict] = []
    normalized_name = (pitcher_name or "").strip()
    if not normalized_name or normalized_name.upper() == "TBD" or pitcher_id is None:
        warnings.append(
            _warning_entry(
                f"{side_label}_starter_missing",
                f"{side_label.title()} probable starter is missing or still TBD.",
                severity="danger",
            )
        )
    normalized_note = (note or "").strip()
    if normalized_note:
        warnings.append(
            _warning_entry(
                f"{side_label}_starter_note",
                f"{side_label.title()} starter note: {normalized_note}",
            )
        )
    return warnings


def _game_warnings(game: SlateGame) -> list[dict]:
    warnings = []
    warnings.extend(_pitcher_side_warnings("away", game.away_pitcher, game.away_pitcher_id, game.away_pitcher_note))
    warnings.extend(_pitcher_side_warnings("home", game.home_pitcher, game.home_pitcher_id, game.home_pitcher_note))

    if (game.doubleheader or "").upper() not in {"", "N"} or (game.game_number or 0) > 1:
        label = f"game {game.game_number}" if game.game_number else "doubleheader game"
        warnings.append(
            _warning_entry(
                "doubleheader",
                f"Doubleheader slate spot ({label}). Probable starters can change later than usual.",
            )
        )

    disruptive_status_tokens = ("Postponed", "Delayed", "Suspended", "Cancelled")
    if any(token.lower() in game.status.lower() for token in disruptive_status_tokens):
        warnings.append(
            _warning_entry(
                "disruptive_status",
                f"Game status is '{game.status}', so starter and timing stability are reduced.",
                severity="danger",
            )
        )
    return warnings


def _warning_summary(warnings: list[dict]) -> str:
    if not warnings:
        return "Stable schedule and probable starter feed."
    return " | ".join(str(warning.get("message")) for warning in warnings if warning.get("message"))


def _stable_row_id(game: SlateGame, opponent_team: str, home_start: int) -> str:
    side = "home" if home_start else "away"
    return f"{game.local_game_date.strftime('%Y-%m-%d')}_{game.game_pk}_{side}_{opponent_team}"


def _serialize_pitcher(
    *,
    pitcher_name: str | None,
    pitcher_id: int | None,
    profiles: dict[int, dict],
) -> dict:
    profile = profiles.get(pitcher_id or -1, {})
    season_stats = profile.get("season_stats")
    return {
        "id": pitcher_id,
        "name": pitcher_name or "TBD",
        "headshot_url": profile.get("headshot_url"),
        "season": season_stats.get("season") if season_stats else None,
        "era": season_stats.get("era") if season_stats else None,
        "k_per_9": season_stats.get("k_per_9") if season_stats else None,
        "whip": season_stats.get("whip") if season_stats else None,
    }


def _serialize_matchup(game: SlateGame, profiles: dict[int, dict]) -> dict:
    warnings = _game_warnings(game)
    return {
        "matchup_id": f"{game.local_game_date.strftime('%Y-%m-%d')}_{game.game_pk}",
        "game_pk": game.game_pk,
        "game_date": game.local_game_date.strftime("%Y-%m-%d"),
        "status": game.status,
        "game_number": game.game_number,
        "is_doubleheader": (game.doubleheader or "").upper() not in {"", "N"} or (game.game_number or 0) > 1,
        "away_team": game.away_team,
        "home_team": game.home_team,
        "away_pitcher": _serialize_pitcher(
            pitcher_name=game.away_pitcher,
            pitcher_id=game.away_pitcher_id,
            profiles=profiles,
        ),
        "home_pitcher": _serialize_pitcher(
            pitcher_name=game.home_pitcher,
            pitcher_id=game.home_pitcher_id,
            profiles=profiles,
        ),
        "warnings": warnings,
        "warning_count": len(warnings),
        "warning_summary": _warning_summary(warnings),
    }


def preview_daily_slate(
    game_date: pd.Timestamp,
    *,
    search_upcoming: bool = False,
    max_days_ahead: int = DEFAULT_UPCOMING_SEARCH_DAYS,
) -> dict:
    slate_search = _resolve_slate_search(
        game_date,
        search_upcoming=search_upcoming,
        max_days_ahead=max_days_ahead,
    )
    selected_date = slate_search.selected_date
    games = slate_search.games
    fetched_at = pd.Timestamp.now(tz=MLB_LOCAL_TIMEZONE)
    profiles = _build_pitcher_profiles(games, selected_date or slate_search.requested_date)
    display_date = selected_date if selected_date is not None else slate_search.requested_date
    matchups = [_serialize_matchup(game, profiles) for game in games]
    warning_count = int(sum(matchup["warning_count"] for matchup in matchups))
    return {
        "requested_date": slate_search.requested_date.strftime("%Y-%m-%d"),
        "selected_date": (selected_date.strftime("%Y-%m-%d") if selected_date is not None else None),
        "display_date": (display_date.strftime("%Y-%m-%d") if display_date is not None else None),
        "game_count": len(games),
        "matchups": matchups,
        "used_fallback_date": slate_search.used_fallback_date,
        "has_games": bool(games),
        "status_message": _status_message(slate_search),
        "search_end_date": slate_search.search_end_date.strftime("%Y-%m-%d"),
        "search_upcoming": slate_search.search_upcoming,
        "warning_count": warning_count,
        "source_refreshed_at": fetched_at.isoformat(),
        "source_refreshed_label": _fetched_at_label(fetched_at),
        "source_name": "MLB Stats API schedule + probable starters",
    }


def _project_game_side(
    starts: pd.DataFrame,
    model_bundles: dict[str, tuple[object, dict]],
    selected_spec_names: list[str],
    game: SlateGame,
    pitcher_name: str | None,
    pitcher_profile: dict | None,
    opponent_team: str,
    home_start: int,
    cutoff_date: pd.Timestamp,
    compare_to_line: bool = False,
    line_contexts: dict[str, dict] | None = None,
    bookmaker_filter: str | None = None,
) -> dict:
    warnings = _game_warnings(game)
    row_id = _stable_row_id(game, opponent_team, home_start)
    row = {
        "row_id": row_id,
        "game_pk": game.game_pk,
        "game_date": game.local_game_date.strftime("%Y-%m-%d"),
        "status": game.status,
        "pitcher": pitcher_name or "TBD",
        "pitcher_team": game.home_team if home_start else game.away_team,
        "pitcher_profile": pitcher_profile or {"headshot_url": None, "season": None, "era": None, "k_per_9": None, "whip": None},
        "opponent_team": opponent_team,
        "home_start": bool(home_start),
        "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "projections": {spec_name: None for spec_name in selected_spec_names},
        "line_comparisons": {spec_name: None for spec_name in selected_spec_names},
        "projection_details": {spec_name: None for spec_name in selected_spec_names},
        "warnings": warnings,
        "warning_count": len(warnings),
        "warning_summary": _warning_summary(warnings),
        "details": None,
        "notes_text": None,
    }
    if not pitcher_name:
        row["details"] = "No probable starter was listed by the schedule source."
        row["notes_text"] = row["details"]
        return row

    try:
        lineup_context = build_matchup_lineup_context(
            starts=starts,
            pitcher=pitcher_name,
            pitcher_team=row["pitcher_team"],
            opponent_team=opponent_team,
            game_date=game.local_game_date,
            home_start=bool(home_start),
            attempt_final_confirmation=True,
        )
        representative_result: dict | None = None
        for spec_name in selected_spec_names:
            model, metadata = model_bundles[spec_name]
            try:
                result = predict_matchup(
                    starts=starts,
                    model=model,
                    metadata=metadata,
                    pitcher=pitcher_name,
                    opponent_team=opponent_team,
                    cutoff_date=cutoff_date,
                    home_start=home_start,
                    matchup_date=game.local_game_date,
                    pitcher_team=row["pitcher_team"],
                    lineup_context=lineup_context,
                )
                row["projections"][spec_name] = float(result["predicted_strikeouts"])
                row["projection_details"][spec_name] = {
                    "pitcher": result["pitcher"],
                    "pitcher_team": result.get("pitcher_team"),
                    "model_type": metadata.get("model_type", DEFAULT_MODEL_TYPE),
                    "lineup_status": result["lineup"]["status"],
                    "lineup_source": result["lineup"]["source"],
                    "lineup_message": result["lineup"]["message"],
                    "lineup_is_official": result["lineup"].get("is_official"),
                    "official_last_check_result": result["lineup"].get("official_last_check_result"),
                    "replacement_count": result["lineup"].get("replacement_count", 0),
                    "lineup_feature_count": result["lineup"].get("lineup_feature_count", 0),
                    "used_lineup_features": result["lineup"].get("used_lineup_features", False),
                    "feature_row": result.get("feature_row", {}),
                    "model_metrics": result.get("model_metrics", {}),
                    "error": None,
                }
                if compare_to_line:
                    if line_contexts is None:
                        row["line_comparisons"][spec_name] = build_line_comparison(
                            starts=starts,
                            pitcher=result["pitcher"],
                            opponent_team=opponent_team,
                            game_date=game.game_date,
                            home_start=bool(home_start),
                            predicted_strikeouts=float(result["predicted_strikeouts"]),
                            pitcher_team=result.get("pitcher_team"),
                            bookmaker_filter=bookmaker_filter,
                        )
                    else:
                        line_context = line_contexts.get(
                            line_matchup_key(game.game_date, result["pitcher"], opponent_team, bool(home_start)),
                            {},
                        )
                        row["line_comparisons"][spec_name] = line_context_to_comparison(
                            line_context=line_context,
                            predicted_strikeouts=float(result["predicted_strikeouts"]),
                            game_date=game.game_date,
                            bookmaker_filter=bookmaker_filter,
                        )
                if representative_result is None:
                    representative_result = result
            except Exception as exc:  # noqa: BLE001
                row["projection_details"][spec_name] = {
                    "pitcher": pitcher_name,
                    "pitcher_team": row["pitcher_team"],
                    "model_type": metadata.get("model_type", DEFAULT_MODEL_TYPE),
                    "lineup_status": "error",
                    "lineup_source": "none",
                    "lineup_message": str(exc),
                    "lineup_is_official": False,
                    "official_last_check_result": "lookup_error",
                    "replacement_count": 0,
                    "lineup_feature_count": 0,
                    "used_lineup_features": False,
                    "feature_row": {},
                    "model_metrics": metadata.get("metrics", {}),
                    "error": str(exc),
                }
        if representative_result is not None:
            row["details"] = {
                "pitcher_recent_k": representative_result["feature_row"].get("pitcher_strikeouts_last_5"),
                "opp_recent_k_rate": representative_result["feature_row"].get("opp_k_rate_last_5"),
                "pitcher_vs_opp_recent_k": representative_result["feature_row"].get(
                    "pitcher_vs_opp_avg_strikeouts_last_365d"
                ),
                "lineup_status": representative_result["lineup"]["status"],
                "lineup_source": representative_result["lineup"]["source"],
            }
        elif any(detail and detail.get("error") for detail in row["projection_details"].values()):
            row["details"] = "; ".join(
                f"{spec_name}: {detail['error']}"
                for spec_name, detail in row["projection_details"].items()
                if detail and detail.get("error")
            )
    except Exception as exc:  # noqa: BLE001
        row["details"] = str(exc)
    if isinstance(row["details"], str):
        row["notes_text"] = row["details"]
    elif row["details"]:
        row["notes_text"] = (
            f"Recent K {row['details']['pitcher_recent_k'] or 0:.2f}; "
            f"Opp K rate {row['details']['opp_recent_k_rate'] or 0:.3f}; "
            f"Vs opp K {row['details']['pitcher_vs_opp_recent_k'] or 0:.2f}; "
            f"Lineup {row['details']['lineup_status']} via {row['details']['lineup_source']}"
        )
    return row


def project_daily_slate(
    starts: pd.DataFrame,
    model_bundles: dict[str, tuple[object, dict]],
    selected_spec_names: list[str],
    game_date: pd.Timestamp,
    compare_to_line: bool = False,
    refresh_live_lines: bool = True,
    search_upcoming: bool = False,
    max_days_ahead: int = DEFAULT_UPCOMING_SEARCH_DAYS,
    bookmaker_filter: str | None = None,
) -> dict:
    slate_search = _resolve_slate_search(
        game_date,
        search_upcoming=search_upcoming,
        max_days_ahead=max_days_ahead,
    )
    fetched_at = pd.Timestamp.now(tz=MLB_LOCAL_TIMEZONE)

    selected_date = slate_search.selected_date
    if selected_date is None:
        return {
            "requested_date": slate_search.requested_date.strftime("%Y-%m-%d"),
            "selected_date": None,
            "display_date": slate_search.requested_date.strftime("%Y-%m-%d"),
            "cutoff_date": None,
            "game_count": 0,
            "selected_spec_names": selected_spec_names,
            "compare_to_line": compare_to_line,
            "rows": [],
            "used_fallback_date": False,
            "has_games": False,
            "status_message": _status_message(slate_search),
            "search_end_date": slate_search.search_end_date.strftime("%Y-%m-%d"),
            "matchups": [],
            "search_upcoming": slate_search.search_upcoming,
            "warning_count": 0,
            "source_refreshed_at": fetched_at.isoformat(),
            "source_refreshed_label": _fetched_at_label(fetched_at),
            "source_name": "MLB Stats API schedule + probable starters",
        }

    games = slate_search.games
    profiles = _build_pitcher_profiles(games, selected_date)
    cutoff_date = selected_date - pd.Timedelta(days=1)
    slate_matchups: list[MatchupRequest] = []
    if compare_to_line:
        for game in games:
            if game.away_pitcher:
                try:
                    away_pitcher = resolve_pitcher_name(starts, game.away_pitcher)
                except Exception:  # noqa: BLE001
                    away_pitcher = game.away_pitcher
                slate_matchups.append(
                    MatchupRequest(
                        game_date=game.game_date,
                        pitcher=away_pitcher,
                        pitcher_team=game.away_team,
                        opponent_team=game.home_team,
                        home_start=False,
                    )
                )
            if game.home_pitcher:
                try:
                    home_pitcher = resolve_pitcher_name(starts, game.home_pitcher)
                except Exception:  # noqa: BLE001
                    home_pitcher = game.home_pitcher
                slate_matchups.append(
                    MatchupRequest(
                        game_date=game.game_date,
                        pitcher=home_pitcher,
                        pitcher_team=game.home_team,
                        opponent_team=game.away_team,
                        home_start=True,
                    )
                )
    line_contexts = (
        build_slate_line_contexts(
            starts=starts,
            matchups=slate_matchups,
            refresh_live=refresh_live_lines,
            bookmaker_filter=bookmaker_filter,
        )
        if compare_to_line
        else None
    )
    rows: list[dict] = []
    for game in games:
        rows.append(
            _project_game_side(
                starts=starts,
                model_bundles=model_bundles,
                selected_spec_names=selected_spec_names,
                game=game,
                pitcher_name=game.away_pitcher,
                pitcher_profile=_serialize_pitcher(
                    pitcher_name=game.away_pitcher,
                    pitcher_id=game.away_pitcher_id,
                    profiles=profiles,
                ),
                opponent_team=game.home_team,
                home_start=0,
                cutoff_date=cutoff_date,
                compare_to_line=compare_to_line,
                line_contexts=line_contexts,
                bookmaker_filter=bookmaker_filter,
            )
        )
        rows.append(
            _project_game_side(
                starts=starts,
                model_bundles=model_bundles,
                selected_spec_names=selected_spec_names,
                game=game,
                pitcher_name=game.home_pitcher,
                pitcher_profile=_serialize_pitcher(
                    pitcher_name=game.home_pitcher,
                    pitcher_id=game.home_pitcher_id,
                    profiles=profiles,
                ),
                opponent_team=game.away_team,
                home_start=1,
                cutoff_date=cutoff_date,
                compare_to_line=compare_to_line,
                line_contexts=line_contexts,
                bookmaker_filter=bookmaker_filter,
            )
        )

    matchups = [_serialize_matchup(game, profiles) for game in games]
    return {
        "requested_date": slate_search.requested_date.strftime("%Y-%m-%d"),
        "selected_date": selected_date.strftime("%Y-%m-%d"),
        "display_date": selected_date.strftime("%Y-%m-%d"),
        "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "game_count": len(games),
        "selected_spec_names": selected_spec_names,
        "compare_to_line": compare_to_line,
        "rows": rows,
        "used_fallback_date": slate_search.used_fallback_date,
        "has_games": bool(games),
        "status_message": _status_message(slate_search),
        "search_end_date": slate_search.search_end_date.strftime("%Y-%m-%d"),
        "matchups": matchups,
        "search_upcoming": slate_search.search_upcoming,
        "warning_count": int(sum(row["warning_count"] for row in rows)),
        "source_refreshed_at": fetched_at.isoformat(),
        "source_refreshed_label": _fetched_at_label(fetched_at),
        "source_name": "MLB Stats API schedule + probable starters",
    }
