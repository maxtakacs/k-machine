from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from k_machine.config import (
    MLB_TEAM_ALIASES,
    WEATHER_FEATURES,
    WEATHER_HOURLY_CACHE_PATH,
    WEATHER_SCHEDULE_CACHE_PATH,
    WEATHER_VENUE_CACHE_PATH,
)


MLB_SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"
MLB_VENUES_URL = "https://statsapi.mlb.com/api/v1/venues"
MLB_TEAMS_URL = "https://statsapi.mlb.com/api/v1/teams"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_HISTORICAL_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
DEFAULT_FIRST_PITCH_LOCAL_HOUR = 19
REQUEST_TIMEOUT_SECONDS = 30
REQUEST_RETRY_ATTEMPTS = 3
REQUEST_RETRY_BACKOFF_SECONDS = 1.0
CLIMATOLOGY_YEAR_OFFSETS = (1, 2, 3)
SUPPORTED_HISTORICAL_START_YEAR = 2022
OPEN_METEO_FIELD_MAP = {
    "temperature_2m": "weather_temperature_f",
    "apparent_temperature": "weather_apparent_temperature_f",
    "relative_humidity_2m": "weather_relative_humidity_pct",
    "precipitation_probability": "weather_precipitation_probability_pct",
    "wind_speed_10m": "weather_wind_speed_mph",
    "wind_gusts_10m": "weather_wind_gusts_mph",
}

TIMEZONE_BY_STATE_ABBREV = {
    "AZ": "America/Phoenix",
    "CA": "America/Los_Angeles",
    "CO": "America/Denver",
    "DC": "America/New_York",
    "FL": "America/New_York",
    "GA": "America/New_York",
    "IL": "America/Chicago",
    "MA": "America/New_York",
    "MD": "America/New_York",
    "MI": "America/New_York",
    "MN": "America/Chicago",
    "MO": "America/Chicago",
    "NY": "America/New_York",
    "OH": "America/New_York",
    "ON": "America/Toronto",
    "PA": "America/New_York",
    "TX": "America/Chicago",
    "WA": "America/Los_Angeles",
    "WI": "America/Chicago",
}
TIMEZONE_BY_CITY = {
    "london": "Europe/London",
    "mexico city": "America/Mexico_City",
    "monterrey": "America/Monterrey",
    "san juan": "America/Puerto_Rico",
    "seoul": "Asia/Seoul",
    "tokyo": "Asia/Tokyo",
    "toronto": "America/Toronto",
}


TEAM_NAME_TO_CODE = {
    " ".join(alias.casefold().replace(".", "").split()): code
    for code, aliases in MLB_TEAM_ALIASES.items()
    for alias in aliases
}

_SCHEDULE_CACHE_MEMO: dict[str, list[dict]] | None = None
_VENUE_CACHE_MEMO: dict[str, dict] | None = None
_HOURLY_CACHE_MEMO: dict[str, dict] | None = None


@dataclass(frozen=True)
class VenueContext:
    venue_id: int
    venue_name: str
    latitude: float
    longitude: float
    timezone: str
    roof_type: str | None


@dataclass(frozen=True)
class ScheduledGameContext:
    game_pk: int
    game_date: str
    scheduled_start_utc: pd.Timestamp
    home_team: str
    away_team: str
    venue_id: int | None


@dataclass(frozen=True)
class WeatherContext:
    available: bool
    source: str
    message: str
    scheduled_start: str | None
    venue_name: str | None
    roof_type: str | None
    feature_values: dict[str, float]


def _default_weather_features(*, roof_type: str | None = None) -> dict[str, float]:
    feature_values = {feature_name: np.nan for feature_name in WEATHER_FEATURES}
    feature_values["weather_venue_has_roof"] = _roof_feature_value(roof_type)
    return feature_values


def _roof_feature_value(roof_type: str | None) -> float:
    normalized = str(roof_type or "").strip().casefold()
    if not normalized:
        return np.nan
    if "open" in normalized:
        return 0.0
    if "roof" in normalized or "dome" in normalized:
        return 1.0
    return np.nan


def _safe_float(value: object) -> float:
    if value is None or value == "":
        return np.nan
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return np.nan
    return numeric_value if math.isfinite(numeric_value) else np.nan


def _infer_timezone(location_payload: dict) -> str:
    city = str(location_payload.get("city", "")).strip().casefold()
    if city in TIMEZONE_BY_CITY:
        return TIMEZONE_BY_CITY[city]
    state_abbrev = str(location_payload.get("stateAbbrev", "")).strip().upper()
    if state_abbrev in TIMEZONE_BY_STATE_ABBREV:
        return TIMEZONE_BY_STATE_ABBREV[state_abbrev]
    country = str(location_payload.get("country", "")).strip().casefold()
    if country == "canada":
        return "America/Toronto"
    if country == "united kingdom":
        return "Europe/London"
    if country in {"south korea", "republic of korea"}:
        return "Asia/Seoul"
    if country == "japan":
        return "Asia/Tokyo"
    if country == "mexico":
        return "America/Mexico_City"
    return ""


def _read_json(path: Path, *, default: dict | None = None) -> dict:
    if not path.exists():
        return dict(default or {})
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else dict(default or {})


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _get_json_with_retries(
    url: str,
    *,
    params: dict[str, object] | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
    attempts: int = REQUEST_RETRY_ATTEMPTS,
    backoff_seconds: float = REQUEST_RETRY_BACKOFF_SECONDS,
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


@lru_cache(maxsize=1)
def _team_code_by_id() -> dict[int, str]:
    payload = _get_json_with_retries(MLB_TEAMS_URL, params={"sportId": 1}, timeout=30)
    mapping: dict[int, str] = {}
    for team in payload.get("teams", []):
        team_id = team.get("id")
        abbreviation = str(team.get("abbreviation", "")).strip().upper()
        if team_id is None or not abbreviation:
            continue
        mapping[int(team_id)] = abbreviation
    return mapping


def _resolve_team_code(team_payload: dict) -> str:
    team = team_payload.get("team", team_payload)
    abbreviation = str(team.get("abbreviation", "")).strip().upper()
    if abbreviation:
        return abbreviation
    team_id = team.get("id")
    if team_id is not None:
        team_code = _team_code_by_id().get(int(team_id))
        if team_code:
            return team_code
    name_key = " ".join(str(team.get("name", "")).casefold().replace(".", "").split())
    return TEAM_NAME_TO_CODE.get(name_key, "")


def _schedule_cache() -> dict[str, list[dict]]:
    global _SCHEDULE_CACHE_MEMO
    if _SCHEDULE_CACHE_MEMO is None:
        payload = _read_json(WEATHER_SCHEDULE_CACHE_PATH, default={"dates": {}})
        raw_dates = payload.get("dates", {})
        _SCHEDULE_CACHE_MEMO = (
            {
                str(date_key): list(games)
                for date_key, games in raw_dates.items()
                if isinstance(games, list)
            }
            if isinstance(raw_dates, dict)
            else {}
        )
    return _SCHEDULE_CACHE_MEMO


def _save_schedule_cache(cache: dict[str, list[dict]]) -> None:
    global _SCHEDULE_CACHE_MEMO
    _SCHEDULE_CACHE_MEMO = cache
    _write_json(WEATHER_SCHEDULE_CACHE_PATH, {"dates": cache})


def _venue_cache() -> dict[str, dict]:
    global _VENUE_CACHE_MEMO
    if _VENUE_CACHE_MEMO is None:
        payload = _read_json(WEATHER_VENUE_CACHE_PATH, default={"venues": {}})
        raw_venues = payload.get("venues", {})
        _VENUE_CACHE_MEMO = raw_venues if isinstance(raw_venues, dict) else {}
    return _VENUE_CACHE_MEMO


def _save_venue_cache(cache: dict[str, dict]) -> None:
    global _VENUE_CACHE_MEMO
    _VENUE_CACHE_MEMO = cache
    _write_json(WEATHER_VENUE_CACHE_PATH, {"venues": cache})


def _hourly_cache() -> dict[str, dict]:
    global _HOURLY_CACHE_MEMO
    if _HOURLY_CACHE_MEMO is None:
        payload = _read_json(WEATHER_HOURLY_CACHE_PATH, default={"hours": {}})
        raw_hours = payload.get("hours", {})
        _HOURLY_CACHE_MEMO = raw_hours if isinstance(raw_hours, dict) else {}
    return _HOURLY_CACHE_MEMO


def _save_hourly_cache(cache: dict[str, dict]) -> None:
    global _HOURLY_CACHE_MEMO
    _HOURLY_CACHE_MEMO = cache
    _write_json(WEATHER_HOURLY_CACHE_PATH, {"hours": cache})


def _fetch_schedule_games_for_date(game_date: pd.Timestamp) -> list[dict]:
    normalized_date = pd.to_datetime(game_date).normalize().strftime("%Y-%m-%d")
    cache = _schedule_cache()
    if normalized_date in cache:
        return list(cache[normalized_date])
    payload = _get_json_with_retries(
        MLB_SCHEDULE_URL,
        params={"sportId": 1, "date": normalized_date},
        timeout=30,
    )
    games = list(payload.get("dates", [{}])[0].get("games", []) if payload.get("dates") else [])
    cache[normalized_date] = games
    _save_schedule_cache(cache)
    return games


def _fetch_schedule_games_for_range(start_date: pd.Timestamp, end_date: pd.Timestamp) -> dict[str, list[dict]]:
    normalized_start = pd.to_datetime(start_date).normalize().strftime("%Y-%m-%d")
    normalized_end = pd.to_datetime(end_date).normalize().strftime("%Y-%m-%d")
    payload = _get_json_with_retries(
        MLB_SCHEDULE_URL,
        params={
            "sportId": 1,
            "startDate": normalized_start,
            "endDate": normalized_end,
        },
        timeout=60,
    )
    date_payloads = payload.get("dates", [])
    if not isinstance(date_payloads, list):
        return {}
    return {
        str(date_entry.get("date")): list(date_entry.get("games", []))
        for date_entry in date_payloads
        if str(date_entry.get("date") or "").strip()
    }


def _schedule_game_contexts_for_dates(game_dates: list[pd.Timestamp]) -> dict[int, ScheduledGameContext]:
    normalized_dates = sorted({pd.to_datetime(value).normalize() for value in game_dates})
    cache = _schedule_cache()
    missing_dates = [game_date for game_date in normalized_dates if game_date.strftime("%Y-%m-%d") not in cache]
    if missing_dates:
        grouped_missing_dates: dict[int, list[pd.Timestamp]] = {}
        for game_date in missing_dates:
            grouped_missing_dates.setdefault(int(game_date.year), []).append(game_date)
        for grouped_dates in grouped_missing_dates.values():
            fetched_dates = _fetch_schedule_games_for_range(min(grouped_dates), max(grouped_dates))
            for grouped_date in grouped_dates:
                date_key = grouped_date.strftime("%Y-%m-%d")
                cache[date_key] = list(fetched_dates.get(date_key, []))
        _save_schedule_cache(cache)

    contexts: dict[int, ScheduledGameContext] = {}
    for game_date in normalized_dates:
        for game in cache.get(game_date.strftime("%Y-%m-%d"), []):
            game_pk = game.get("gamePk")
            if game_pk is None:
                continue
            teams = game.get("teams", {})
            home_team = _resolve_team_code(teams.get("home", {}))
            away_team = _resolve_team_code(teams.get("away", {}))
            scheduled_start = pd.to_datetime(game.get("gameDate"), utc=True, errors="coerce")
            if pd.isna(scheduled_start):
                scheduled_start = pd.to_datetime(game_date).tz_localize("UTC")
            venue = game.get("venue", {}) or {}
            venue_id = venue.get("id")
            contexts[int(game_pk)] = ScheduledGameContext(
                game_pk=int(game_pk),
                game_date=pd.to_datetime(game_date).strftime("%Y-%m-%d"),
                scheduled_start_utc=scheduled_start,
                home_team=home_team,
                away_team=away_team,
                venue_id=(int(venue_id) if venue_id is not None else None),
            )
    return contexts


def _fetch_venue_contexts(venue_ids: list[int]) -> dict[int, VenueContext]:
    normalized_ids = sorted({int(venue_id) for venue_id in venue_ids if venue_id is not None})
    if not normalized_ids:
        return {}
    cache = _venue_cache()
    missing_ids: list[int] = []
    for venue_id in normalized_ids:
        payload = cache.get(str(venue_id))
        if not isinstance(payload, dict):
            missing_ids.append(venue_id)
            continue
        latitude = _safe_float(payload.get("latitude"))
        longitude = _safe_float(payload.get("longitude"))
        timezone = str(payload.get("timezone", "")).strip() or _infer_timezone(payload)
        if pd.isna(latitude) or pd.isna(longitude) or not timezone:
            missing_ids.append(venue_id)
    if missing_ids:
        payload = _get_json_with_retries(
            MLB_VENUES_URL,
            params={
                "venueIds": ",".join(str(venue_id) for venue_id in missing_ids),
                "hydrate": "location,timeZone,fieldInfo",
            },
            timeout=30,
        )
        for venue in payload.get("venues", []):
            venue_id = venue.get("id")
            if venue_id is None:
                continue
            location = venue.get("location", {}) or {}
            coordinates = location.get("defaultCoordinates", {}) or {}
            cache[str(int(venue_id))] = {
                "venue_id": int(venue_id),
                "venue_name": str(venue.get("name", "")).strip(),
                "city": str(location.get("city", "")).strip(),
                "state_abbrev": str(location.get("stateAbbrev", "")).strip().upper(),
                "country": str(location.get("country", "")).strip(),
                "latitude": _safe_float(coordinates.get("latitude")),
                "longitude": _safe_float(coordinates.get("longitude")),
                "timezone": (
                    str((venue.get("timeZone", {}) or {}).get("id", "")).strip()
                    or _infer_timezone(location)
                ),
                "roof_type": str((venue.get("fieldInfo", {}) or {}).get("roofType", "")).strip() or None,
            }
        _save_venue_cache(cache)

    contexts: dict[int, VenueContext] = {}
    for venue_id in normalized_ids:
        payload = cache.get(str(venue_id))
        if not isinstance(payload, dict):
            continue
        latitude = _safe_float(payload.get("latitude"))
        longitude = _safe_float(payload.get("longitude"))
        timezone = str(payload.get("timezone", "")).strip() or _infer_timezone(payload)
        if pd.isna(latitude) or pd.isna(longitude) or not timezone:
            continue
        contexts[venue_id] = VenueContext(
            venue_id=venue_id,
            venue_name=str(payload.get("venue_name", "")).strip(),
            latitude=float(latitude),
            longitude=float(longitude),
            timezone=timezone,
            roof_type=(str(payload.get("roof_type", "")).strip() or None),
        )
    return contexts


def _hour_key(venue_id: int, local_hour: pd.Timestamp) -> str:
    normalized_hour = pd.to_datetime(local_hour).floor("h")
    return f"{int(venue_id)}|{normalized_hour.strftime('%Y-%m-%dT%H:00')}"


def _store_hourly_response(
    *,
    cache: dict[str, dict],
    venue: VenueContext,
    payload: dict,
    source: str,
) -> None:
    hourly = payload.get("hourly", {}) or {}
    times = list(hourly.get("time", []))
    roof_value = _roof_feature_value(venue.roof_type)
    for index, time_value in enumerate(times):
        key = _hour_key(venue.venue_id, pd.to_datetime(time_value))
        feature_values = _default_weather_features(roof_type=venue.roof_type)
        for api_field, feature_name in OPEN_METEO_FIELD_MAP.items():
            values = list(hourly.get(api_field, []))
            raw_value = values[index] if index < len(values) else None
            feature_values[feature_name] = _safe_float(raw_value)
        feature_values["weather_venue_has_roof"] = roof_value
        cache[key] = {
            "source": source,
            "venue_name": venue.venue_name,
            "roof_type": venue.roof_type,
            "feature_values": {
                feature_name: (
                    None if pd.isna(feature_value) else float(feature_value)
                )
                for feature_name, feature_value in feature_values.items()
            },
        }


def _fetch_open_meteo_hourly_range(
    *,
    venue: VenueContext,
    start_date: str,
    end_date: str,
    historical: bool,
) -> dict:
    params = {
        "latitude": venue.latitude,
        "longitude": venue.longitude,
        "hourly": ",".join(OPEN_METEO_FIELD_MAP),
        "temperature_unit": "fahrenheit",
        "wind_speed_unit": "mph",
        "timezone": venue.timezone,
        "start_date": start_date,
        "end_date": end_date,
    }
    return _get_json_with_retries(
        OPEN_METEO_HISTORICAL_URL if historical else OPEN_METEO_FORECAST_URL,
        params=params,
        timeout=60,
    )


def _ensure_historical_hourly_cache(
    *,
    venue: VenueContext,
    local_hours: list[pd.Timestamp],
    cache: dict[str, dict],
) -> None:
    missing_hours = [hour for hour in local_hours if _hour_key(venue.venue_id, hour) not in cache]
    if not missing_hours:
        return
    grouped_missing_hours: dict[int, list[pd.Timestamp]] = {}
    for local_hour in missing_hours:
        grouped_missing_hours.setdefault(int(local_hour.year), []).append(local_hour)
    for grouped_hours in grouped_missing_hours.values():
        payload = _fetch_open_meteo_hourly_range(
            venue=venue,
            start_date=min(grouped_hours).strftime("%Y-%m-%d"),
            end_date=max(grouped_hours).strftime("%Y-%m-%d"),
            historical=True,
        )
        _store_hourly_response(cache=cache, venue=venue, payload=payload, source="historical")


def _ensure_forecast_hourly_cache(
    *,
    venue: VenueContext,
    local_hours: list[pd.Timestamp],
    cache: dict[str, dict],
) -> None:
    missing_hours = [hour for hour in local_hours if _hour_key(venue.venue_id, hour) not in cache]
    if not missing_hours:
        return
    payload = _fetch_open_meteo_hourly_range(
        venue=venue,
        start_date=min(missing_hours).strftime("%Y-%m-%d"),
        end_date=max(missing_hours).strftime("%Y-%m-%d"),
        historical=False,
    )
    _store_hourly_response(cache=cache, venue=venue, payload=payload, source="forecast")


def _cached_hourly_features(
    *,
    cache: dict[str, dict],
    venue: VenueContext,
    local_hour: pd.Timestamp,
) -> tuple[dict[str, float], str]:
    payload = cache.get(_hour_key(venue.venue_id, local_hour))
    if not isinstance(payload, dict):
        return _default_weather_features(roof_type=venue.roof_type), "missing"
    raw_feature_values = payload.get("feature_values", {})
    feature_values = _default_weather_features(roof_type=venue.roof_type)
    if isinstance(raw_feature_values, dict):
        for feature_name in WEATHER_FEATURES:
            feature_values[feature_name] = _safe_float(raw_feature_values.get(feature_name))
    feature_values["weather_venue_has_roof"] = _roof_feature_value(
        str(payload.get("roof_type", "")).strip() or venue.roof_type
    )
    return feature_values, str(payload.get("source", "cached"))


def _climatology_features(
    *,
    venue: VenueContext,
    target_local_hour: pd.Timestamp,
    cache: dict[str, dict],
) -> dict[str, float] | None:
    historical_hours: list[pd.Timestamp] = []
    for year_offset in CLIMATOLOGY_YEAR_OFFSETS:
        candidate = target_local_hour - pd.DateOffset(years=year_offset)
        if candidate.year < SUPPORTED_HISTORICAL_START_YEAR:
            continue
        historical_hours.append(candidate)
    if not historical_hours:
        return None
    _ensure_historical_hourly_cache(venue=venue, local_hours=historical_hours, cache=cache)
    samples: list[dict[str, float]] = []
    for historical_hour in historical_hours:
        feature_values, source = _cached_hourly_features(
            cache=cache,
            venue=venue,
            local_hour=historical_hour,
        )
        if source == "missing":
            continue
        samples.append(feature_values)
    if not samples:
        return None

    averaged = _default_weather_features(roof_type=venue.roof_type)
    for feature_name in WEATHER_FEATURES:
        if feature_name == "weather_venue_has_roof":
            continue
        values = [
            float(sample[feature_name])
            for sample in samples
            if feature_name in sample and pd.notna(sample[feature_name])
        ]
        averaged[feature_name] = float(np.mean(values)) if values else np.nan
    return averaged


def augment_historical_weather_features(starts: pd.DataFrame) -> pd.DataFrame:
    if starts.empty:
        frame = starts.copy()
        for feature_name in WEATHER_FEATURES:
            frame[feature_name] = np.nan
        return frame

    frame = starts.copy()
    for feature_name in WEATHER_FEATURES:
        if feature_name not in frame.columns:
            frame[feature_name] = np.nan

    unique_games = frame.loc[:, ["game_pk", "game_date"]].drop_duplicates().reset_index(drop=True)
    game_contexts = _schedule_game_contexts_for_dates(unique_games["game_date"].tolist())
    venue_ids = [
        context.venue_id
        for context in game_contexts.values()
        if context.venue_id is not None
    ]
    venues = _fetch_venue_contexts(venue_ids)
    cache = _hourly_cache()

    venue_hours: dict[int, list[pd.Timestamp]] = {}
    for game_row in unique_games.itertuples(index=False):
        context = game_contexts.get(int(game_row.game_pk))
        if context is None or context.venue_id is None or context.venue_id not in venues:
            continue
        venue = venues[context.venue_id]
        local_hour = context.scheduled_start_utc.tz_convert(venue.timezone).floor("h").tz_localize(None)
        venue_hours.setdefault(venue.venue_id, []).append(local_hour)

    cache_updated = False
    for venue_id, local_hours in venue_hours.items():
        before_size = len(cache)
        _ensure_historical_hourly_cache(
            venue=venues[venue_id],
            local_hours=local_hours,
            cache=cache,
        )
        cache_updated = cache_updated or len(cache) > before_size
    if cache_updated:
        _save_hourly_cache(cache)

    weather_rows: list[dict[str, object]] = []
    for game_row in unique_games.itertuples(index=False):
        context = game_contexts.get(int(game_row.game_pk))
        if context is None or context.venue_id is None or context.venue_id not in venues:
            feature_values = _default_weather_features()
        else:
            venue = venues[context.venue_id]
            local_hour = context.scheduled_start_utc.tz_convert(venue.timezone).floor("h").tz_localize(None)
            feature_values, _ = _cached_hourly_features(
                cache=cache,
                venue=venue,
                local_hour=local_hour,
            )
        weather_rows.append({"game_pk": int(game_row.game_pk), **feature_values})

    weather_frame = pd.DataFrame(weather_rows)
    if weather_frame.empty:
        return frame
    merged = frame.drop(columns=[feature_name for feature_name in WEATHER_FEATURES if feature_name in frame.columns]).merge(
        weather_frame,
        on="game_pk",
        how="left",
    )
    for feature_name in WEATHER_FEATURES:
        if feature_name not in merged.columns:
            merged[feature_name] = np.nan
    return merged


def _find_scheduled_game(
    *,
    game_date: pd.Timestamp,
    home_team: str,
    away_team: str,
) -> ScheduledGameContext | None:
    games = _schedule_game_contexts_for_dates([pd.to_datetime(game_date).normalize()])
    for context in games.values():
        if context.home_team == str(home_team).upper() and context.away_team == str(away_team).upper():
            return context
    return None


def build_matchup_weather_context(
    *,
    pitcher_team: str,
    opponent_team: str,
    game_date: pd.Timestamp,
    home_start: bool,
) -> WeatherContext:
    home_team = str(pitcher_team if home_start else opponent_team).upper()
    away_team = str(opponent_team if home_start else pitcher_team).upper()
    scheduled_game = _find_scheduled_game(
        game_date=pd.to_datetime(game_date).normalize(),
        home_team=home_team,
        away_team=away_team,
    )
    if scheduled_game is None:
        return WeatherContext(
            available=False,
            source="missing",
            message="No scheduled game metadata was found for the requested matchup.",
            scheduled_start=None,
            venue_name=None,
            roof_type=None,
            feature_values=_default_weather_features(),
        )
    if scheduled_game.venue_id is None:
        return WeatherContext(
            available=False,
            source="missing",
            message="The scheduled matchup did not include a venue id.",
            scheduled_start=scheduled_game.scheduled_start_utc.isoformat(),
            venue_name=None,
            roof_type=None,
            feature_values=_default_weather_features(),
        )

    venues = _fetch_venue_contexts([scheduled_game.venue_id])
    venue = venues.get(scheduled_game.venue_id)
    if venue is None:
        return WeatherContext(
            available=False,
            source="missing",
            message="The venue metadata could not be resolved for the scheduled matchup.",
            scheduled_start=scheduled_game.scheduled_start_utc.isoformat(),
            venue_name=None,
            roof_type=None,
            feature_values=_default_weather_features(),
        )

    local_hour = scheduled_game.scheduled_start_utc.tz_convert(venue.timezone).floor("h").tz_localize(None)
    today_local = pd.Timestamp.now(tz=venue.timezone).floor("h").tz_localize(None)
    cache = _hourly_cache()
    source = "historical"
    if local_hour >= today_local:
        _ensure_forecast_hourly_cache(venue=venue, local_hours=[local_hour], cache=cache)
        feature_values, source = _cached_hourly_features(cache=cache, venue=venue, local_hour=local_hour)
        if source == "missing":
            climatology = _climatology_features(
                venue=venue,
                target_local_hour=local_hour,
                cache=cache,
            )
            if climatology is not None:
                feature_values = climatology
                source = "climatology"
    else:
        _ensure_historical_hourly_cache(venue=venue, local_hours=[local_hour], cache=cache)
        feature_values, source = _cached_hourly_features(cache=cache, venue=venue, local_hour=local_hour)
    _save_hourly_cache(cache)

    available = any(
        feature_name != "weather_venue_has_roof" and pd.notna(feature_values.get(feature_name))
        for feature_name in WEATHER_FEATURES
    )
    if source == "forecast":
        message = "Loaded forecast weather for the scheduled first-pitch hour."
    elif source == "climatology":
        message = "Forecast weather was unavailable, so a recent same-date climatology proxy was used."
    elif source == "historical":
        message = "Loaded historical weather for the scheduled first-pitch hour."
    else:
        message = "Weather data was unavailable for the scheduled first-pitch hour."
    return WeatherContext(
        available=available,
        source=source,
        message=message,
        scheduled_start=scheduled_game.scheduled_start_utc.isoformat(),
        venue_name=venue.venue_name,
        roof_type=venue.roof_type,
        feature_values=feature_values,
    )
