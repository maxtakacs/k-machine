from __future__ import annotations

import os
import statistics
import sys
import time
import unicodedata
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pandas as pd
import requests

from k_machine.config import ATS_EDGE_THRESHOLDS, MLB_TEAM_ALIASES
from k_machine.features.baseline import resolve_pitcher_name
from k_machine.odds.cache import load_line_cache, load_selected_lines, persist_line_quotes
from k_machine.settings import odds_api_key
from k_machine.odds.market import (
    build_market_probability_summary,
    summarize_market_frame,
)


ODDS_API_BASE_URL = "https://api.the-odds-api.com/v4"
ODDS_API_SPORT = "baseball_mlb"
ODDS_API_MARKET = "pitcher_strikeouts"
ODDS_LOCAL_TIMEZONE = "America/New_York"
ODDS_API_RATE_LIMIT_STATUS = 429
ODDS_API_MAX_RATE_LIMIT_RETRIES = max(int(os.environ.get("ODDS_API_MAX_RATE_LIMIT_RETRIES", "4")), 0)
ODDS_API_RETRY_BASE_SECONDS = max(float(os.environ.get("ODDS_API_RETRY_BASE_SECONDS", "2.0")), 0.1)
ODDS_API_RETRY_MAX_WAIT_SECONDS = max(float(os.environ.get("ODDS_API_RETRY_MAX_WAIT_SECONDS", "90.0")), 1.0)
ALL_BOOKMAKER_FILTER = "all"


def normalize_pitcher_key(name: str) -> str:
    normalized = unicodedata.normalize("NFKD", name or "")
    normalized = "".join(character for character in normalized if not unicodedata.combining(character))
    normalized = " ".join(normalized.casefold().replace(".", " ").split())
    if "," in normalized:
        parts = [part.strip() for part in normalized.split(",") if part.strip()]
        if len(parts) >= 2:
            normalized = " ".join(parts[1:] + parts[:1])
        else:
            normalized = normalized.replace(",", " ")
    return " ".join(normalized.split())


def normalize_team_code(team: str) -> str:
    return (team or "").strip().upper()


def normalize_team_name(team_name: str) -> str:
    return " ".join((team_name or "").casefold().replace(".", "").split())


def normalize_game_day(game_date: pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.to_datetime(game_date)
    if timestamp.tzinfo is None:
        return timestamp.normalize()
    return timestamp.tz_convert(ODDS_LOCAL_TIMEZONE).normalize().tz_localize(None)


def line_comparison_allowed_for_date(game_date: pd.Timestamp) -> bool:
    return True


def normalize_bookmaker_filter(value: str | None) -> str:
    normalized = " ".join(str(value or "").strip().casefold().split())
    return normalized or ALL_BOOKMAKER_FILTER


def bookmaker_filter_matches(
    bookmaker_key: str | None,
    bookmaker_title: str | None,
    bookmaker_filter: str | None,
) -> bool:
    normalized_filter = normalize_bookmaker_filter(bookmaker_filter)
    if normalized_filter == ALL_BOOKMAKER_FILTER:
        return True
    return normalized_filter in {
        normalize_bookmaker_filter(bookmaker_key),
        normalize_bookmaker_filter(bookmaker_title),
    }


def available_bookmaker_options(selected_lines: list[dict] | None = None) -> list[dict]:
    lines = selected_lines if selected_lines is not None else load_selected_lines()
    grouped: dict[str, dict[str, str]] = {}
    for line in lines:
        for bookmaker in line.get("bookmakers", []):
            bookmaker_key = str(bookmaker.get("key") or "").strip()
            bookmaker_title = str(bookmaker.get("title") or "").strip()
            normalized_key = normalize_bookmaker_filter(bookmaker_key)
            if normalized_key == ALL_BOOKMAKER_FILTER:
                continue
            existing = grouped.get(normalized_key)
            if existing is None:
                grouped[normalized_key] = {
                    "value": normalized_key,
                    "label": bookmaker_title or bookmaker_key or normalized_key.title(),
                }
                continue
            if not existing["label"] and (bookmaker_title or bookmaker_key):
                existing["label"] = bookmaker_title or bookmaker_key
    options = [{"value": ALL_BOOKMAKER_FILTER, "label": "All books"}]
    options.extend(
        sorted(
            grouped.values(),
            key=lambda option: option["label"].casefold(),
        )
    )
    return options


TEAM_NAME_TO_CODE = {
    normalize_team_name(alias): code
    for code, aliases in MLB_TEAM_ALIASES.items()
    for alias in aliases
}


@dataclass(frozen=True)
class MatchupRequest:
    game_date: pd.Timestamp
    pitcher: str
    pitcher_team: str
    opponent_team: str
    home_start: bool


@dataclass(frozen=True)
class OddsFetchSummary:
    requested_matchups: int
    fetched_matchups: int
    skipped_cached_matchups: int
    quotes_saved: int
    api_requests_made: int


def line_matchup_key(
    game_date: pd.Timestamp,
    pitcher: str,
    opponent_team: str,
    home_start: bool,
) -> str:
    return "|".join(
        [
            normalize_game_day(game_date).strftime("%Y-%m-%d"),
            normalize_pitcher_key(pitcher),
            normalize_team_code(opponent_team),
            str(int(bool(home_start))),
        ]
    )


def _quotes_for_matchup(
    quotes: list[dict],
    game_date: pd.Timestamp,
    pitcher: str,
    opponent_team: str,
    home_start: bool,
) -> list[dict]:
    key = line_matchup_key(game_date, pitcher, opponent_team, home_start)
    return [
        quote
        for quote in quotes
        if line_matchup_key(
            pd.to_datetime(quote["game_date"]),
            str(quote["pitcher"]),
            str(quote["opponent_team"]),
            bool(quote["home_start"]),
        )
        == key
    ]


def _selected_line_for_matchup(
    selected_lines: list[dict],
    game_date: pd.Timestamp,
    pitcher: str,
    opponent_team: str,
    home_start: bool,
) -> dict | None:
    key = line_matchup_key(game_date, pitcher, opponent_team, home_start)
    for line in selected_lines:
        if line_matchup_key(
            pd.to_datetime(line["game_date"]),
            str(line["pitcher"]),
            str(line["opponent_team"]),
            bool(line["home_start"]),
        ) == key:
            return line
    return None


def _filter_unsaved_matchups(
    matchups: Iterable[MatchupRequest],
    *,
    selected_lines: list[dict] | None = None,
) -> tuple[list[MatchupRequest], list[MatchupRequest]]:
    available_selected_lines = selected_lines if selected_lines is not None else load_selected_lines()
    missing: list[MatchupRequest] = []
    saved: list[MatchupRequest] = []
    for matchup in matchups:
        if _selected_line_for_matchup(
            selected_lines=available_selected_lines,
            game_date=matchup.game_date,
            pitcher=matchup.pitcher,
            opponent_team=matchup.opponent_team,
            home_start=matchup.home_start,
        ) is not None:
            saved.append(matchup)
        else:
            missing.append(matchup)
    return missing, saved


def summarize_line_quotes(quotes: list[dict]) -> dict | None:
    if not quotes:
        return None
    lines = sorted(float(quote["line"]) for quote in quotes)
    consensus_line = float(statistics.median(lines))
    return {
        "line": consensus_line,
        "bookmaker_count": len(quotes),
        "line_min": float(min(lines)),
        "line_max": float(max(lines)),
        "bookmakers": [
            {
                "key": quote.get("bookmaker_key"),
                "title": quote.get("bookmaker_title"),
                "line": float(quote["line"]),
                "over_price": quote.get("over_price"),
                "under_price": quote.get("under_price"),
            }
            for quote in sorted(quotes, key=lambda item: str(item.get("bookmaker_title", "")))
        ],
        "source": str(quotes[0].get("source", "cache")),
        "retrieved_at": str(quotes[0].get("retrieved_at", "")),
    }


def filter_line_summary_to_bookmaker(
    line_summary: dict | None,
    bookmaker_filter: str | None = None,
) -> dict | None:
    if line_summary is None:
        return None
    normalized_filter = normalize_bookmaker_filter(bookmaker_filter)
    if normalized_filter == ALL_BOOKMAKER_FILTER:
        return line_summary
    bookmakers = list(line_summary.get("bookmakers", []))
    for bookmaker in bookmakers:
        if not bookmaker_filter_matches(bookmaker.get("key"), bookmaker.get("title"), normalized_filter):
            continue
        bookmaker_line = bookmaker.get("line")
        if bookmaker_line is None:
            return None
        return {
            **line_summary,
            "line": float(bookmaker_line),
            "bookmaker_count": 1,
            "line_min": float(bookmaker_line),
            "line_max": float(bookmaker_line),
            "bookmakers": [dict(bookmaker)],
            "selected_bookmaker_key": bookmaker.get("key"),
            "selected_bookmaker_title": bookmaker.get("title"),
        }
    return None


def matchup_has_cached_quotes(
    *,
    game_date: pd.Timestamp,
    pitcher: str,
    opponent_team: str,
    home_start: bool,
    source_prefix: str | None = None,
) -> bool:
    selected_line = _selected_line_for_matchup(
        selected_lines=load_selected_lines(),
        game_date=game_date,
        pitcher=pitcher,
        opponent_team=opponent_team,
        home_start=home_start,
    )
    if selected_line is not None:
        return True

    quotes = _quotes_for_matchup(
        quotes=load_line_cache(),
        game_date=game_date,
        pitcher=pitcher,
        opponent_team=opponent_team,
        home_start=home_start,
    )
    if source_prefix is None:
        return bool(quotes)
    return any(str(quote.get("source", "")).startswith(source_prefix) for quote in quotes)


def filter_missing_cached_matchups(
    matchups: Iterable[MatchupRequest],
    *,
    source_prefix: str | None = None,
) -> tuple[list[MatchupRequest], list[MatchupRequest]]:
    missing: list[MatchupRequest] = []
    cached: list[MatchupRequest] = []
    for matchup in matchups:
        if matchup_has_cached_quotes(
            game_date=matchup.game_date,
            pitcher=matchup.pitcher,
            opponent_team=matchup.opponent_team,
            home_start=matchup.home_start,
            source_prefix=source_prefix,
        ):
            cached.append(matchup)
        else:
            missing.append(matchup)
    return missing, cached


def determine_line_side(value: float | int | None, line: float | None) -> str | None:
    if value is None or line is None:
        return None
    numeric_value = float(value)
    numeric_line = float(line)
    if numeric_value > numeric_line:
        return "over"
    if numeric_value < numeric_line:
        return "under"
    return "push"


def compare_prediction_to_line(
    *,
    predicted_strikeouts: float,
    line_summary: dict | None,
    actual_strikeouts: float | None = None,
) -> dict | None:
    if line_summary is None:
        return None

    line_value = float(line_summary["line"])
    predicted_delta = float(predicted_strikeouts) - line_value
    predicted_side = determine_line_side(predicted_strikeouts, line_value)
    actual_delta = (float(actual_strikeouts) - line_value) if actual_strikeouts is not None else None
    actual_side = determine_line_side(actual_strikeouts, line_value) if actual_strikeouts is not None else None
    clear_line_probability = None
    ats_outcome = None
    if actual_delta is not None:
        if predicted_delta == 0.0 or actual_delta == 0.0:
            ats_outcome = "push"
        elif predicted_delta * actual_delta > 0.0:
            ats_outcome = "win"
        else:
            ats_outcome = "loss"

    market_summary = build_market_probability_summary(
        predicted_strikeouts=predicted_strikeouts,
        line_summary=line_summary,
        actual_strikeouts=actual_strikeouts,
    )
    if predicted_side == "over":
        clear_line_probability = market_summary.get("over_probability")
    elif predicted_side == "under":
        clear_line_probability = market_summary.get("under_probability")

    comparison = {
        "line": line_value,
        "predicted_side": predicted_side,
        "predicted_edge": predicted_delta,
        "actual_strikeouts": (float(actual_strikeouts) if actual_strikeouts is not None else None),
        "actual_side": actual_side,
        "ats_outcome": ats_outcome,
        "bookmaker_count": line_summary.get("bookmaker_count"),
        "line_min": line_summary.get("line_min"),
        "line_max": line_summary.get("line_max"),
        "source": line_summary.get("source"),
        "retrieved_at": line_summary.get("retrieved_at"),
        "selected_bookmaker_key": line_summary.get("selected_bookmaker_key"),
        "selected_bookmaker_title": line_summary.get("selected_bookmaker_title"),
        "bookmakers": line_summary.get("bookmakers", []),
        **market_summary,
    }
    comparison["clear_line_probability"] = clear_line_probability
    return comparison


def lookup_actual_strikeouts(
    starts: pd.DataFrame,
    pitcher: str,
    opponent_team: str,
    game_date: pd.Timestamp,
    home_start: bool,
) -> float | None:
    game_day = normalize_game_day(game_date)
    try:
        resolved_pitcher = resolve_pitcher_name(starts, pitcher)
    except ValueError:
        return None
    rows = starts[
        (starts["player_name"] == resolved_pitcher)
        & (starts["batting_team"].str.upper() == normalize_team_code(opponent_team))
        & (starts["home_start"].astype(bool) == bool(home_start))
        & (pd.to_datetime(starts["game_date"]).dt.normalize() == game_day)
    ]
    if rows.empty:
        return None
    return float(rows.iloc[0]["strikeouts"])


def find_cached_line_summary(
    *,
    game_date: pd.Timestamp,
    pitcher: str,
    opponent_team: str,
    home_start: bool,
    bookmaker_filter: str | None = None,
) -> dict | None:
    selected_line = _selected_line_for_matchup(
        selected_lines=load_selected_lines(),
        game_date=game_date,
        pitcher=pitcher,
        opponent_team=opponent_team,
        home_start=home_start,
    )
    if selected_line is not None:
        return filter_line_summary_to_bookmaker(selected_line, bookmaker_filter)
    quotes = _quotes_for_matchup(
        quotes=load_line_cache(),
        game_date=game_date,
        pitcher=pitcher,
        opponent_team=opponent_team,
        home_start=home_start,
    )
    return filter_line_summary_to_bookmaker(summarize_line_quotes(quotes), bookmaker_filter)


def _to_eastern_local_date(value: str) -> pd.Timestamp:
    return pd.to_datetime(value, utc=True).tz_convert(ODDS_LOCAL_TIMEZONE).normalize().tz_localize(None)


def _resolve_event_team_code(team_name: str) -> str | None:
    return TEAM_NAME_TO_CODE.get(normalize_team_name(team_name))


def _odds_api_key() -> str | None:
    stored_key = odds_api_key()
    if stored_key is not None:
        return stored_key
    value = os.environ.get("ODDS_API_KEY", "").strip()
    return value or None


def _retry_wait_seconds(response: requests.Response | None, attempt: int) -> float:
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            text_value = str(retry_after).strip()
            try:
                return min(max(float(text_value), 0.1), ODDS_API_RETRY_MAX_WAIT_SECONDS)
            except ValueError:
                try:
                    retry_time = parsedate_to_datetime(text_value)
                except (TypeError, ValueError):
                    retry_time = None
                if retry_time is not None:
                    now = pd.Timestamp.utcnow().to_pydatetime()
                    retry_timestamp = retry_time if retry_time.tzinfo is not None else retry_time.replace(tzinfo=now.tzinfo)
                    wait_seconds = (retry_timestamp - now).total_seconds()
                    if wait_seconds > 0:
                        return min(wait_seconds, ODDS_API_RETRY_MAX_WAIT_SECONDS)
    backoff = ODDS_API_RETRY_BASE_SECONDS * (2**max(attempt - 1, 0))
    return min(backoff, ODDS_API_RETRY_MAX_WAIT_SECONDS)


def _odds_get_with_retry(*, url: str, params: dict[str, str], timeout: int, context: str) -> requests.Response:
    attempt = 0
    while True:
        attempt += 1
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            status_code = (
                error.response.status_code
                if isinstance(error, requests.HTTPError) and error.response is not None
                else None
            )
            retries_remaining = ODDS_API_MAX_RATE_LIMIT_RETRIES - (attempt - 1)
            if status_code == ODDS_API_RATE_LIMIT_STATUS and retries_remaining > 0:
                wait_seconds = _retry_wait_seconds(error.response, attempt)
                print(
                    (
                        "[odds] rate limited"
                        f" ({context}): retrying in {wait_seconds:.1f}s "
                        f"(attempt {attempt}/{ODDS_API_MAX_RATE_LIMIT_RETRIES + 1})"
                    ),
                    file=sys.stderr,
                )
                time.sleep(wait_seconds)
                continue
            raise


def _log_odds_request_error(*, context: str, error: requests.RequestException) -> None:
    message = f"[odds] request failed ({context}): {error}"
    if isinstance(error, requests.HTTPError) and error.response is not None:
        request_url = "unknown-url"
        if error.response.request is not None and error.response.request.url:
            split = urlsplit(error.response.request.url)
            query = parse_qsl(split.query, keep_blank_values=True)
            redacted_query = [
                (key, "***" if key.casefold() == "apikey" else value)
                for key, value in query
            ]
            request_url = urlunsplit((split.scheme, split.netloc, split.path, urlencode(redacted_query), split.fragment))
        message = (
            f"[odds] request failed ({context}): HTTP {error.response.status_code} for "
            f"{request_url}"
        )
    print(message, file=sys.stderr)


def _fetch_events_for_date(game_date: pd.Timestamp, api_key: str) -> list[dict]:
    response = _odds_get_with_retry(
        url=f"{ODDS_API_BASE_URL}/sports/{ODDS_API_SPORT}/events",
        params={"apiKey": api_key},
        timeout=30,
        context=f"live events for {normalize_game_day(game_date).strftime('%Y-%m-%d')}",
    )
    events = response.json()
    target_day = normalize_game_day(game_date)
    return [
        event
        for event in events
        if _to_eastern_local_date(event["commence_time"]) == target_day
    ]


def _fetch_event_props(event_id: str, api_key: str) -> dict:
    response = _odds_get_with_retry(
        url=f"{ODDS_API_BASE_URL}/sports/{ODDS_API_SPORT}/events/{event_id}/odds",
        params={
            "apiKey": api_key,
            "regions": "us",
            "markets": ODDS_API_MARKET,
            "oddsFormat": "american",
        },
        timeout=30,
        context=f"live props event {event_id}",
    )
    return response.json()


def _fetch_historical_events_for_date(
    *,
    game_date: pd.Timestamp,
    snapshot_time_utc: str,
    api_key: str,
) -> dict:
    day = normalize_game_day(game_date)
    response = _odds_get_with_retry(
        url=f"{ODDS_API_BASE_URL}/historical/sports/{ODDS_API_SPORT}/events",
        params={
            "apiKey": api_key,
            "date": f"{day.strftime('%Y-%m-%d')}T{snapshot_time_utc}",
            "commenceTimeFrom": f"{day.strftime('%Y-%m-%d')}T00:00:00Z",
            "commenceTimeTo": f"{day.strftime('%Y-%m-%d')}T23:59:59Z",
            "dateFormat": "iso",
        },
        timeout=30,
        context=f"historical events for {day.strftime('%Y-%m-%d')}",
    )
    return response.json()


def _fetch_historical_event_props(
    *,
    event_id: str,
    snapshot_date: str,
    api_key: str,
) -> dict:
    response = _odds_get_with_retry(
        url=f"{ODDS_API_BASE_URL}/historical/sports/{ODDS_API_SPORT}/events/{event_id}/odds",
        params={
            "apiKey": api_key,
            "regions": "us",
            "markets": ODDS_API_MARKET,
            "oddsFormat": "american",
            "date": snapshot_date,
        },
        timeout=30,
        context=f"historical props event {event_id}",
    )
    return response.json()


def _extract_contextualized_quotes(
    matchup: MatchupRequest,
    event: dict,
    event_props: dict,
) -> list[dict]:
    target_pitcher_key = normalize_pitcher_key(matchup.pitcher)
    contextualized_quotes: list[dict] = []
    for bookmaker in event_props.get("bookmakers", []):
        for market in bookmaker.get("markets", []):
            if market.get("key") != ODDS_API_MARKET:
                continue

            grouped: dict[tuple[str, float], dict[str, float | None]] = {}
            for outcome in market.get("outcomes", []):
                description = str(outcome.get("description") or "")
                point = outcome.get("point")
                if point is None or normalize_pitcher_key(description) != target_pitcher_key:
                    continue
                name = str(outcome.get("name", "")).strip().lower()
                group = grouped.setdefault((description, float(point)), {"over_price": None, "under_price": None})
                price = outcome.get("price")
                if name == "over":
                    group["over_price"] = float(price) if price is not None else None
                elif name == "under":
                    group["under_price"] = float(price) if price is not None else None

            for (description, line_value), price_info in grouped.items():
                contextualized_quotes.append(
                    {
                        "game_date": normalize_game_day(matchup.game_date).strftime("%Y-%m-%d"),
                        "pitcher": description,
                        "pitcher_key": target_pitcher_key,
                        "pitcher_team": normalize_team_code(matchup.pitcher_team),
                        "opponent_team": normalize_team_code(matchup.opponent_team),
                        "home_start": bool(matchup.home_start),
                        "event_id": str(event.get("id", "")),
                        "bookmaker_key": str(bookmaker.get("key", "")),
                        "bookmaker_title": str(bookmaker.get("title", "")),
                        "line": float(line_value),
                        "over_price": price_info["over_price"],
                        "under_price": price_info["under_price"],
                        "source": "the_odds_api_live",
                        "retrieved_at": pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                )
    return contextualized_quotes


def refresh_live_lines_for_matchups(
    matchups: list[MatchupRequest],
    *,
    force_refresh: bool = False,
) -> OddsFetchSummary:
    if not matchups:
        return OddsFetchSummary(0, 0, 0, 0, 0)
    api_key = _odds_api_key()
    if api_key is None:
        return OddsFetchSummary(len(matchups), 0, 0, 0, 0)

    target_matchups = list(matchups)
    target_matchups, saved_matchups = _filter_unsaved_matchups(target_matchups)
    skipped_cached = len(saved_matchups)
    if not target_matchups:
        return OddsFetchSummary(len(matchups), 0, skipped_cached, 0, 0)
    if not force_refresh:
        target_matchups, cached_matchups = filter_missing_cached_matchups(
            target_matchups,
            source_prefix="the_odds_api_",
        )
        skipped_cached += len(cached_matchups)
    if not target_matchups:
        return OddsFetchSummary(len(matchups), 0, skipped_cached, 0, 0)

    grouped_matchups: dict[str, list[MatchupRequest]] = {}
    for matchup in target_matchups:
        day_key = normalize_game_day(matchup.game_date).strftime("%Y-%m-%d")
        grouped_matchups.setdefault(day_key, []).append(matchup)

    all_quotes: list[dict] = []
    api_requests_made = 0
    for day_key, day_matchups in grouped_matchups.items():
        game_date = pd.to_datetime(day_key)
        api_requests_made += 1
        try:
            events = _fetch_events_for_date(game_date, api_key)
        except requests.RequestException as error:
            _log_odds_request_error(context=f"live events for {day_key}", error=error)
            continue
        event_lookup = {
            (
                _resolve_event_team_code(str(event.get("home_team", ""))),
                _resolve_event_team_code(str(event.get("away_team", ""))),
            ): event
            for event in events
        }
        fetched_event_props: dict[str, dict] = {}
        failed_event_props: set[str] = set()
        for matchup in day_matchups:
            event_key = (
                normalize_team_code(matchup.pitcher_team) if matchup.home_start else normalize_team_code(matchup.opponent_team),
                normalize_team_code(matchup.opponent_team) if matchup.home_start else normalize_team_code(matchup.pitcher_team),
            )
            event = event_lookup.get(event_key)
            if event is None:
                continue
            event_id = str(event.get("id", ""))
            if event_id in failed_event_props:
                continue
            if event_id not in fetched_event_props:
                api_requests_made += 1
                try:
                    fetched_event_props[event_id] = _fetch_event_props(event_id, api_key)
                except requests.RequestException as error:
                    _log_odds_request_error(
                        context=f"live props for {day_key} event {event_id}",
                        error=error,
                    )
                    failed_event_props.add(event_id)
                    continue
            all_quotes.extend(_extract_contextualized_quotes(matchup, event, fetched_event_props[event_id]))

    if all_quotes:
        persist_line_quotes(all_quotes)
    unique_fetched_matchups = {
        line_matchup_key(quote["game_date"], quote["pitcher"], quote["opponent_team"], bool(quote["home_start"]))
        for quote in all_quotes
    }
    return OddsFetchSummary(
        requested_matchups=len(matchups),
        fetched_matchups=len(unique_fetched_matchups),
        skipped_cached_matchups=skipped_cached,
        quotes_saved=len(all_quotes),
        api_requests_made=api_requests_made,
    )


def backfill_historical_lines_for_matchups(
    matchups: list[MatchupRequest],
    *,
    snapshot_time_utc: str = "12:00:00Z",
    pregame_offset_minutes: int = 60,
    force_refresh: bool = False,
) -> OddsFetchSummary:
    if not matchups:
        return OddsFetchSummary(0, 0, 0, 0, 0)
    api_key = _odds_api_key()
    if api_key is None:
        return OddsFetchSummary(len(matchups), 0, 0, 0, 0)

    target_matchups = list(matchups)
    target_matchups, saved_matchups = _filter_unsaved_matchups(target_matchups)
    skipped_cached = len(saved_matchups)
    if not target_matchups:
        return OddsFetchSummary(len(matchups), 0, skipped_cached, 0, 0)
    if not force_refresh:
        target_matchups, cached_matchups = filter_missing_cached_matchups(
            target_matchups,
            source_prefix="the_odds_api_historical",
        )
        skipped_cached += len(cached_matchups)
    if not target_matchups:
        return OddsFetchSummary(len(matchups), 0, skipped_cached, 0, 0)

    grouped_matchups: dict[str, list[MatchupRequest]] = {}
    for matchup in target_matchups:
        day_key = normalize_game_day(matchup.game_date).strftime("%Y-%m-%d")
        grouped_matchups.setdefault(day_key, []).append(matchup)

    all_quotes: list[dict] = []
    api_requests_made = 0
    for day_key, day_matchups in grouped_matchups.items():
        game_date = pd.to_datetime(day_key)
        api_requests_made += 1
        try:
            historical_events = _fetch_historical_events_for_date(
                game_date=game_date,
                snapshot_time_utc=snapshot_time_utc,
                api_key=api_key,
            )
        except requests.RequestException as error:
            _log_odds_request_error(context=f"historical events for {day_key}", error=error)
            continue
        events = historical_events.get("data", [])
        event_lookup = {
            (
                _resolve_event_team_code(str(event.get("home_team", ""))),
                _resolve_event_team_code(str(event.get("away_team", ""))),
            ): event
            for event in events
        }
        fetched_event_props: dict[str, dict] = {}
        failed_event_props: set[str] = set()
        for matchup in day_matchups:
            event_key = (
                normalize_team_code(matchup.pitcher_team) if matchup.home_start else normalize_team_code(matchup.opponent_team),
                normalize_team_code(matchup.opponent_team) if matchup.home_start else normalize_team_code(matchup.pitcher_team),
            )
            event = event_lookup.get(event_key)
            if event is None:
                continue
            event_id = str(event.get("id", ""))
            if event_id in failed_event_props:
                continue
            snapshot_date = (
                pd.to_datetime(event["commence_time"]) - pd.Timedelta(minutes=pregame_offset_minutes)
            ).strftime("%Y-%m-%dT%H:%M:%SZ")
            if event_id not in fetched_event_props:
                api_requests_made += 1
                try:
                    fetched_event_props[event_id] = _fetch_historical_event_props(
                        event_id=event_id,
                        snapshot_date=snapshot_date,
                        api_key=api_key,
                    )
                except requests.RequestException as error:
                    _log_odds_request_error(
                        context=f"historical props for {day_key} event {event_id}",
                        error=error,
                    )
                    failed_event_props.add(event_id)
                    continue
            all_quotes.extend(
                _extract_contextualized_quotes(matchup, event, fetched_event_props[event_id].get("data", {}))
            )

    for quote in all_quotes:
        quote["source"] = "the_odds_api_historical"
    if all_quotes:
        persist_line_quotes(all_quotes)
    unique_fetched_matchups = {
        line_matchup_key(quote["game_date"], quote["pitcher"], quote["opponent_team"], bool(quote["home_start"]))
        for quote in all_quotes
    }
    return OddsFetchSummary(
        requested_matchups=len(matchups),
        fetched_matchups=len(unique_fetched_matchups),
        skipped_cached_matchups=skipped_cached,
        quotes_saved=len(all_quotes),
        api_requests_made=api_requests_made,
    )


def infer_pitcher_team(
    starts: pd.DataFrame,
    pitcher: str,
    game_date: pd.Timestamp,
) -> str:
    resolved_pitcher = resolve_pitcher_name(starts, pitcher)
    normalized_game_date = normalize_game_day(game_date)
    history = starts[
        (starts["player_name"] == resolved_pitcher)
        & (pd.to_datetime(starts["game_date"]) < normalized_game_date)
    ].sort_values("game_date")
    if history.empty:
        raise ValueError(f"No prior team history found for pitcher '{resolved_pitcher}'.")
    return str(history.iloc[-1]["pitcher_team"]).upper()


def build_matchup_line_context(
    *,
    starts: pd.DataFrame,
    pitcher: str,
    opponent_team: str,
    game_date: pd.Timestamp,
    home_start: bool,
    refresh_live: bool,
    pitcher_team: str | None = None,
    bookmaker_filter: str | None = None,
) -> dict:
    resolved_pitcher = resolve_pitcher_name(starts, pitcher)
    normalized_opponent = normalize_team_code(opponent_team)
    normalized_pitcher_team = normalize_team_code(pitcher_team or "")
    if not normalized_pitcher_team and refresh_live:
        normalized_pitcher_team = normalize_team_code(infer_pitcher_team(starts, resolved_pitcher, game_date))
    if refresh_live:
        refresh_live_lines_for_matchups(
            [
                MatchupRequest(
                    game_date=normalize_game_day(game_date),
                    pitcher=resolved_pitcher,
                    pitcher_team=normalized_pitcher_team,
                    opponent_team=normalized_opponent,
                    home_start=bool(home_start),
                )
            ],
            force_refresh=False,
        )

    line_summary = find_cached_line_summary(
        game_date=game_date,
        pitcher=resolved_pitcher,
        opponent_team=normalized_opponent,
        home_start=bool(home_start),
        bookmaker_filter=bookmaker_filter,
    )
    actual_strikeouts = lookup_actual_strikeouts(
        starts=starts,
        pitcher=resolved_pitcher,
        opponent_team=normalized_opponent,
        game_date=game_date,
        home_start=bool(home_start),
    )
    return {
        "resolved_pitcher": resolved_pitcher,
        "pitcher_team": normalized_pitcher_team,
        "line_summary": line_summary,
        "actual_strikeouts": actual_strikeouts,
    }


def build_line_comparison(
    *,
    starts: pd.DataFrame,
    pitcher: str,
    opponent_team: str,
    game_date: pd.Timestamp,
    home_start: bool,
    predicted_strikeouts: float,
    pitcher_team: str | None = None,
    bookmaker_filter: str | None = None,
) -> dict | None:
    normalized_game_date = normalize_game_day(game_date)
    today = pd.Timestamp.today().normalize()
    line_context = build_matchup_line_context(
        starts=starts,
        pitcher=pitcher,
        opponent_team=opponent_team,
        game_date=normalized_game_date,
        home_start=home_start,
        refresh_live=normalized_game_date >= today,
        pitcher_team=pitcher_team,
        bookmaker_filter=bookmaker_filter,
    )
    line_summary = line_context["line_summary"]
    if line_summary is None:
        return unavailable_line_comparison(normalized_game_date)

    return line_context_to_comparison(
        line_context=line_context,
        predicted_strikeouts=predicted_strikeouts,
        game_date=normalized_game_date,
        bookmaker_filter=bookmaker_filter,
    )


def build_slate_line_contexts(
    *,
    starts: pd.DataFrame,
    matchups: list[MatchupRequest],
    refresh_live: bool = True,
    bookmaker_filter: str | None = None,
) -> dict[str, dict]:
    if not matchups:
        return {}
    normalized_today = pd.Timestamp.today().normalize()
    future_matchups = [
        matchup
        for matchup in matchups
        if normalized_today <= normalize_game_day(matchup.game_date)
    ]
    cached_line_summaries = {
        line_matchup_key(matchup.game_date, matchup.pitcher, matchup.opponent_team, matchup.home_start): (
            find_cached_line_summary(
                game_date=matchup.game_date,
                pitcher=matchup.pitcher,
                opponent_team=matchup.opponent_team,
                home_start=matchup.home_start,
                bookmaker_filter=bookmaker_filter,
            )
        )
        for matchup in matchups
    }
    has_any_cached_lines = any(summary is not None for summary in cached_line_summaries.values())
    if refresh_live and future_matchups and not has_any_cached_lines:
        refresh_live_lines_for_matchups(future_matchups, force_refresh=False)
        cached_line_summaries = {
            line_matchup_key(matchup.game_date, matchup.pitcher, matchup.opponent_team, matchup.home_start): (
                find_cached_line_summary(
                    game_date=matchup.game_date,
                    pitcher=matchup.pitcher,
                    opponent_team=matchup.opponent_team,
                    home_start=matchup.home_start,
                    bookmaker_filter=bookmaker_filter,
                )
            )
            for matchup in matchups
        }

    contexts: dict[str, dict] = {}
    for matchup in matchups:
        matchup_key = line_matchup_key(
            matchup.game_date,
            matchup.pitcher,
            matchup.opponent_team,
            matchup.home_start,
        )
        line_summary = cached_line_summaries.get(matchup_key)
        actual_strikeouts = lookup_actual_strikeouts(
            starts=starts,
            pitcher=matchup.pitcher,
            opponent_team=matchup.opponent_team,
            game_date=matchup.game_date,
            home_start=matchup.home_start,
        )
        contexts[matchup_key] = {
            "line_summary": line_summary,
            "actual_strikeouts": actual_strikeouts,
        }
    return contexts


def unavailable_line_comparison(game_date: pd.Timestamp) -> dict:
    normalized_game_date = normalize_game_day(game_date)
    is_historical = normalized_game_date < pd.Timestamp.today().normalize()
    return {
        "available": False,
        "lookup_mode": ("historical_cache" if is_historical else "live_or_cache"),
        "message": (
            "No saved historical line was found for this matchup."
            if is_historical
            else "No live or cached strikeout line was available for this matchup."
        ),
    }


def line_context_to_comparison(
    *,
    line_context: dict,
    predicted_strikeouts: float,
    game_date: pd.Timestamp,
    bookmaker_filter: str | None = None,
) -> dict:
    line_summary = filter_line_summary_to_bookmaker(
        line_context.get("line_summary"),
        bookmaker_filter,
    )
    if line_summary is None:
        return unavailable_line_comparison(game_date)

    comparison = compare_prediction_to_line(
        predicted_strikeouts=predicted_strikeouts,
        line_summary=line_summary,
        actual_strikeouts=line_context.get("actual_strikeouts"),
    )
    if comparison is None:
        return unavailable_line_comparison(game_date)
    comparison["available"] = True
    comparison["lookup_mode"] = (
        "historical_cache"
        if normalize_game_day(game_date) < pd.Timestamp.today().normalize()
        else "live_or_cache"
    )
    return comparison


def build_ats_metrics(
    *,
    evaluation_rows: pd.DataFrame,
    predictions: pd.Series | list[float],
    thresholds: list[float] | None = None,
    bookmaker_filter: str | None = None,
) -> dict:
    thresholds = thresholds or ATS_EDGE_THRESHOLDS
    selected_lines = load_selected_lines()
    if evaluation_rows.empty:
        return {
            "line_coverage": 0.0,
            "line_matched_games": 0,
            "available_games": 0,
            "thresholds": {},
        }

    test_frame = evaluation_rows.copy().reset_index(drop=True)
    test_frame["prediction"] = pd.Series(predictions, index=test_frame.index, dtype=float)
    comparisons: list[dict] = []
    for row in test_frame.itertuples(index=False):
        line_summary = _selected_line_for_matchup(
            selected_lines=selected_lines,
            game_date=row.game_date,
            pitcher=row.player_name,
            opponent_team=row.batting_team,
            home_start=bool(row.home_start),
        )
        line_summary = filter_line_summary_to_bookmaker(line_summary, bookmaker_filter)
        if line_summary is None:
            continue
        comparison = compare_prediction_to_line(
            predicted_strikeouts=float(row.prediction),
            line_summary=line_summary,
            actual_strikeouts=float(row.strikeouts),
        )
        if comparison is not None:
            comparisons.append(comparison)

    thresholds_payload: dict[str, dict[str, float | int | None]] = {}
    for threshold in thresholds:
        eligible = [
            comparison
            for comparison in comparisons
            if abs(float(comparison["predicted_edge"])) >= float(threshold)
        ]
        wins = sum(1 for comparison in eligible if comparison["ats_outcome"] == "win")
        losses = sum(1 for comparison in eligible if comparison["ats_outcome"] == "loss")
        pushes = sum(1 for comparison in eligible if comparison["ats_outcome"] == "push")
        graded = wins + losses
        thresholds_payload[f"{float(threshold):.1f}"] = {
            "eligible": len(eligible),
            "wins": wins,
            "losses": losses,
            "pushes": pushes,
            "win_rate": (float(wins / graded) if graded else None),
        }

    matched_games = len(comparisons)
    available_games = int(len(test_frame))
    return {
        "line_coverage": float(matched_games / available_games) if available_games else 0.0,
        "line_matched_games": matched_games,
        "available_games": available_games,
        "thresholds": thresholds_payload,
        "market": summarize_market_frame(pd.DataFrame(comparisons)),
    }
