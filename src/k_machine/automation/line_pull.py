from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from k_machine.data.io import load_starter_table
from k_machine.odds.cache import load_line_history, load_selected_lines
from k_machine.odds.service import (
    MatchupRequest,
    OddsFetchSummary,
    refresh_live_lines_for_matchups,
)
from k_machine.settings import (
    append_automation_run_log,
    effective_odds_api_key_present,
    load_line_pull_automation_settings,
    save_line_pull_automation_settings,
)
from k_machine.slate.service import fetch_daily_slate


@dataclass
class AutomationRunResult:
    success: bool
    date: str
    matchups_found: int
    requested_matchups: int
    fetched_matchups: int
    skipped_cached_matchups: int
    quotes_saved: int
    api_requests_made: int
    message: str


def _summary_to_dict(summary: OddsFetchSummary) -> dict[str, int]:
    return {
        "requested_matchups": summary.requested_matchups,
        "fetched_matchups": summary.fetched_matchups,
        "skipped_cached_matchups": summary.skipped_cached_matchups,
        "quotes_saved": summary.quotes_saved,
        "api_requests_made": summary.api_requests_made,
    }


def live_matchups_for_date(game_date: pd.Timestamp) -> list[MatchupRequest]:
    games = fetch_daily_slate(game_date)
    matchups: list[MatchupRequest] = []
    for game in games:
        if game.away_pitcher:
            matchups.append(
                MatchupRequest(
                    game_date=game_date,
                    pitcher=game.away_pitcher,
                    pitcher_team=game.away_team,
                    opponent_team=game.home_team,
                    home_start=False,
                )
            )
        if game.home_pitcher:
            matchups.append(
                MatchupRequest(
                    game_date=game_date,
                    pitcher=game.home_pitcher,
                    pitcher_team=game.home_team,
                    opponent_team=game.away_team,
                    home_start=True,
                )
            )
    return matchups


def run_daily_line_pull(*, game_date: pd.Timestamp | None = None, force_refresh: bool = False) -> AutomationRunResult:
    normalized_date = pd.to_datetime(game_date or pd.Timestamp.today()).normalize()
    if not effective_odds_api_key_present():
        result = AutomationRunResult(
            success=False,
            date=normalized_date.strftime("%Y-%m-%d"),
            matchups_found=0,
            requested_matchups=0,
            fetched_matchups=0,
            skipped_cached_matchups=0,
            quotes_saved=0,
            api_requests_made=0,
            message="No Odds API key is stored. Save a key before running live line pulls.",
        )
        _record_automation_result(result)
        return result

    # Ensure the starter table exists before users attempt future live pulls.
    load_starter_table()
    matchups = live_matchups_for_date(normalized_date)
    summary = refresh_live_lines_for_matchups(matchups, force_refresh=force_refresh)
    result = AutomationRunResult(
        success=True,
        date=normalized_date.strftime("%Y-%m-%d"),
        matchups_found=len(matchups),
        requested_matchups=summary.requested_matchups,
        fetched_matchups=summary.fetched_matchups,
        skipped_cached_matchups=summary.skipped_cached_matchups,
        quotes_saved=summary.quotes_saved,
        api_requests_made=summary.api_requests_made,
        message=(
            f"Processed {len(matchups)} matchup(s); saved {summary.quotes_saved} quote(s) "
            f"from {summary.api_requests_made} API request(s)."
        ),
    )
    _record_automation_result(result)
    return result


def _record_automation_result(result: AutomationRunResult) -> None:
    timestamp = pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
    automation_settings = load_line_pull_automation_settings()
    automation_settings["last_run_at"] = timestamp
    automation_settings["last_result"] = result.message if result.success else None
    automation_settings["last_error"] = None if result.success else result.message
    save_line_pull_automation_settings(automation_settings)
    append_automation_run_log(
        {
            "run_at": timestamp,
            "result": asdict(result),
            "line_database": {
                "history_quotes": len(load_line_history()),
                "selected_lines": len(load_selected_lines()),
            },
        }
    )
