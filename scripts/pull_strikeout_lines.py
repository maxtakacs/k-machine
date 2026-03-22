from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from k_machine.data.io import load_starter_table
from k_machine.features.baseline import resolve_pitcher_name
from k_machine.odds.cache import load_line_history, load_selected_lines
from k_machine.odds.service import (
    MatchupRequest,
    OddsFetchSummary,
    backfill_historical_lines_for_matchups,
    refresh_live_lines_for_matchups,
)
from k_machine.slate.service import fetch_daily_slate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pull MLB pitcher strikeout lines into the permanent local line database."
    )
    parser.add_argument(
        "--date",
        help="Single date in YYYY-MM-DD. Defaults to today.",
    )
    parser.add_argument(
        "--start-date",
        help="Range start date in YYYY-MM-DD for multi-day pulls.",
    )
    parser.add_argument(
        "--end-date",
        help="Range end date in YYYY-MM-DD for multi-day pulls.",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "live", "historical"],
        default="auto",
        help="Pull live lines, historical lines, or infer by date.",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help=(
            "Ignore raw quote cache checks for unsaved matchups only. Saved selected lines are never "
            "re-requested from the provider."
        ),
    )
    parser.add_argument(
        "--historical-snapshot-time-utc",
        default="12:00:00Z",
        help="Daily snapshot time used to discover historical events.",
    )
    parser.add_argument(
        "--historical-pregame-offset-minutes",
        type=int,
        default=60,
        help="Minutes before first pitch for historical odds snapshots.",
    )
    return parser.parse_args()


def _resolve_dates(args: argparse.Namespace) -> list[pd.Timestamp]:
    if args.start_date or args.end_date:
        if not args.start_date or not args.end_date:
            raise ValueError("Both --start-date and --end-date are required for range pulls.")
        start = pd.to_datetime(args.start_date).normalize()
        end = pd.to_datetime(args.end_date).normalize()
        if end < start:
            raise ValueError("--end-date must be on or after --start-date.")
        return list(pd.date_range(start=start, end=end, freq="D"))
    target = pd.to_datetime(args.date or pd.Timestamp.today()).normalize()
    return [target]


def _live_matchups_for_date(game_date: pd.Timestamp) -> list[MatchupRequest]:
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


def _historical_matchups_for_date(starts: pd.DataFrame, game_date: pd.Timestamp) -> list[MatchupRequest]:
    day = pd.to_datetime(game_date).normalize()
    rows = starts[pd.to_datetime(starts["game_date"]).dt.normalize() == day].copy()
    if rows.empty:
        return []
    rows = rows.sort_values(["game_pk", "home_start"])
    matchups: list[MatchupRequest] = []
    for row in rows.itertuples(index=False):
        try:
            resolved_pitcher = resolve_pitcher_name(starts, str(row.player_name))
        except Exception:  # noqa: BLE001
            resolved_pitcher = str(row.player_name)
        matchups.append(
            MatchupRequest(
                game_date=day,
                pitcher=resolved_pitcher,
                pitcher_team=str(row.pitcher_team).upper(),
                opponent_team=str(row.batting_team).upper(),
                home_start=bool(row.home_start),
            )
        )
    return matchups


def _mode_for_date(mode: str, game_date: pd.Timestamp) -> str:
    if mode != "auto":
        return mode
    return "historical" if pd.to_datetime(game_date).normalize() < pd.Timestamp.today().normalize() else "live"


def _summary_to_dict(summary: OddsFetchSummary) -> dict[str, int]:
    return {
        "requested_matchups": summary.requested_matchups,
        "fetched_matchups": summary.fetched_matchups,
        "skipped_cached_matchups": summary.skipped_cached_matchups,
        "quotes_saved": summary.quotes_saved,
        "api_requests_made": summary.api_requests_made,
    }


def main() -> None:
    args = parse_args()
    dates = _resolve_dates(args)
    starts: pd.DataFrame | None = None
    results: list[dict] = []

    for game_date in dates:
        mode = _mode_for_date(args.mode, game_date)
        if mode == "live":
            matchups = _live_matchups_for_date(game_date)
            summary = refresh_live_lines_for_matchups(
                matchups,
                force_refresh=args.force_refresh,
            )
        else:
            if starts is None:
                starts = load_starter_table()
            matchups = _historical_matchups_for_date(starts, game_date)
            summary = backfill_historical_lines_for_matchups(
                matchups,
                snapshot_time_utc=args.historical_snapshot_time_utc,
                pregame_offset_minutes=args.historical_pregame_offset_minutes,
                force_refresh=args.force_refresh,
            )

        results.append(
            {
                "date": game_date.strftime("%Y-%m-%d"),
                "mode": mode,
                "matchups_found": len(matchups),
                "summary": _summary_to_dict(summary),
            }
        )

    aggregate = {
        "dates_processed": len(results),
        "total_matchups_found": sum(item["matchups_found"] for item in results),
        "total_api_requests_made": sum(item["summary"]["api_requests_made"] for item in results),
        "total_quotes_saved": sum(item["summary"]["quotes_saved"] for item in results),
    }
    print(
        json.dumps(
            {
                "aggregate": aggregate,
                "line_database": {
                    "history_quotes": len(load_line_history()),
                    "selected_lines": len(load_selected_lines()),
                },
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
