from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import requests

from k_machine.odds.service import (
    MatchupRequest,
    build_line_comparison,
    build_slate_line_contexts,
    line_matchup_key,
    line_context_to_comparison,
)
from k_machine.predict.service import predict_matchup
from k_machine.features.baseline import resolve_pitcher_name


SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"


@dataclass
class SlateGame:
    game_pk: int
    game_date: pd.Timestamp
    status: str
    away_team: str
    home_team: str
    away_pitcher: str | None
    home_pitcher: str | None


def fetch_daily_slate(game_date: pd.Timestamp) -> list[SlateGame]:
    response = requests.get(
        SCHEDULE_URL,
        params={
            "sportId": 1,
            "date": game_date.strftime("%Y-%m-%d"),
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
        away = game.get("teams", {}).get("away", {})
        home = game.get("teams", {}).get("home", {})
        games.append(
            SlateGame(
                game_pk=int(game["gamePk"]),
                game_date=pd.to_datetime(game.get("gameDate")),
                status=str(game.get("status", {}).get("detailedState", "Unknown")),
                away_team=str(away.get("team", {}).get("abbreviation", "")),
                home_team=str(home.get("team", {}).get("abbreviation", "")),
                away_pitcher=(away.get("probablePitcher") or {}).get("fullName"),
                home_pitcher=(home.get("probablePitcher") or {}).get("fullName"),
            )
        )
    return games


def _project_game_side(
    starts: pd.DataFrame,
    model_bundles: dict[str, tuple[object, dict]],
    selected_model_types: list[str],
    game: SlateGame,
    pitcher_name: str | None,
    opponent_team: str,
    home_start: int,
    cutoff_date: pd.Timestamp,
    compare_to_line: bool = False,
    line_contexts: dict[str, dict] | None = None,
) -> dict:
    row = {
        "game_pk": game.game_pk,
        "game_date": game.game_date.strftime("%Y-%m-%d"),
        "status": game.status,
        "pitcher": pitcher_name or "TBD",
        "opponent_team": opponent_team,
        "home_start": bool(home_start),
        "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "projections": {model_type: None for model_type in selected_model_types},
        "line_comparisons": {model_type: None for model_type in selected_model_types},
        "details": None,
    }
    if not pitcher_name:
        row["details"] = "No probable starter was listed by the schedule source."
        return row

    try:
        representative_result: dict | None = None
        for model_type in selected_model_types:
            model, metadata = model_bundles[model_type]
            result = predict_matchup(
                starts=starts,
                model=model,
                metadata=metadata,
                pitcher=pitcher_name,
                opponent_team=opponent_team,
                cutoff_date=cutoff_date,
                home_start=home_start,
            )
            row["projections"][model_type] = float(result["predicted_strikeouts"])
            if compare_to_line:
                if line_contexts is None:
                    row["line_comparisons"][model_type] = build_line_comparison(
                        starts=starts,
                        pitcher=result["pitcher"],
                        opponent_team=opponent_team,
                        game_date=game.game_date,
                        home_start=bool(home_start),
                        predicted_strikeouts=float(result["predicted_strikeouts"]),
                        pitcher_team=result.get("pitcher_team"),
                    )
                else:
                    line_context = line_contexts.get(
                        line_matchup_key(game.game_date, result["pitcher"], opponent_team, bool(home_start)),
                        {},
                    )
                    row["line_comparisons"][model_type] = line_context_to_comparison(
                        line_context=line_context,
                        predicted_strikeouts=float(result["predicted_strikeouts"]),
                        game_date=game.game_date,
                    )
            if representative_result is None:
                representative_result = result
        if representative_result is not None:
            row["details"] = {
                "pitcher_recent_k": representative_result["feature_row"].get("pitcher_strikeouts_last_5"),
                "opp_recent_k_rate": representative_result["feature_row"].get("opp_k_rate_last_5"),
                "pitcher_vs_opp_recent_k": representative_result["feature_row"].get(
                    "pitcher_vs_opp_avg_strikeouts_last_365d"
                ),
            }
    except Exception as exc:  # noqa: BLE001
        row["details"] = str(exc)
    return row


def project_daily_slate(
    starts: pd.DataFrame,
    model_bundles: dict[str, tuple[object, dict]],
    selected_model_types: list[str],
    game_date: pd.Timestamp,
    compare_to_line: bool = False,
) -> dict:
    games = fetch_daily_slate(game_date)
    cutoff_date = pd.to_datetime(game_date.normalize()) - pd.Timedelta(days=1)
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
    line_contexts = build_slate_line_contexts(starts=starts, matchups=slate_matchups) if compare_to_line else None
    rows: list[dict] = []
    for game in games:
        rows.append(
            _project_game_side(
                starts=starts,
                model_bundles=model_bundles,
                selected_model_types=selected_model_types,
                game=game,
                pitcher_name=game.away_pitcher,
                opponent_team=game.home_team,
                home_start=0,
                cutoff_date=cutoff_date,
                compare_to_line=compare_to_line,
                line_contexts=line_contexts,
            )
        )
        rows.append(
            _project_game_side(
                starts=starts,
                model_bundles=model_bundles,
                selected_model_types=selected_model_types,
                game=game,
                pitcher_name=game.home_pitcher,
                opponent_team=game.away_team,
                home_start=1,
                cutoff_date=cutoff_date,
                compare_to_line=compare_to_line,
                line_contexts=line_contexts,
            )
        )

    return {
        "selected_date": game_date.strftime("%Y-%m-%d"),
        "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
        "game_count": len(games),
        "selected_model_types": selected_model_types,
        "compare_to_line": compare_to_line,
        "rows": rows,
    }
