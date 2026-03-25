from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from k_machine.lineups import service as lineup_service
from k_machine.slate import service as slate_service


class ScheduleTeamResolutionTests(unittest.TestCase):
    def test_match_scheduled_game_falls_back_to_team_id_when_abbreviation_is_missing(self) -> None:
        games = [
            {
                "gamePk": 823244,
                "teams": {
                    "away": {"team": {"id": 147, "name": "New York Yankees"}},
                    "home": {"team": {"id": 137, "name": "San Francisco Giants"}},
                },
            }
        ]

        with patch.object(
            lineup_service,
            "_team_lookup_maps",
            return_value=(
                {"NYY": 147, "SF": 137},
                {147: "NYY", 137: "SF"},
                {"new york yankees": "NYY", "san francisco giants": "SF"},
            ),
        ):
            matched = lineup_service._match_scheduled_game(
                games=games,
                pitcher_team="SF",
                opponent_team="NYY",
                home_start=True,
            )

        self.assertIsNotNone(matched)
        self.assertEqual(matched["gamePk"], 823244)

    def test_fetch_daily_slate_falls_back_to_team_id_when_abbreviation_is_missing(self) -> None:
        class _Response:
            def raise_for_status(self) -> None:
                return None

            def json(self) -> dict:
                return {
                    "dates": [
                        {
                            "games": [
                                {
                                    "gamePk": 823244,
                                    "gameDate": "2026-03-26T00:05:00Z",
                                    "gameType": "R",
                                    "status": {"detailedState": "Pre-Game"},
                                    "gameNumber": 1,
                                    "doubleHeader": "N",
                                    "teams": {
                                        "away": {
                                            "team": {"id": 147, "name": "New York Yankees"},
                                            "probablePitcher": {"id": 1, "fullName": "Away Pitcher"},
                                        },
                                        "home": {
                                            "team": {"id": 137, "name": "San Francisco Giants"},
                                            "probablePitcher": {"id": 2, "fullName": "Home Pitcher"},
                                        },
                                    },
                                }
                            ]
                        }
                    ]
                }

        with (
            patch.object(slate_service.requests, "get", return_value=_Response()),
            patch.object(
                slate_service,
                "resolve_team_code_from_api_team",
                side_effect=lambda payload: {147: "NYY", 137: "SF"}[int(payload["id"])],
            ),
        ):
            games = slate_service.fetch_daily_slate(pd.Timestamp("2026-03-25"))

        self.assertEqual(len(games), 1)
        self.assertEqual(games[0].away_team, "NYY")
        self.assertEqual(games[0].home_team, "SF")


if __name__ == "__main__":
    unittest.main()
