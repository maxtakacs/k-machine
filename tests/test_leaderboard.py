from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from k_machine.odds.leaderboard import build_ats_leaderboard, summarize_ats_line_database


class LeaderboardBookBreakdownTests(unittest.TestCase):
    def test_summarize_ats_line_database_counts_settled_and_unsettled_matchups(self) -> None:
        starts = pd.DataFrame(
            [
                {
                    "player_name": "Max Fried",
                    "batting_team": "SF",
                    "home_start": False,
                    "game_date": pd.Timestamp("2025-09-28"),
                    "strikeouts": 8,
                }
            ]
        )
        selected_lines = [
            {
                "game_date": "2025-09-28",
                "pitcher": "Max Fried",
                "opponent_team": "SF",
                "home_start": False,
                "line": 7.0,
                "bookmakers": [],
            },
            {
                "game_date": "2025-09-29",
                "pitcher": "Chris Sale",
                "opponent_team": "NYM",
                "home_start": True,
                "line": 6.5,
                "bookmakers": [],
            },
        ]

        with (
            patch("k_machine.odds.leaderboard.load_selected_lines", return_value=selected_lines),
            patch("k_machine.odds.leaderboard.load_line_history", return_value=[{"id": 1}, {"id": 2}]),
        ):
            summary = summarize_ats_line_database(starts=starts)

        self.assertEqual(summary["history_quotes"], 2)
        self.assertEqual(summary["selected_lines"], 2)
        self.assertEqual(summary["settled_matchups"], 1)
        self.assertEqual(summary["unsettled_matchups"], 1)

    def test_build_ats_leaderboard_includes_per_book_rows(self) -> None:
        starts = pd.DataFrame(
            [
                {
                    "player_name": "Max Fried",
                    "batting_team": "SF",
                    "home_start": False,
                    "game_date": pd.Timestamp("2025-09-28"),
                    "strikeouts": 8,
                }
            ]
        )
        selected_lines = [
            {
                "game_date": "2025-09-28",
                "pitcher": "Max Fried",
                "opponent_team": "SF",
                "home_start": False,
                "line": 7.0,
                "bookmakers": [
                    {"key": "draftkings", "title": "DraftKings", "line": 6.5, "over_price": -120, "under_price": 100},
                    {"key": "fanduel", "title": "FanDuel", "line": 7.5, "over_price": 110, "under_price": -130},
                ],
            }
        ]

        with (
            patch("k_machine.odds.leaderboard.load_selected_lines", return_value=selected_lines),
            patch("k_machine.odds.leaderboard.load_line_history", return_value=[]),
            patch(
                "k_machine.odds.leaderboard.predict_matchup",
                return_value={"predicted_strikeouts": 7.2},
            ),
        ):
            result = build_ats_leaderboard(
                starts=starts,
                model_bundles={"active": (object(), {"model_type": "hist_gradient_boosting_poisson"})},
                spec_names=["active"],
            )

        all_time_row = result["windows"][0]["rows"][0]
        self.assertEqual(all_time_row["wins"], 1)
        self.assertEqual(all_time_row["book_rows"][0]["bookmaker_title"], "DraftKings")
        self.assertEqual(all_time_row["book_rows"][0]["wins"], 1)
        self.assertEqual(all_time_row["book_rows"][1]["bookmaker_title"], "FanDuel")
        self.assertEqual(all_time_row["book_rows"][1]["losses"], 1)


if __name__ == "__main__":
    unittest.main()
