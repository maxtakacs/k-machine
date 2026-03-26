from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from k_machine.odds.service import (
    MatchupRequest,
    _extract_contextualized_quotes,
    build_slate_line_contexts,
    compare_prediction_to_line,
    line_matchup_key,
    line_comparison_allowed_for_date,
    lookup_actual_strikeouts,
    normalize_pitcher_key,
)


class OddsServiceNormalizationTests(unittest.TestCase):
    def test_normalize_pitcher_key_reorders_last_first_names(self) -> None:
        self.assertEqual(normalize_pitcher_key("Fried, Max"), "max fried")
        self.assertEqual(normalize_pitcher_key("Max Fried"), "max fried")
        self.assertEqual(normalize_pitcher_key("J.P. Sears"), "j p sears")

    def test_extract_quotes_matches_resolved_pitcher_names(self) -> None:
        matchup = MatchupRequest(
            game_date=pd.Timestamp("2026-03-25"),
            pitcher="Fried, Max",
            pitcher_team="NYY",
            opponent_team="SF",
            home_start=False,
        )
        event = {"id": "evt_1"}
        event_props = {
            "bookmakers": [
                {
                    "key": "draftkings",
                    "title": "DraftKings",
                    "markets": [
                        {
                            "key": "pitcher_strikeouts",
                            "outcomes": [
                                {"description": "Max Fried", "point": 5.5, "name": "Over", "price": -115},
                                {"description": "Max Fried", "point": 5.5, "name": "Under", "price": -105},
                            ],
                        }
                    ],
                }
            ]
        }

        quotes = _extract_contextualized_quotes(matchup, event, event_props)

        self.assertEqual(len(quotes), 1)
        self.assertEqual(quotes[0]["pitcher"], "Max Fried")
        self.assertEqual(
            line_matchup_key(matchup.game_date, matchup.pitcher, matchup.opponent_team, matchup.home_start),
            line_matchup_key(
                quotes[0]["game_date"],
                quotes[0]["pitcher"],
                quotes[0]["opponent_team"],
                quotes[0]["home_start"],
            ),
        )

    def test_line_comparison_allowed_for_multi_day_future_dates(self) -> None:
        self.assertTrue(line_comparison_allowed_for_date(pd.Timestamp.today().normalize() + pd.Timedelta(days=7)))

    def test_build_slate_line_contexts_refreshes_for_multi_day_future_matchups(self) -> None:
        future_matchup = MatchupRequest(
            game_date=pd.Timestamp.today().normalize() + pd.Timedelta(days=5),
            pitcher="Max Fried",
            pitcher_team="NYY",
            opponent_team="SF",
            home_start=False,
        )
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

        with (
            patch("k_machine.odds.service.refresh_live_lines_for_matchups") as refresh_mock,
            patch("k_machine.odds.service.find_cached_line_summary", return_value=None),
            patch("k_machine.odds.service.lookup_actual_strikeouts", return_value=None),
        ):
            build_slate_line_contexts(starts=starts, matchups=[future_matchup])

        refresh_mock.assert_called_once_with([future_matchup], force_refresh=False)

    def test_lookup_actual_strikeouts_resolves_last_first_starter_names(self) -> None:
        starts = pd.DataFrame(
            [
                {
                    "player_name": "Fried, Max",
                    "batting_team": "SF",
                    "home_start": False,
                    "game_date": pd.Timestamp("2026-03-25"),
                    "strikeouts": 4,
                }
            ]
        )

        result = lookup_actual_strikeouts(
            starts=starts,
            pitcher="Max Fried",
            opponent_team="SF",
            game_date=pd.Timestamp("2026-03-25"),
            home_start=False,
        )

        self.assertEqual(result, 4.0)

    def test_compare_prediction_to_line_uses_over_probability_for_over_calls(self) -> None:
        comparison = compare_prediction_to_line(
            predicted_strikeouts=7.2,
            line_summary={"line": 6.5, "bookmaker_count": 1, "line_min": 6.5, "line_max": 6.5},
        )

        self.assertEqual(comparison["predicted_side"], "over")
        self.assertEqual(comparison["clear_line_probability"], comparison["over_probability"])

    def test_compare_prediction_to_line_uses_under_probability_for_under_calls(self) -> None:
        comparison = compare_prediction_to_line(
            predicted_strikeouts=5.2,
            line_summary={"line": 6.5, "bookmaker_count": 1, "line_min": 6.5, "line_max": 6.5},
        )

        self.assertEqual(comparison["predicted_side"], "under")
        self.assertEqual(comparison["clear_line_probability"], comparison["under_probability"])


if __name__ == "__main__":
    unittest.main()
