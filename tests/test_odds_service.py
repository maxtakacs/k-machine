from __future__ import annotations

import unittest
from unittest.mock import Mock, patch

import pandas as pd
import requests

from k_machine.odds.service import (
    MatchupRequest,
    _extract_contextualized_quotes,
    _odds_get_with_retry,
    build_slate_line_contexts,
    compare_prediction_to_line,
    filter_missing_cached_matchups,
    find_cached_line_summary,
    line_matchup_key,
    line_comparison_allowed_for_date,
    lookup_actual_strikeouts,
    normalize_pitcher_key,
    refresh_live_lines_for_matchups,
)


class OddsServiceNormalizationTests(unittest.TestCase):
    def test_normalize_pitcher_key_reorders_last_first_names(self) -> None:
        self.assertEqual(normalize_pitcher_key("Fried, Max"), "max fried")
        self.assertEqual(normalize_pitcher_key("Max Fried"), "max fried")
        self.assertEqual(normalize_pitcher_key("J.P. Sears"), "j p sears")
        self.assertEqual(normalize_pitcher_key("Sánchez, Cristopher"), "cristopher sanchez")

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

    def test_extract_quotes_matches_accented_pitcher_names(self) -> None:
        matchup = MatchupRequest(
            game_date=pd.Timestamp("2026-03-26"),
            pitcher="Cristopher Sánchez",
            pitcher_team="PHI",
            opponent_team="ATL",
            home_start=True,
        )
        event = {"id": "evt_2"}
        event_props = {
            "bookmakers": [
                {
                    "key": "fanduel",
                    "title": "FanDuel",
                    "markets": [
                        {
                            "key": "pitcher_strikeouts",
                            "outcomes": [
                                {"description": "Cristopher Sanchez", "point": 6.5, "name": "Over", "price": -110},
                                {"description": "Cristopher Sanchez", "point": 6.5, "name": "Under", "price": -110},
                            ],
                        }
                    ],
                }
            ]
        }

        quotes = _extract_contextualized_quotes(matchup, event, event_props)
        self.assertEqual(len(quotes), 1)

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

    def test_build_slate_line_contexts_skips_live_refresh_when_day_already_has_some_saved_lines(self) -> None:
        matchups = [
            MatchupRequest(
                game_date=pd.Timestamp.today().normalize() + pd.Timedelta(days=5),
                pitcher="Max Fried",
                pitcher_team="NYY",
                opponent_team="SF",
                home_start=False,
            ),
            MatchupRequest(
                game_date=pd.Timestamp.today().normalize() + pd.Timedelta(days=5),
                pitcher="Logan Webb",
                pitcher_team="SF",
                opponent_team="NYY",
                home_start=True,
            ),
        ]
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
            patch(
                "k_machine.odds.service.find_cached_line_summary",
                side_effect=[
                    {"line": 6.5},
                    None,
                ],
            ),
            patch("k_machine.odds.service.lookup_actual_strikeouts", return_value=None),
        ):
            contexts = build_slate_line_contexts(starts=starts, matchups=matchups)

        refresh_mock.assert_not_called()
        self.assertEqual(contexts[line_matchup_key(matchups[0].game_date, "Max Fried", "SF", False)]["line_summary"], {"line": 6.5})
        self.assertIsNone(contexts[line_matchup_key(matchups[1].game_date, "Logan Webb", "NYY", True)]["line_summary"])

    def test_build_slate_line_contexts_can_skip_live_refresh(self) -> None:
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
            build_slate_line_contexts(starts=starts, matchups=[future_matchup], refresh_live=False)

        refresh_mock.assert_not_called()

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

    def test_compare_prediction_to_line_only_grades_win_when_prediction_and_actual_are_on_same_side(self) -> None:
        comparison = compare_prediction_to_line(
            predicted_strikeouts=7.2,
            line_summary={"line": 6.5, "bookmaker_count": 1, "line_min": 6.5, "line_max": 6.5},
            actual_strikeouts=8.0,
        )

        self.assertEqual(comparison["ats_outcome"], "win")

    def test_compare_prediction_to_line_grades_loss_when_prediction_and_actual_cross_opposite_sides(self) -> None:
        comparison = compare_prediction_to_line(
            predicted_strikeouts=7.2,
            line_summary={"line": 6.5, "bookmaker_count": 1, "line_min": 6.5, "line_max": 6.5},
            actual_strikeouts=5.0,
        )

        self.assertEqual(comparison["ats_outcome"], "loss")

    def test_compare_prediction_to_line_does_not_count_exact_line_prediction_as_win(self) -> None:
        comparison = compare_prediction_to_line(
            predicted_strikeouts=6.5,
            line_summary={"line": 6.5, "bookmaker_count": 1, "line_min": 6.5, "line_max": 6.5},
            actual_strikeouts=8.0,
        )

        self.assertEqual(comparison["predicted_side"], "push")
        self.assertEqual(comparison["actual_side"], "over")
        self.assertEqual(comparison["ats_outcome"], "push")

    def test_odds_get_with_retry_retries_on_429_then_succeeds(self) -> None:
        rate_limited_response = Mock()
        rate_limited_response.status_code = 429
        rate_limited_response.headers = {"Retry-After": "0"}
        rate_limited_error = requests.HTTPError("429")
        rate_limited_error.response = rate_limited_response
        rate_limited_error.request = Mock(url="https://example.com")
        rate_limited_response.raise_for_status.side_effect = rate_limited_error

        ok_response = Mock()
        ok_response.raise_for_status.return_value = None

        with (
            patch("k_machine.odds.service.requests.get", side_effect=[rate_limited_response, ok_response]) as get_mock,
            patch("k_machine.odds.service.time.sleep") as sleep_mock,
        ):
            response = _odds_get_with_retry(
                url="https://example.com",
                params={"apiKey": "test"},
                timeout=30,
                context="unit-test",
            )

        self.assertIs(response, ok_response)
        self.assertEqual(get_mock.call_count, 2)
        sleep_mock.assert_called_once()

    def test_filter_missing_cached_matchups_treats_accented_and_unaccented_as_same_matchup(self) -> None:
        matchup = MatchupRequest(
            game_date=pd.Timestamp("2026-03-26"),
            pitcher="Cristopher Sánchez",
            pitcher_team="PHI",
            opponent_team="ATL",
            home_start=True,
        )
        cached_quote = {
            "game_date": "2026-03-26",
            "pitcher": "Cristopher Sanchez",
            "pitcher_team": "PHI",
            "opponent_team": "ATL",
            "home_start": True,
            "line": 5.5,
            "source": "the_odds_api_live",
            "retrieved_at": "2026-03-26T13:00:00Z",
        }

        with (
            patch("k_machine.odds.service.load_selected_lines", return_value=[]),
            patch("k_machine.odds.service.load_line_cache", return_value=[cached_quote]),
        ):
            missing, cached = filter_missing_cached_matchups([matchup], source_prefix="the_odds_api_")

        self.assertEqual(len(missing), 0)
        self.assertEqual(len(cached), 1)

    def test_refresh_live_lines_does_not_refetch_exact_cached_matchup(self) -> None:
        matchup = MatchupRequest(
            game_date=pd.Timestamp("2026-03-26"),
            pitcher="Cristopher Sánchez",
            pitcher_team="PHI",
            opponent_team="ATL",
            home_start=True,
        )
        cached_quote = {
            "game_date": "2026-03-26",
            "pitcher": "Cristopher Sanchez",
            "pitcher_team": "PHI",
            "opponent_team": "ATL",
            "home_start": True,
            "line": 5.5,
            "source": "the_odds_api_live",
            "retrieved_at": "2026-03-26T13:00:00Z",
        }

        with (
            patch("k_machine.odds.service._odds_api_key", return_value="test"),
            patch("k_machine.odds.service.load_selected_lines", return_value=[]),
            patch("k_machine.odds.service.load_line_cache", return_value=[cached_quote]),
            patch("k_machine.odds.service._fetch_events_for_date") as fetch_events_mock,
        ):
            summary = refresh_live_lines_for_matchups([matchup], force_refresh=False)

        fetch_events_mock.assert_not_called()
        self.assertEqual(summary.api_requests_made, 0)
        self.assertEqual(summary.fetched_matchups, 0)
        self.assertEqual(summary.quotes_saved, 0)
        self.assertEqual(summary.skipped_cached_matchups, 1)

    def test_find_cached_line_summary_matches_accented_pitcher_to_unaccented_selected_line(self) -> None:
        selected_line = {
            "game_date": "2026-03-26",
            "pitcher": "Jose Soriano",
            "pitcher_key": "jose soriano",
            "pitcher_team": "LAA",
            "opponent_team": "HOU",
            "home_start": False,
            "line": 4.5,
            "bookmaker_count": 8,
            "line_min": 4.0,
            "line_max": 5.0,
            "bookmakers": [],
            "source": "the_odds_api_live",
            "retrieved_at": "2026-03-26T17:00:00Z",
        }

        with patch("k_machine.odds.service.load_selected_lines", return_value=[selected_line]):
            summary = find_cached_line_summary(
                game_date=pd.Timestamp("2026-03-26"),
                pitcher="José Soriano",
                opponent_team="HOU",
                home_start=False,
            )

        self.assertIsNotNone(summary)
        self.assertEqual(float(summary["line"]), 4.5)


if __name__ == "__main__":
    unittest.main()
