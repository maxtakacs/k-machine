from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from k_machine.odds.leaderboard import build_ats_leaderboard, build_model_detail, summarize_ats_line_database


class LeaderboardBookBreakdownTests(unittest.TestCase):
    def test_build_ats_leaderboard_prefers_archived_prediction_over_recompute(self) -> None:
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
            }
        ]
        archive_rows = [
            {
                "requested_at": "2025-09-28T12:00:00Z",
                "game_date": "2025-09-28",
                "pitcher": "Max Fried",
                "opponent_team": "SF",
                "home_start": False,
                "spec_name": "active",
                "predicted_strikeouts": 7.2,
                "line": 7.0,
                "line_available": True,
                "actual_strikeouts": 8.0,
                "lineup": {"status": "projected"},
            }
        ]

        with (
            patch("k_machine.odds.leaderboard.load_selected_lines", return_value=selected_lines),
            patch("k_machine.odds.leaderboard.load_line_history", return_value=[]),
            patch("k_machine.odds.leaderboard.predict_matchup") as predict_mock,
        ):
            result = build_ats_leaderboard(
                starts=starts,
                model_bundles={"active": (object(), {"model_type": "hist_gradient_boosting_poisson"})},
                spec_names=["active"],
                archive_rows=archive_rows,
            )

        predict_mock.assert_not_called()
        all_time_row = result["windows"][0]["rows"][0]
        self.assertEqual(all_time_row["wins"], 1)
        self.assertEqual(all_time_row["sample_size"], 1)

    def test_build_ats_leaderboard_only_recomputes_missing_archived_predictions(self) -> None:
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
            }
        ]
        archive_rows = [
            {
                "requested_at": "2025-09-28T12:00:00Z",
                "game_date": "2025-09-28",
                "pitcher": "Max Fried",
                "opponent_team": "SF",
                "home_start": False,
                "spec_name": "archived_spec",
                "predicted_strikeouts": 7.2,
                "line": 7.0,
                "line_available": True,
                "actual_strikeouts": 8.0,
                "lineup": {"status": "confirmed"},
            }
        ]

        with (
            patch("k_machine.odds.leaderboard.load_selected_lines", return_value=selected_lines),
            patch("k_machine.odds.leaderboard.load_line_history", return_value=[]),
            patch(
                "k_machine.odds.leaderboard.predict_matchup",
                return_value={"predicted_strikeouts": 7.4},
            ) as predict_mock,
        ):
            result = build_ats_leaderboard(
                starts=starts,
                model_bundles={
                    "archived_spec": (object(), {"model_type": "hist_gradient_boosting_poisson"}),
                    "missing_spec": (object(), {"model_type": "hist_gradient_boosting_poisson"}),
                },
                spec_names=["archived_spec", "missing_spec"],
                archive_rows=archive_rows,
            )

        predict_mock.assert_called_once()
        rows = {row["spec_name"]: row for row in result["windows"][0]["rows"]}
        self.assertEqual(rows["archived_spec"]["wins"], 1)
        self.assertEqual(rows["missing_spec"]["wins"], 1)

    def test_build_ats_leaderboard_recomputes_archived_rows_without_projected_or_confirmed_lineup(self) -> None:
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
            }
        ]
        archive_rows = [
            {
                "requested_at": "2025-09-28T12:00:00Z",
                "game_date": "2025-09-28",
                "pitcher": "Max Fried",
                "opponent_team": "SF",
                "home_start": False,
                "spec_name": "active",
                "predicted_strikeouts": 6.2,
                "line": 7.0,
                "line_available": True,
                "actual_strikeouts": 8.0,
                "lineup": {"status": "missing"},
            }
        ]

        with (
            patch("k_machine.odds.leaderboard.load_selected_lines", return_value=selected_lines),
            patch("k_machine.odds.leaderboard.load_line_history", return_value=[]),
            patch(
                "k_machine.odds.leaderboard.predict_matchup",
                return_value={"predicted_strikeouts": 7.2},
            ) as predict_mock,
        ):
            result = build_ats_leaderboard(
                starts=starts,
                model_bundles={"active": (object(), {"model_type": "hist_gradient_boosting_poisson"})},
                spec_names=["active"],
                archive_rows=archive_rows,
            )

        predict_mock.assert_called_once()
        all_time_row = result["windows"][0]["rows"][0]
        self.assertEqual(all_time_row["wins"], 1)

    def test_build_ats_leaderboard_reuses_historical_actual_archive_predictions(self) -> None:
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
            }
        ]
        archive_rows = [
            {
                "requested_at": "2025-09-28T12:00:00Z",
                "game_date": "2025-09-28",
                "pitcher": "Max Fried",
                "opponent_team": "SF",
                "home_start": False,
                "spec_name": "active",
                "predicted_strikeouts": 7.2,
                "line": 7.0,
                "line_available": True,
                "actual_strikeouts": 8.0,
                "lineup": {"status": "historical_actual", "used_lineup_features": True},
            }
        ]

        with (
            patch("k_machine.odds.leaderboard.load_selected_lines", return_value=selected_lines),
            patch("k_machine.odds.leaderboard.load_line_history", return_value=[]),
            patch("k_machine.odds.leaderboard.predict_matchup") as predict_mock,
        ):
            result = build_ats_leaderboard(
                starts=starts,
                model_bundles={"active": (object(), {"model_type": "hist_gradient_boosting_poisson"})},
                spec_names=["active"],
                archive_rows=archive_rows,
            )

        predict_mock.assert_not_called()
        all_time_row = result["windows"][0]["rows"][0]
        self.assertEqual(all_time_row["wins"], 1)

    def test_build_ats_leaderboard_reuses_prepared_matchup_inputs_for_shared_feature_sets(self) -> None:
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
            }
        ]
        prepared_inputs = {"feature_row": "prepared"}

        with (
            patch("k_machine.odds.leaderboard.load_selected_lines", return_value=selected_lines),
            patch("k_machine.odds.leaderboard.load_line_history", return_value=[]),
            patch(
                "k_machine.odds.leaderboard.prepare_matchup_prediction_inputs",
                return_value=prepared_inputs,
            ) as prepare_mock,
            patch(
                "k_machine.odds.leaderboard.predict_matchup",
                side_effect=[
                    {"predicted_strikeouts": 7.2},
                    {"predicted_strikeouts": 7.4},
                ],
            ) as predict_mock,
        ):
            result = build_ats_leaderboard(
                starts=starts,
                model_bundles={
                    "spec_a": (object(), {"model_type": "hist_gradient_boosting_poisson", "features": ["foo", "bar"]}),
                    "spec_b": (object(), {"model_type": "hist_gradient_boosting_poisson", "features": ["foo", "bar"]}),
                },
                spec_names=["spec_a", "spec_b"],
            )

        prepare_mock.assert_called_once()
        self.assertEqual(predict_mock.call_count, 2)
        for call in predict_mock.call_args_list:
            self.assertIs(call.kwargs["prepared_inputs"], prepared_inputs)
        rows = {row["spec_name"]: row for row in result["windows"][0]["rows"]}
        self.assertEqual(rows["spec_a"]["wins"], 1)
        self.assertEqual(rows["spec_b"]["wins"], 1)

    def test_build_ats_leaderboard_skips_missing_predictions_when_recompute_disabled(self) -> None:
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
            }
        ]

        with (
            patch("k_machine.odds.leaderboard.load_selected_lines", return_value=selected_lines),
            patch("k_machine.odds.leaderboard.load_line_history", return_value=[]),
            patch("k_machine.odds.leaderboard.predict_matchup") as predict_mock,
        ):
            result = build_ats_leaderboard(
                starts=starts,
                model_bundles={"active": (object(), {"model_type": "hist_gradient_boosting_poisson"})},
                spec_names=["active"],
                archive_rows=[],
                recompute_missing_predictions=False,
            )

        predict_mock.assert_not_called()
        all_time_row = result["windows"][0]["rows"][0]
        self.assertEqual(all_time_row["sample_size"], 0)
        self.assertEqual(all_time_row["prediction_errors"], 1)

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

    def test_build_ats_leaderboard_filters_to_selected_bookmaker(self) -> None:
        starts = pd.DataFrame(
            [
                {
                    "player_name": "Max Fried",
                    "batting_team": "SF",
                    "home_start": False,
                    "game_date": pd.Timestamp("2025-09-28"),
                    "strikeouts": 8,
                },
                {
                    "player_name": "Chris Sale",
                    "batting_team": "NYM",
                    "home_start": True,
                    "game_date": pd.Timestamp("2025-09-29"),
                    "strikeouts": 6,
                },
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
            },
            {
                "game_date": "2025-09-29",
                "pitcher": "Chris Sale",
                "opponent_team": "NYM",
                "home_start": True,
                "line": 6.0,
                "bookmakers": [
                    {"key": "fanduel", "title": "FanDuel", "line": 6.0, "over_price": -110, "under_price": -110},
                ],
            },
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
                bookmaker_filter="draftkings",
            )

        self.assertEqual(result["line_database"]["selected_lines"], 1)
        all_time_row = result["windows"][0]["rows"][0]
        self.assertEqual(all_time_row["sample_size"], 1)
        self.assertEqual(all_time_row["wins"], 1)
        self.assertEqual(len(all_time_row["book_rows"]), 1)
        self.assertEqual(all_time_row["book_rows"][0]["bookmaker_key"], "draftkings")

    def test_build_ats_leaderboard_builds_consensus_windows_for_selected_specs(self) -> None:
        starts = pd.DataFrame(
            [
                {
                    "player_name": "Max Fried",
                    "batting_team": "SF",
                    "home_start": False,
                    "game_date": pd.Timestamp("2025-09-28"),
                    "strikeouts": 8,
                },
                {
                    "player_name": "Chris Sale",
                    "batting_team": "NYM",
                    "home_start": True,
                    "game_date": pd.Timestamp("2025-09-29"),
                    "strikeouts": 4,
                },
            ]
        )
        selected_lines = [
            {
                "game_date": "2025-09-28",
                "pitcher": "Max Fried",
                "opponent_team": "SF",
                "home_start": False,
                "line": 6.5,
                "bookmakers": [],
            },
            {
                "game_date": "2025-09-29",
                "pitcher": "Chris Sale",
                "opponent_team": "NYM",
                "home_start": True,
                "line": 5.5,
                "bookmakers": [],
            },
        ]

        def fake_predict_matchup(*, pitcher: str, model: object, **_: object) -> dict[str, float]:
            predictions = {
                ("spec_a", "Max Fried"): 7.4,
                ("spec_b", "Max Fried"): 6.9,
                ("spec_a", "Chris Sale"): 4.2,
                ("spec_b", "Chris Sale"): 4.8,
            }
            return {"predicted_strikeouts": predictions[(str(model), pitcher)]}

        with (
            patch("k_machine.odds.leaderboard.load_selected_lines", return_value=selected_lines),
            patch("k_machine.odds.leaderboard.load_line_history", return_value=[]),
            patch("k_machine.odds.leaderboard.predict_matchup", side_effect=fake_predict_matchup),
        ):
            result = build_ats_leaderboard(
                starts=starts,
                model_bundles={
                    "spec_a": ("spec_a", {"model_type": "hist_gradient_boosting_poisson"}),
                    "spec_b": ("spec_b", {"model_type": "hist_gradient_boosting_poisson"}),
                },
                spec_names=["spec_a", "spec_b"],
                consensus_spec_names=["spec_a", "spec_b"],
            )

        summary = result["consensus"]["windows"][0]["summary"]
        self.assertEqual(result["consensus"]["selected_specs"], ["spec_a", "spec_b"])
        self.assertEqual(summary["sample_size"], 2)
        self.assertEqual(summary["wins"], 2)
        self.assertEqual(summary["losses"], 0)
        self.assertEqual(summary["over_count"], 1)
        self.assertEqual(summary["under_count"], 1)
        self.assertEqual(summary["thresholds"][0]["label"], "0.1+")
        self.assertEqual(summary["thresholds"][2]["label"], "1+")
        self.assertEqual(summary["thresholds"][2]["eligible"], 0)

    def test_build_ats_leaderboard_excludes_disagreement_from_consensus_windows(self) -> None:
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
                "line": 6.5,
                "bookmakers": [],
            }
        ]

        def fake_predict_matchup(*, model: object, **_: object) -> dict[str, float]:
            return {"predicted_strikeouts": 7.2 if str(model) == "spec_a" else 5.9}

        with (
            patch("k_machine.odds.leaderboard.load_selected_lines", return_value=selected_lines),
            patch("k_machine.odds.leaderboard.load_line_history", return_value=[]),
            patch("k_machine.odds.leaderboard.predict_matchup", side_effect=fake_predict_matchup),
        ):
            result = build_ats_leaderboard(
                starts=starts,
                model_bundles={
                    "spec_a": ("spec_a", {"model_type": "hist_gradient_boosting_poisson"}),
                    "spec_b": ("spec_b", {"model_type": "hist_gradient_boosting_poisson"}),
                },
                spec_names=["spec_a", "spec_b"],
                consensus_spec_names=["spec_a", "spec_b"],
            )

        summary = result["consensus"]["windows"][0]["summary"]
        self.assertEqual(summary["sample_size"], 0)
        self.assertEqual(summary["win_rate"], None)

    def test_build_ats_leaderboard_includes_saved_consensus_group_rows(self) -> None:
        starts = pd.DataFrame(
            [
                {
                    "player_name": "Max Fried",
                    "batting_team": "SF",
                    "home_start": False,
                    "game_date": pd.Timestamp("2025-09-28"),
                    "strikeouts": 8,
                },
                {
                    "player_name": "Chris Sale",
                    "batting_team": "NYM",
                    "home_start": True,
                    "game_date": pd.Timestamp("2025-09-29"),
                    "strikeouts": 4,
                },
            ]
        )
        selected_lines = [
            {
                "game_date": "2025-09-28",
                "pitcher": "Max Fried",
                "opponent_team": "SF",
                "home_start": False,
                "line": 6.5,
                "bookmakers": [],
            },
            {
                "game_date": "2025-09-29",
                "pitcher": "Chris Sale",
                "opponent_team": "NYM",
                "home_start": True,
                "line": 5.5,
                "bookmakers": [],
            },
        ]

        def fake_predict_matchup(*, pitcher: str, model: object, **_: object) -> dict[str, float]:
            predictions = {
                ("spec_a", "Max Fried"): 7.4,
                ("spec_b", "Max Fried"): 6.9,
                ("spec_a", "Chris Sale"): 4.2,
                ("spec_b", "Chris Sale"): 4.8,
            }
            return {"predicted_strikeouts": predictions[(str(model), pitcher)]}

        with (
            patch("k_machine.odds.leaderboard.load_selected_lines", return_value=selected_lines),
            patch("k_machine.odds.leaderboard.load_line_history", return_value=[]),
            patch("k_machine.odds.leaderboard.predict_matchup", side_effect=fake_predict_matchup),
        ):
            result = build_ats_leaderboard(
                starts=starts,
                model_bundles={
                    "spec_a": ("spec_a", {"model_type": "hist_gradient_boosting_poisson"}),
                    "spec_b": ("spec_b", {"model_type": "hist_gradient_boosting_poisson"}),
                },
                spec_names=["spec_a", "spec_b"],
                saved_consensus_groups=[
                    {"id": "group_1", "name": "Two Model Overlap", "spec_names": ["spec_a", "spec_b"]}
                ],
            )

        saved_row = result["saved_consensuses"]["windows"][0]["rows"][0]
        self.assertEqual(saved_row["group_id"], "group_1")
        self.assertEqual(saved_row["name"], "Two Model Overlap")
        self.assertEqual(saved_row["wins"], 2)
        self.assertEqual(saved_row["sample_size"], 2)
        self.assertEqual(saved_row["thresholds"][1]["label"], "0.5+")

    def test_build_ats_leaderboard_yesterday_window_uses_previous_day_results(self) -> None:
        starts = pd.DataFrame(
            [
                {
                    "player_name": "Max Fried",
                    "batting_team": "SF",
                    "home_start": False,
                    "game_date": pd.Timestamp("2026-03-30"),
                    "strikeouts": 8,
                }
            ]
        )
        selected_lines = [
            {
                "game_date": "2026-03-30",
                "pitcher": "Max Fried",
                "opponent_team": "SF",
                "home_start": False,
                "line": 7.0,
                "bookmakers": [],
            }
        ]

        with (
            patch("k_machine.odds.leaderboard.load_selected_lines", return_value=selected_lines),
            patch("k_machine.odds.leaderboard.load_line_history", return_value=[]),
            patch("k_machine.odds.leaderboard.predict_matchup", return_value={"predicted_strikeouts": 7.4}),
            patch("k_machine.odds.leaderboard.pd.Timestamp.today", return_value=pd.Timestamp("2026-03-31")),
        ):
            result = build_ats_leaderboard(
                starts=starts,
                model_bundles={"active": (object(), {"model_type": "hist_gradient_boosting_poisson"})},
                spec_names=["active"],
            )

        yesterday_window = result["windows"][-1]
        self.assertEqual(yesterday_window["key"], "yesterday")
        self.assertEqual(yesterday_window["label"], "Yesterday's Results")
        self.assertEqual(yesterday_window["rows"][0]["sample_size"], 1)
        self.assertEqual(yesterday_window["rows"][0]["wins"], 1)

    def test_build_model_detail_ranks_pitchers_for_single_spec(self) -> None:
        starts = pd.DataFrame(
            [
                {"player_name": "Ace One", "batting_team": "BOS", "home_start": False, "game_date": pd.Timestamp("2025-09-20"), "strikeouts": 8},
                {"player_name": "Ace One", "batting_team": "BOS", "home_start": False, "game_date": pd.Timestamp("2025-09-21"), "strikeouts": 7},
                {"player_name": "Ace One", "batting_team": "BOS", "home_start": False, "game_date": pd.Timestamp("2025-09-22"), "strikeouts": 9},
                {"player_name": "Wild Two", "batting_team": "NYY", "home_start": True, "game_date": pd.Timestamp("2025-09-20"), "strikeouts": 3},
                {"player_name": "Wild Two", "batting_team": "NYY", "home_start": True, "game_date": pd.Timestamp("2025-09-21"), "strikeouts": 4},
                {"player_name": "Wild Two", "batting_team": "NYY", "home_start": True, "game_date": pd.Timestamp("2025-09-22"), "strikeouts": 2},
            ]
        )
        selected_lines = [
            {"game_date": "2025-09-20", "pitcher": "Ace One", "opponent_team": "BOS", "home_start": False, "line": 6.5, "bookmakers": []},
            {"game_date": "2025-09-21", "pitcher": "Ace One", "opponent_team": "BOS", "home_start": False, "line": 6.5, "bookmakers": []},
            {"game_date": "2025-09-22", "pitcher": "Ace One", "opponent_team": "BOS", "home_start": False, "line": 7.5, "bookmakers": []},
            {"game_date": "2025-09-20", "pitcher": "Wild Two", "opponent_team": "NYY", "home_start": True, "line": 4.5, "bookmakers": []},
            {"game_date": "2025-09-21", "pitcher": "Wild Two", "opponent_team": "NYY", "home_start": True, "line": 4.5, "bookmakers": []},
            {"game_date": "2025-09-22", "pitcher": "Wild Two", "opponent_team": "NYY", "home_start": True, "line": 3.5, "bookmakers": []},
        ]

        def fake_predict_matchup(*, pitcher: str, game_date: pd.Timestamp | None = None, matchup_date: pd.Timestamp | None = None, **_: object) -> dict[str, float]:
            target_date = pd.to_datetime(matchup_date or game_date).strftime("%Y-%m-%d")
            predictions = {
                ("Ace One", "2025-09-20"): 7.6,
                ("Ace One", "2025-09-21"): 7.1,
                ("Ace One", "2025-09-22"): 8.0,
                ("Wild Two", "2025-09-20"): 5.2,
                ("Wild Two", "2025-09-21"): 5.0,
                ("Wild Two", "2025-09-22"): 4.4,
            }
            return {"predicted_strikeouts": predictions[(pitcher, target_date)]}

        with (
            patch("k_machine.odds.leaderboard.load_selected_lines", return_value=selected_lines),
            patch("k_machine.odds.leaderboard.load_line_history", return_value=[]),
            patch("k_machine.odds.leaderboard.predict_matchup", side_effect=fake_predict_matchup),
        ):
            result = build_model_detail(
                starts=starts,
                model_bundles={"active": (object(), {"model_type": "hist_gradient_boosting_poisson"})},
                target_kind="spec",
                target_name="active",
                target_spec_names=["active"],
                requested_spec_names=["active"],
                recompute_missing_predictions=True,
            )

        self.assertEqual(result["kind"], "spec")
        self.assertEqual(result["pitcher_side_accuracy"]["most_accurate"][0]["pitcher"], "Ace One")
        self.assertEqual(result["pitcher_side_accuracy"]["least_accurate"][0]["pitcher"], "Wild Two")
        self.assertEqual(result["pitcher_proximity"]["most_accurate"][0]["pitcher"], "Ace One")
        self.assertEqual(result["pitcher_proximity"]["least_accurate"][0]["pitcher"], "Wild Two")

    def test_build_model_detail_uses_average_consensus_edge_for_buckets(self) -> None:
        starts = pd.DataFrame(
            [
                {"player_name": "Max Fried", "batting_team": "SF", "home_start": False, "game_date": pd.Timestamp("2025-09-28"), "strikeouts": 8},
            ]
        )
        selected_lines = [
            {
                "game_date": "2025-09-28",
                "pitcher": "Max Fried",
                "opponent_team": "SF",
                "home_start": False,
                "line": 6.5,
                "bookmakers": [],
            }
        ]

        def fake_predict_matchup(*, pitcher: str, model: object, **_: object) -> dict[str, float]:
            predictions = {
                ("spec_a", "Max Fried"): 7.1,
                ("spec_b", "Max Fried"): 8.7,
            }
            return {"predicted_strikeouts": predictions[(str(model), pitcher)]}

        with (
            patch("k_machine.odds.leaderboard.load_selected_lines", return_value=selected_lines),
            patch("k_machine.odds.leaderboard.load_line_history", return_value=[]),
            patch("k_machine.odds.leaderboard.predict_matchup", side_effect=fake_predict_matchup),
        ):
            result = build_model_detail(
                starts=starts,
                model_bundles={
                    "spec_a": ("spec_a", {"model_type": "hist_gradient_boosting_poisson"}),
                    "spec_b": ("spec_b", {"model_type": "hist_gradient_boosting_poisson"}),
                },
                target_kind="consensus",
                target_name="Pair",
                target_spec_names=["spec_a", "spec_b"],
                requested_spec_names=["spec_a", "spec_b"],
                target_group_id="group_1",
                recompute_missing_predictions=True,
            )

        summary = result["windows"][0]["summary"]
        self.assertEqual(summary["buckets"]["1.01-2.00"]["eligible"], 1)
        self.assertEqual(summary["buckets"]["0.51-1.00"]["eligible"], 0)


if __name__ == "__main__":
    unittest.main()
