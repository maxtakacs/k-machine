from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from k_machine.archive.service import backfill_prediction_archive_rows_for_lines


class ArchiveBackfillTests(unittest.TestCase):
    def test_backfill_prediction_archive_rows_uses_pregame_cutoff(self) -> None:
        starts = pd.DataFrame(
            [
                {
                    "player_name": "Max Fried",
                    "batting_team": "SF",
                    "pitcher_team": "ATL",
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
        prepared_inputs = {
            "resolved_pitcher": "Max Fried",
            "resolved_pitcher_team": "ATL",
            "resolved_matchup_date": pd.Timestamp("2025-09-28"),
            "feature_row": pd.DataFrame([{"foo": 1.0}]),
            "lineup_context": None,
            "lineup_values": {},
            "weather_context": None,
            "weather_values": {},
        }
        prediction = {
            "pitcher": "Max Fried",
            "pitcher_team": "ATL",
            "opponent_team": "SF",
            "predicted_strikeouts": 7.4,
            "feature_row": {"foo": 1.0},
            "lineup": {"status": "projected", "source": "historical", "message": "ok"},
            "model_metrics": {},
        }

        with (
            patch(
                "k_machine.archive.service.prepare_matchup_prediction_inputs",
                return_value=prepared_inputs,
            ) as prepare_mock,
            patch(
                "k_machine.archive.service.predict_matchup",
                return_value=prediction,
            ) as predict_mock,
        ):
            rows, counts = backfill_prediction_archive_rows_for_lines(
                starts=starts,
                model_bundles={"active": (object(), {"model_type": "hist_gradient_boosting_poisson"})},
                spec_names=["active"],
                selected_lines=selected_lines,
                rows=[],
            )

        self.assertEqual(counts["created_rows"], 1)
        self.assertEqual(len(rows), 1)
        expected_cutoff = pd.Timestamp("2025-09-27")
        self.assertEqual(prepare_mock.call_args.kwargs["cutoff_date"], expected_cutoff)
        self.assertEqual(predict_mock.call_args.kwargs["cutoff_date"], expected_cutoff)
        self.assertEqual(rows[0]["cutoff_date"], "2025-09-27")
        self.assertEqual(rows[0]["prediction_kind"], "leaderboard_backfill")
        self.assertEqual(rows[0]["lineup"]["status"], "projected")

    def test_backfill_prediction_archive_rows_skips_existing_projected_archive_row(self) -> None:
        starts = pd.DataFrame(
            [
                {
                    "player_name": "Max Fried",
                    "batting_team": "SF",
                    "pitcher_team": "ATL",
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
        existing_rows = [
            {
                "requested_at": "2025-09-28T12:00:00Z",
                "matchup_id": "2025-09-28|max fried|SF|0",
                "game_date": "2025-09-28",
                "pitcher": "Max Fried",
                "opponent_team": "SF",
                "home_start": False,
                "spec_name": "active",
                "predicted_strikeouts": 7.2,
                "lineup": {"status": "projected"},
            }
        ]

        with patch("k_machine.archive.service.predict_matchup") as predict_mock:
            rows, counts = backfill_prediction_archive_rows_for_lines(
                starts=starts,
                model_bundles={"active": (object(), {"model_type": "hist_gradient_boosting_poisson"})},
                spec_names=["active"],
                selected_lines=selected_lines,
                rows=existing_rows,
            )

        predict_mock.assert_not_called()
        self.assertEqual(rows, [])
        self.assertEqual(counts["reused_rows"], 1)

    def test_backfill_prediction_archive_rows_reuses_historical_actual_archive_row(self) -> None:
        starts = pd.DataFrame(
            [
                {
                    "player_name": "Max Fried",
                    "batting_team": "SF",
                    "pitcher_team": "ATL",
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
        existing_rows = [
            {
                "requested_at": "2025-09-28T12:00:00Z",
                "matchup_id": "2025-09-28|max fried|SF|0",
                "game_date": "2025-09-28",
                "pitcher": "Max Fried",
                "opponent_team": "SF",
                "home_start": False,
                "spec_name": "active",
                "predicted_strikeouts": 7.2,
                "lineup": {"status": "historical_actual", "used_lineup_features": True},
            }
        ]

        with patch("k_machine.archive.service.predict_matchup") as predict_mock:
            rows, counts = backfill_prediction_archive_rows_for_lines(
                starts=starts,
                model_bundles={"active": (object(), {"model_type": "hist_gradient_boosting_poisson"})},
                spec_names=["active"],
                selected_lines=selected_lines,
                rows=existing_rows,
            )

        predict_mock.assert_not_called()
        self.assertEqual(rows, [])
        self.assertEqual(counts["reused_rows"], 1)


if __name__ == "__main__":
    unittest.main()
