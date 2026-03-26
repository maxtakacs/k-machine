from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from k_machine.runtime.sync import RuntimeSyncResult
from k_machine.ui.app import AppState, create_app


class LeaderboardRuntimeRefreshTests(unittest.TestCase):
    def test_leaderboard_refreshes_runtime_before_grading(self) -> None:
        stale_starts = pd.DataFrame(
            [
                {
                    "player_name": "Old Pitcher",
                    "batting_team": "OLD",
                    "home_start": False,
                    "game_date": pd.Timestamp("2026-03-24"),
                    "strikeouts": 1,
                }
            ]
        )
        fresh_starts = pd.DataFrame(
            [
                {
                    "player_name": "Fresh Pitcher",
                    "batting_team": "NYY",
                    "home_start": True,
                    "game_date": pd.Timestamp("2026-03-25"),
                    "strikeouts": 7,
                }
            ]
        )
        app_state = AppState(
            starts=stale_starts,
            active_model=object(),
            active_metadata={"model_type": "hist_gradient_boosting_poisson"},
            active_spec_name="active",
            pitchers=["Old Pitcher"],
            teams=["OLD"],
            source_max_date=pd.Timestamp("2026-03-24"),
            feature_catalog={},
            sync_message="stale",
        )
        sync_result = RuntimeSyncResult(
            starts=fresh_starts,
            models={"active": (object(), {"model_type": "hist_gradient_boosting_poisson"})},
            corpus_updated=False,
            model_updates={"active": False},
            message="fresh",
        )

        with (
            patch("k_machine.ui.app.load_app_state", return_value=app_state),
            patch(
                "k_machine.ui.app.load_spec",
                return_value={
                    "name": "active",
                    "model_type": "hist_gradient_boosting_poisson",
                    "features": [],
                    "training_window": "all_available",
                    "model_params": {},
                    "decay_constant_days": 90.0,
                    "notes": None,
                    "rationale": None,
                    "tags": [],
                },
            ),
            patch(
                "k_machine.ui.app.list_saved_specs",
                return_value=[
                    {"name": "active", "has_trained_model": True, "model_type": "hist_gradient_boosting_poisson"}
                ],
            ),
            patch("k_machine.ui.app.load_prediction_archive", return_value=[]),
            patch("k_machine.ui.app.load_line_pull_automation_settings", return_value={"enabled": False}),
            patch("k_machine.ui.app.launch_agent_installed", return_value=False),
            patch("k_machine.ui.app.load_automation_run_log", return_value=[]),
            patch("k_machine.ui.app.effective_odds_api_key_present", return_value=False),
            patch("k_machine.ui.app.odds_api_key", return_value=None),
            patch("k_machine.ui.app.effective_odds_api_key", return_value=None),
            patch("k_machine.ui.app.ensure_runtime_current", return_value=sync_result) as sync_mock,
            patch(
                "k_machine.ui.app.build_ats_leaderboard",
                return_value={"generated_at": "now", "line_database": {}, "bucket_labels": [], "windows": []},
            ) as leaderboard_mock,
            patch("k_machine.ui.app.render_template", return_value="ok"),
        ):
            app = create_app()
            response = app.test_client().get("/leaderboard")

        self.assertEqual(response.status_code, 200)
        sync_mock.assert_called_once_with(requested_spec_names=["active"])
        self.assertIs(leaderboard_mock.call_args.kwargs["starts"], fresh_starts)
        self.assertEqual(app_state.source_max_date, pd.Timestamp("2026-03-25"))
        self.assertEqual(app_state.sync_message, "fresh")


if __name__ == "__main__":
    unittest.main()
