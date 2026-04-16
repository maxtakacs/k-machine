from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from k_machine.runtime.sync import RuntimeSyncResult
from k_machine.ui.app import AppState, create_app


class LeaderboardRuntimeRefreshTests(unittest.TestCase):
    def test_leaderboard_grades_all_trained_specs_on_initial_load(self) -> None:
        app_state = AppState(
            starts=pd.DataFrame(
                [
                    {
                        "player_name": "Fresh Pitcher",
                        "batting_team": "NYY",
                        "home_start": True,
                        "game_date": pd.Timestamp("2026-03-25"),
                        "strikeouts": 7,
                    }
                ]
            ),
            active_model=object(),
            active_metadata={"model_type": "hist_gradient_boosting_poisson"},
            active_spec_name="active",
            pitchers=["Fresh Pitcher"],
            teams=["NYY"],
            source_max_date=pd.Timestamp("2026-03-25"),
            feature_catalog={},
            sync_message="fresh",
        )
        trained_specs = [
            {"name": "active", "has_trained_model": True, "model_type": "hist_gradient_boosting_poisson"},
            *[
                {
                    "name": f"spec-{index}",
                    "has_trained_model": True,
                    "model_type": "hist_gradient_boosting_poisson",
                }
                for index in range(1, 10)
            ],
        ]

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
            patch("k_machine.ui.app.list_saved_specs", return_value=trained_specs),
            patch("k_machine.ui.app.load_prediction_archive", return_value=[]),
            patch("k_machine.ui.app.load_saved_consensus_groups", return_value=[]),
            patch("k_machine.ui.app.load_line_pull_automation_settings", return_value={"enabled": False}),
            patch("k_machine.ui.app.launch_agent_installed", return_value=False),
            patch("k_machine.ui.app.load_automation_run_log", return_value=[]),
            patch("k_machine.ui.app.effective_odds_api_key_present", return_value=False),
            patch("k_machine.ui.app.odds_api_key", return_value=None),
            patch("k_machine.ui.app.effective_odds_api_key", return_value=None),
            patch(
                "k_machine.ui.app.build_ats_leaderboard",
                return_value={
                    "generated_at": "now",
                    "line_database": {},
                    "bucket_labels": [],
                    "consensus": {"selected_specs": [], "windows": []},
                    "saved_consensuses": {"windows": []},
                    "windows": [],
                },
            ) as leaderboard_mock,
            patch("k_machine.ui.app.render_template", return_value="ok") as render_mock,
        ):
            app = create_app()
            response = app.test_client().get("/leaderboard")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            leaderboard_mock.call_args.kwargs["spec_names"],
            ["active", "spec-1", "spec-2", "spec-3", "spec-4", "spec-5", "spec-6", "spec-7", "spec-8", "spec-9"],
        )
        self.assertFalse(leaderboard_mock.call_args.kwargs["recompute_missing_predictions"])
        self.assertEqual(
            render_mock.call_args.kwargs["leaderboard_omitted_spec_names"],
            [],
        )

    def test_leaderboard_includes_selected_consensus_specs_in_builder(self) -> None:
        app_state = AppState(
            starts=pd.DataFrame(
                [
                    {
                        "player_name": "Fresh Pitcher",
                        "batting_team": "NYY",
                        "home_start": True,
                        "game_date": pd.Timestamp("2026-03-25"),
                        "strikeouts": 7,
                    }
                ]
            ),
            active_model=object(),
            active_metadata={"model_type": "hist_gradient_boosting_poisson"},
            active_spec_name="active",
            pitchers=["Fresh Pitcher"],
            teams=["NYY"],
            source_max_date=pd.Timestamp("2026-03-25"),
            feature_catalog={},
            sync_message="fresh",
        )
        trained_specs = [
            {"name": "active", "has_trained_model": True, "model_type": "hist_gradient_boosting_poisson"},
            *[
                {
                    "name": f"spec-{index}",
                    "has_trained_model": True,
                    "model_type": "hist_gradient_boosting_poisson",
                }
                for index in range(1, 10)
            ],
        ]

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
            patch("k_machine.ui.app.list_saved_specs", return_value=trained_specs),
            patch("k_machine.ui.app.load_prediction_archive", return_value=[]),
            patch("k_machine.ui.app.load_saved_consensus_groups", return_value=[]),
            patch("k_machine.ui.app.load_line_pull_automation_settings", return_value={"enabled": False}),
            patch("k_machine.ui.app.launch_agent_installed", return_value=False),
            patch("k_machine.ui.app.load_automation_run_log", return_value=[]),
            patch("k_machine.ui.app.effective_odds_api_key_present", return_value=False),
            patch("k_machine.ui.app.odds_api_key", return_value=None),
            patch("k_machine.ui.app.effective_odds_api_key", return_value=None),
            patch(
                "k_machine.ui.app.build_ats_leaderboard",
                return_value={
                    "generated_at": "now",
                    "line_database": {},
                    "bucket_labels": [],
                    "consensus": {"selected_specs": ["spec-8", "spec-9"], "windows": []},
                    "saved_consensuses": {"windows": []},
                    "windows": [],
                },
            ) as leaderboard_mock,
            patch("k_machine.ui.app.render_template", return_value="ok"),
        ):
            app = create_app()
            client = app.test_client()
            with client.session_transaction() as flask_session:
                flask_session["leaderboard_consensus_spec_names"] = ["spec-8", "spec-9"]
            response = client.get("/leaderboard")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            leaderboard_mock.call_args.kwargs["spec_names"],
            ["active", "spec-1", "spec-2", "spec-3", "spec-4", "spec-5", "spec-6", "spec-7", "spec-8", "spec-9"],
        )
        self.assertEqual(
            leaderboard_mock.call_args.kwargs["consensus_spec_names"],
            ["spec-8", "spec-9"],
        )

    def test_leaderboard_includes_h2o_specs_automatically(self) -> None:
        app_state = AppState(
            starts=pd.DataFrame(
                [
                    {
                        "player_name": "Fresh Pitcher",
                        "batting_team": "NYY",
                        "home_start": True,
                        "game_date": pd.Timestamp("2026-03-25"),
                        "strikeouts": 7,
                    }
                ]
            ),
            active_model=object(),
            active_metadata={"model_type": "hist_gradient_boosting_poisson"},
            active_spec_name="active",
            pitchers=["Fresh Pitcher"],
            teams=["NYY"],
            source_max_date=pd.Timestamp("2026-03-25"),
            feature_catalog={},
            sync_message="fresh",
        )
        trained_specs = [
            {"name": "active", "has_trained_model": True, "model_type": "hist_gradient_boosting_poisson"},
            {"name": "opening-day", "has_trained_model": True, "model_type": "hist_gradient_boosting_poisson"},
            {"name": "h2o-automl", "has_trained_model": True, "model_type": "h2o_automl"},
            *[
                {
                    "name": f"spec-{index}",
                    "has_trained_model": True,
                    "model_type": "hist_gradient_boosting_poisson",
                }
                for index in range(1, 8)
            ],
        ]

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
            patch("k_machine.ui.app.list_saved_specs", return_value=trained_specs),
            patch("k_machine.ui.app.load_prediction_archive", return_value=[]),
            patch("k_machine.ui.app.load_saved_consensus_groups", return_value=[]),
            patch("k_machine.ui.app.load_line_pull_automation_settings", return_value={"enabled": False}),
            patch("k_machine.ui.app.launch_agent_installed", return_value=False),
            patch("k_machine.ui.app.load_automation_run_log", return_value=[]),
            patch("k_machine.ui.app.effective_odds_api_key_present", return_value=False),
            patch("k_machine.ui.app.odds_api_key", return_value=None),
            patch("k_machine.ui.app.effective_odds_api_key", return_value=None),
            patch(
                "k_machine.ui.app.build_ats_leaderboard",
                return_value={
                    "generated_at": "now",
                    "line_database": {},
                    "bucket_labels": [],
                    "consensus": {"selected_specs": [], "windows": []},
                    "saved_consensuses": {"windows": []},
                    "windows": [],
                },
            ) as leaderboard_mock,
            patch("k_machine.ui.app.render_template", return_value="ok") as render_mock,
        ):
            app = create_app()
            response = app.test_client().get("/leaderboard")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            leaderboard_mock.call_args.kwargs["spec_names"],
            ["active", "opening-day", "h2o-automl", "spec-1", "spec-2", "spec-3", "spec-4", "spec-5", "spec-6", "spec-7"],
        )
        self.assertEqual(
            render_mock.call_args.kwargs["leaderboard_omitted_spec_names"],
            [],
        )

    def test_leaderboard_passes_selected_consensus_specs_to_builder_from_session(self) -> None:
        app_state = AppState(
            starts=pd.DataFrame(
                [
                    {
                        "player_name": "Fresh Pitcher",
                        "batting_team": "NYY",
                        "home_start": True,
                        "game_date": pd.Timestamp("2026-03-25"),
                        "strikeouts": 7,
                    }
                ]
            ),
            active_model=object(),
            active_metadata={"model_type": "hist_gradient_boosting_poisson"},
            active_spec_name="active",
            pitchers=["Fresh Pitcher"],
            teams=["NYY"],
            source_max_date=pd.Timestamp("2026-03-25"),
            feature_catalog={},
            sync_message="fresh",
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
                    {"name": "active", "has_trained_model": True, "model_type": "hist_gradient_boosting_poisson"},
                    {"name": "challenger", "has_trained_model": True, "model_type": "hist_gradient_boosting_poisson"},
                ],
            ),
            patch("k_machine.ui.app.load_prediction_archive", return_value=[]),
            patch("k_machine.ui.app.load_line_pull_automation_settings", return_value={"enabled": False}),
            patch("k_machine.ui.app.launch_agent_installed", return_value=False),
            patch("k_machine.ui.app.load_automation_run_log", return_value=[]),
            patch("k_machine.ui.app.effective_odds_api_key_present", return_value=False),
            patch("k_machine.ui.app.odds_api_key", return_value=None),
            patch("k_machine.ui.app.effective_odds_api_key", return_value=None),
            patch(
                "k_machine.ui.app.ensure_runtime_current",
                return_value=RuntimeSyncResult(
                    starts=app_state.starts,
                    models={"active": (app_state.active_model, app_state.active_metadata)},
                    corpus_updated=False,
                    model_updates={"active": False},
                    model_fallbacks={"active": False},
                    message="fresh",
                ),
            ),
            patch(
                "k_machine.ui.app.build_ats_leaderboard",
                return_value={
                    "generated_at": "now",
                    "line_database": {},
                    "bucket_labels": [],
                    "consensus": {"selected_specs": ["active", "challenger"], "windows": []},
                    "saved_consensuses": {"windows": []},
                    "windows": [],
                },
            ) as leaderboard_mock,
            patch("k_machine.ui.app.render_template", return_value="ok"),
        ):
            app = create_app()
            client = app.test_client()
            select_response = client.post(
                "/leaderboard/consensus/select",
                data={"consensus_spec": ["active", "challenger"]},
            )
            response = client.get("/leaderboard")

        self.assertEqual(select_response.status_code, 302)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            leaderboard_mock.call_args.kwargs["consensus_spec_names"],
            ["active", "challenger"],
        )

    def test_leaderboard_uses_current_app_state_without_forcing_runtime_refresh(self) -> None:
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
            model_fallbacks={"active": False},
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
                "k_machine.ui.app.backfill_prediction_archive_rows_for_lines",
                return_value=([], {"created_rows": 0, "eligible_matchups": 0, "reused_rows": 0, "prediction_errors": 0}),
            ),
            patch("k_machine.ui.app.settle_prediction_archive_rows", return_value=[]),
            patch(
                "k_machine.ui.app.build_ats_leaderboard",
                return_value={
                    "generated_at": "now",
                    "line_database": {},
                    "bucket_labels": [],
                    "consensus": {"selected_specs": [], "windows": []},
                    "saved_consensuses": {"windows": []},
                    "windows": [],
                },
            ) as leaderboard_mock,
            patch("k_machine.ui.app.render_template", return_value="ok"),
        ):
            app = create_app()
            response = app.test_client().get("/leaderboard")

        self.assertEqual(response.status_code, 200)
        sync_mock.assert_not_called()
        self.assertIs(leaderboard_mock.call_args.kwargs["starts"], stale_starts)
        self.assertEqual(app_state.source_max_date, pd.Timestamp("2026-03-24"))
        self.assertEqual(app_state.sync_message, "stale")

    def test_leaderboard_sync_reports_newly_settled_matchups(self) -> None:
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
            model_fallbacks={"active": False},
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
            patch(
                "k_machine.ui.app.summarize_ats_line_database",
                return_value={
                    "history_quotes": 10,
                    "selected_lines": 3,
                    "settled_matchups": 1,
                    "unsettled_matchups": 2,
                },
            ),
            patch("k_machine.ui.app.ensure_runtime_current", return_value=sync_result) as sync_mock,
            patch(
                "k_machine.ui.app.backfill_prediction_archive_rows_for_lines",
                return_value=([], {"created_rows": 0, "eligible_matchups": 0, "reused_rows": 0, "prediction_errors": 0}),
            ),
            patch(
                "k_machine.ui.app.build_ats_leaderboard",
                return_value={
                    "generated_at": "now",
                    "line_database": {
                        "history_quotes": 10,
                        "selected_lines": 3,
                        "settled_matchups": 2,
                        "unsettled_matchups": 1,
                    },
                    "bucket_labels": [],
                    "consensus": {"selected_specs": [], "windows": []},
                    "saved_consensuses": {"windows": []},
                    "windows": [],
                },
            ),
            patch("k_machine.ui.app.render_template", return_value="ok") as render_mock,
        ):
            app = create_app()
            response = app.test_client().post("/leaderboard/sync", follow_redirects=True)

        self.assertEqual(response.status_code, 200)
        sync_mock.assert_called_once_with(
            requested_spec_names=["active"],
            force_refresh_corpus=True,
        )
        self.assertEqual(
            render_mock.call_args.kwargs["leaderboard_message"],
            "Checked 2 unsettled matchups and settled 1. 1 matchup still needs results.",
        )

    def test_leaderboard_consensus_save_redirects_with_message(self) -> None:
        app_state = AppState(
            starts=pd.DataFrame(),
            active_model=object(),
            active_metadata={"model_type": "hist_gradient_boosting_poisson"},
            active_spec_name="active",
            pitchers=[],
            teams=[],
            source_max_date=pd.Timestamp("2026-03-25"),
            feature_catalog={},
            sync_message="fresh",
        )

        with (
            patch("k_machine.ui.app.load_app_state", return_value=app_state),
            patch("k_machine.ui.app.load_spec", return_value={"name": "active", "model_type": "hist_gradient_boosting_poisson"}),
            patch("k_machine.ui.app.list_saved_specs", return_value=[]),
            patch("k_machine.ui.app.load_prediction_archive", return_value=[]),
            patch("k_machine.ui.app.load_line_pull_automation_settings", return_value={"enabled": False}),
            patch("k_machine.ui.app.launch_agent_installed", return_value=False),
            patch("k_machine.ui.app.load_automation_run_log", return_value=[]),
            patch("k_machine.ui.app.effective_odds_api_key_present", return_value=False),
            patch("k_machine.ui.app.odds_api_key", return_value=None),
            patch("k_machine.ui.app.effective_odds_api_key", return_value=None),
            patch("k_machine.ui.app.load_saved_consensus_groups", return_value=[]),
            patch(
                "k_machine.ui.app.save_consensus_group",
                return_value={"id": "g1", "name": "Favorites", "spec_names": ["active", "challenger"]},
            ),
        ):
            app = create_app()
            client = app.test_client()
            with client.session_transaction() as flask_session:
                flask_session["leaderboard_consensus_spec_names"] = ["active", "challenger"]
            response = client.post(
                "/leaderboard/consensus/save",
                data={"consensus_name": "Favorites"},
            )

        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.location.endswith("/leaderboard"))

    def test_leaderboard_consensus_delete_redirects_with_message(self) -> None:
        app_state = AppState(
            starts=pd.DataFrame(),
            active_model=object(),
            active_metadata={"model_type": "hist_gradient_boosting_poisson"},
            active_spec_name="active",
            pitchers=[],
            teams=[],
            source_max_date=pd.Timestamp("2026-03-25"),
            feature_catalog={},
            sync_message="fresh",
        )

        with (
            patch("k_machine.ui.app.load_app_state", return_value=app_state),
            patch("k_machine.ui.app.load_spec", return_value={"name": "active", "model_type": "hist_gradient_boosting_poisson"}),
            patch("k_machine.ui.app.list_saved_specs", return_value=[]),
            patch("k_machine.ui.app.load_prediction_archive", return_value=[]),
            patch("k_machine.ui.app.load_line_pull_automation_settings", return_value={"enabled": False}),
            patch("k_machine.ui.app.launch_agent_installed", return_value=False),
            patch("k_machine.ui.app.load_automation_run_log", return_value=[]),
            patch("k_machine.ui.app.effective_odds_api_key_present", return_value=False),
            patch("k_machine.ui.app.odds_api_key", return_value=None),
            patch("k_machine.ui.app.effective_odds_api_key", return_value=None),
            patch("k_machine.ui.app.load_saved_consensus_groups", return_value=[]),
            patch("k_machine.ui.app.delete_consensus_group", return_value=True),
        ):
            app = create_app()
            client = app.test_client()
            with client.session_transaction() as flask_session:
                flask_session["leaderboard_consensus_spec_names"] = ["active", "challenger"]
            response = client.post(
                "/leaderboard/consensus/delete",
                data={"group_id": "g1"},
            )

        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.location.endswith("/leaderboard"))


if __name__ == "__main__":
    unittest.main()
