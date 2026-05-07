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
                "k_machine.ui.app.backfill_prediction_archive_rows_for_lines",
                return_value=([], {"created_rows": 0, "eligible_matchups": 0, "reused_rows": 0, "prediction_errors": 0}),
            ),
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
        self.assertEqual(leaderboard_mock.call_args.kwargs["bookmaker_filter"], "all")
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
                "k_machine.ui.app.backfill_prediction_archive_rows_for_lines",
                return_value=([], {"created_rows": 0, "eligible_matchups": 0, "reused_rows": 0, "prediction_errors": 0}),
            ),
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
        self.assertEqual(leaderboard_mock.call_args.kwargs["bookmaker_filter"], "all")

    def test_leaderboard_backfills_missing_predictions_on_page_load(self) -> None:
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
        backfilled_rows = [
            {
                "archive_id": "row-1",
                "game_date": "2026-03-25",
                "spec_name": "active",
                "predicted_strikeouts": 6.9,
                "lineup": {"status": "projected"},
            }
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
            patch(
                "k_machine.ui.app.list_saved_specs",
                return_value=[
                    {"name": "active", "has_trained_model": True, "model_type": "hist_gradient_boosting_poisson"}
                ],
            ),
            patch("k_machine.ui.app.load_prediction_archive", side_effect=[[], [], backfilled_rows]),
            patch("k_machine.ui.app.load_saved_consensus_groups", return_value=[]),
            patch("k_machine.ui.app.load_line_pull_automation_settings", return_value={"enabled": False}),
            patch("k_machine.ui.app.launch_agent_installed", return_value=False),
            patch("k_machine.ui.app.load_automation_run_log", return_value=[]),
            patch("k_machine.ui.app.effective_odds_api_key_present", return_value=False),
            patch("k_machine.ui.app.odds_api_key", return_value=None),
            patch("k_machine.ui.app.effective_odds_api_key", return_value=None),
            patch(
                "k_machine.ui.app.backfill_prediction_archive_rows_for_lines",
                return_value=(
                    backfilled_rows,
                    {"created_rows": 1, "eligible_matchups": 1, "reused_rows": 0, "prediction_errors": 0},
                ),
            ) as backfill_mock,
            patch("k_machine.ui.app.persist_prediction_archive_rows") as persist_mock,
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
            ),
            patch("k_machine.ui.app.render_template", return_value="ok") as render_mock,
        ):
            app = create_app()
            response = app.test_client().get("/leaderboard")

        self.assertEqual(response.status_code, 200)
        backfill_mock.assert_called_once()
        persist_mock.assert_called_once_with(starts=app_state.starts, new_rows=backfilled_rows)
        self.assertEqual(
            render_mock.call_args.kwargs["leaderboard_message"],
            "Backfilled 1 missing historical leaderboard prediction using prior-day data and the actual lineup.",
        )

    def test_leaderboard_omits_h2o_specs_from_tracked_models(self) -> None:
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
                "k_machine.ui.app.backfill_prediction_archive_rows_for_lines",
                return_value=([], {"created_rows": 0, "eligible_matchups": 0, "reused_rows": 0, "prediction_errors": 0}),
            ),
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
            ["active", "opening-day", "spec-1", "spec-2", "spec-3", "spec-4", "spec-5", "spec-6", "spec-7"],
        )
        self.assertEqual(
            render_mock.call_args.kwargs["leaderboard_omitted_spec_names"],
            [],
        )
        self.assertIn(
            "h2o-automl",
            render_mock.call_args.kwargs["sync_message"],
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
        self.assertEqual(leaderboard_mock.call_args.kwargs["bookmaker_filter"], "all")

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
            render_mock.call_args.kwargs["leaderboard_form"]["bookmaker_filter"],
            "all",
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


class TodayPageTests(unittest.TestCase):
    def _today_string(self) -> str:
        return pd.Timestamp.today().normalize().strftime("%Y-%m-%d")

    def _app_state(self) -> AppState:
        return AppState(
            starts=pd.DataFrame(
                [
                    {
                        "player_name": "Max Fried",
                        "batting_team": "BOS",
                        "pitcher_team": "NYY",
                        "home_start": True,
                        "game_date": pd.Timestamp("2026-04-26"),
                        "strikeouts": 7,
                    },
                    {
                        "player_name": "Garrett Crochet",
                        "batting_team": "NYY",
                        "pitcher_team": "BOS",
                        "home_start": False,
                        "game_date": pd.Timestamp("2026-04-26"),
                        "strikeouts": 8,
                    },
                ]
            ),
            active_model=object(),
            active_metadata={"model_type": "hist_gradient_boosting_poisson"},
            active_spec_name="active",
            pitchers=["Garrett Crochet", "Max Fried"],
            teams=["BOS", "NYY"],
            source_max_date=pd.Timestamp("2026-04-26"),
            feature_catalog={},
            sync_message="fresh",
        )

    def _active_spec_payload(self) -> dict:
        return {
            "name": "active",
            "model_type": "hist_gradient_boosting_poisson",
            "features": [],
            "training_window": "all_available",
            "model_params": {},
            "decay_constant_days": 90.0,
            "notes": None,
            "rationale": None,
            "tags": [],
        }

    def _today_preview(self) -> dict:
        return {
            "requested_date": self._today_string(),
            "selected_date": self._today_string(),
            "display_date": self._today_string(),
            "game_count": 1,
            "warning_count": 0,
            "has_games": True,
            "status_message": "Showing slate for today.",
            "source_refreshed_label": f"{self._today_string()} 09:00 AM EDT",
            "matchups": [
                {
                    "game_date": self._today_string(),
                    "status": "Scheduled",
                    "game_number": 1,
                    "is_doubleheader": False,
                    "away_team": "BOS",
                    "home_team": "NYY",
                    "away_pitcher": {
                        "name": "Garrett Crochet",
                        "headshot_url": None,
                        "era": "2.95",
                        "k_per_9": "10.8",
                        "whip": "1.05",
                    },
                    "home_pitcher": {
                        "name": "Max Fried",
                        "headshot_url": None,
                        "era": "2.75",
                        "k_per_9": "9.9",
                        "whip": "1.01",
                    },
                    "warnings": [],
                    "warning_count": 0,
                }
            ],
        }

    def test_today_page_loads_exact_today_preview(self) -> None:
        line_summary = {
            "line": 6.5,
            "bookmaker_count": 2,
            "line_min": 6.5,
            "line_max": 7.0,
            "bookmakers": [],
        }
        with (
            patch("k_machine.ui.app.load_app_state", return_value=self._app_state()),
            patch("k_machine.ui.app.load_spec", return_value=self._active_spec_payload()),
            patch(
                "k_machine.ui.app.list_saved_specs",
                return_value=[
                    {
                        "name": "active",
                        "has_trained_model": True,
                        "model_type": "hist_gradient_boosting_poisson",
                        "feature_count": 10,
                        "is_active": True,
                    }
                ],
            ),
            patch("k_machine.ui.app.load_prediction_archive", return_value=[]),
            patch("k_machine.ui.app.load_saved_consensus_groups", return_value=[]),
            patch("k_machine.ui.app.load_line_pull_automation_settings", return_value={"enabled": False}),
            patch("k_machine.ui.app.launch_agent_installed", return_value=False),
            patch("k_machine.ui.app.load_automation_run_log", return_value=[]),
            patch("k_machine.ui.app.effective_odds_api_key_present", return_value=False),
            patch("k_machine.ui.app.odds_api_key", return_value=None),
            patch("k_machine.ui.app.effective_odds_api_key", return_value=None),
            patch("k_machine.ui.app.preview_daily_slate", return_value=self._today_preview()) as preview_mock,
            patch("k_machine.ui.app.find_cached_line_summary", side_effect=[line_summary, line_summary]),
            patch("k_machine.ui.app.render_template", return_value="ok") as render_mock,
        ):
            app = create_app()
            response = app.test_client().get("/today")

        self.assertEqual(response.status_code, 200)
        preview_mock.assert_called_once_with(pd.to_datetime(self._today_string()), search_upcoming=False)
        self.assertEqual(render_mock.call_args.args[0], "today.html")
        self.assertEqual(render_mock.call_args.kwargs["active_page"], "today")
        self.assertEqual(
            render_mock.call_args.kwargs["today_preview"]["matchups"][0]["away_pitcher"]["line_summary"]["line"],
            6.5,
        )

    def test_today_post_allows_partial_saved_lines_without_retrying_missing_matchups(self) -> None:
        line_summary = {
            "line": 6.5,
            "bookmaker_count": 2,
            "line_min": 6.5,
            "line_max": 7.0,
            "bookmakers": [],
        }
        today_result = {
            "selected_date": self._today_string(),
            "cutoff_date": "2026-04-26",
            "selected_spec_names": ["active"],
            "rows": [],
            "matchups": self._today_preview()["matchups"],
        }
        app_state = self._app_state()
        sync_result = RuntimeSyncResult(
            starts=app_state.starts,
            models={"active": (object(), {"model_type": "hist_gradient_boosting_poisson"})},
            corpus_updated=False,
            model_updates={"active": False},
            model_fallbacks={"active": False},
            message="fresh",
        )
        with (
            patch("k_machine.ui.app.load_app_state", return_value=app_state),
            patch("k_machine.ui.app.load_spec", return_value=self._active_spec_payload()),
            patch(
                "k_machine.ui.app.list_saved_specs",
                return_value=[
                    {
                        "name": "active",
                        "has_trained_model": True,
                        "model_type": "hist_gradient_boosting_poisson",
                        "feature_count": 10,
                        "is_active": True,
                    }
                ],
            ),
            patch("k_machine.ui.app.load_prediction_archive", return_value=[]),
            patch("k_machine.ui.app.load_saved_consensus_groups", return_value=[]),
            patch("k_machine.ui.app.load_line_pull_automation_settings", return_value={"enabled": False}),
            patch("k_machine.ui.app.launch_agent_installed", return_value=False),
            patch("k_machine.ui.app.load_automation_run_log", return_value=[]),
            patch("k_machine.ui.app.effective_odds_api_key_present", return_value=False),
            patch("k_machine.ui.app.odds_api_key", return_value=None),
            patch("k_machine.ui.app.effective_odds_api_key", return_value=None),
            patch("k_machine.ui.app.preview_daily_slate", return_value=self._today_preview()),
            patch("k_machine.ui.app.find_cached_line_summary", side_effect=[line_summary, None, line_summary, None]),
            patch("k_machine.ui.app.ensure_runtime_current", return_value=sync_result) as sync_mock,
            patch("k_machine.ui.app.project_daily_slate", return_value=today_result) as project_mock,
            patch("k_machine.ui.app.build_slate_prediction_archive_rows", return_value=[]),
            patch("k_machine.ui.app.render_template", return_value="ok") as render_mock,
        ):
            app = create_app()
            response = app.test_client().post("/today", data={"today_target": "spec:active"})

        self.assertEqual(response.status_code, 200)
        sync_mock.assert_called_once_with(requested_spec_names=["active"])
        project_mock.assert_called_once_with(
            starts=sync_result.starts,
            model_bundles=sync_result.models,
            selected_spec_names=["active"],
            game_date=pd.to_datetime(self._today_string()),
            compare_to_line=True,
            refresh_live_lines=True,
            search_upcoming=False,
            bookmaker_filter="all",
        )
        self.assertIn("Saved lines were available for 1 of 2 listed starters", render_mock.call_args.kwargs["warning"])

    def test_today_post_runs_saved_consensus_without_live_refresh(self) -> None:
        line_summary = {
            "line": 6.5,
            "bookmaker_count": 2,
            "line_min": 6.5,
            "line_max": 7.0,
            "bookmakers": [],
        }
        today_result = {
            "selected_date": self._today_string(),
            "cutoff_date": "2026-04-26",
            "selected_spec_names": ["active", "spec-a"],
            "rows": [
                {
                    "pitcher": "Max Fried",
                    "line_comparisons": {
                        "active": {
                            "available": True,
                            "line": 6.5,
                            "predicted_side": "over",
                            "predicted_edge": 0.8,
                        },
                        "spec-a": {
                            "available": True,
                            "line": 6.5,
                            "predicted_side": "over",
                            "predicted_edge": 0.6,
                        },
                    },
                },
                {
                    "pitcher": "Garrett Crochet",
                    "line_comparisons": {
                        "active": {
                            "available": True,
                            "line": 7.5,
                            "predicted_side": "under",
                            "predicted_edge": -0.7,
                        },
                        "spec-a": {
                            "available": True,
                            "line": 7.5,
                            "predicted_side": "over",
                            "predicted_edge": 0.7,
                        },
                    },
                },
            ],
            "matchups": self._today_preview()["matchups"],
        }
        app_state = self._app_state()
        sync_result = RuntimeSyncResult(
            starts=app_state.starts,
            models={
                "active": (object(), {"model_type": "hist_gradient_boosting_poisson"}),
                "spec-a": (object(), {"model_type": "hist_gradient_boosting_poisson"}),
            },
            corpus_updated=False,
            model_updates={"active": False, "spec-a": False},
            model_fallbacks={"active": False, "spec-a": False},
            message="fresh",
        )
        with (
            patch("k_machine.ui.app.load_app_state", return_value=app_state),
            patch("k_machine.ui.app.load_spec", return_value=self._active_spec_payload()),
            patch(
                "k_machine.ui.app.list_saved_specs",
                return_value=[
                    {
                        "name": "active",
                        "has_trained_model": True,
                        "model_type": "hist_gradient_boosting_poisson",
                        "feature_count": 10,
                        "is_active": True,
                    },
                    {
                        "name": "spec-a",
                        "has_trained_model": True,
                        "model_type": "hist_gradient_boosting_poisson",
                        "feature_count": 12,
                        "is_active": False,
                    },
                ],
            ),
            patch(
                "k_machine.ui.app.load_saved_consensus_groups",
                return_value=[
                    {
                        "id": "grp-1",
                        "name": "Morning Board",
                        "spec_names": ["active", "spec-a"],
                        "created_at": "now",
                    }
                ],
            ),
            patch("k_machine.ui.app.load_prediction_archive", return_value=[]),
            patch("k_machine.ui.app.load_line_pull_automation_settings", return_value={"enabled": False}),
            patch("k_machine.ui.app.launch_agent_installed", return_value=False),
            patch("k_machine.ui.app.load_automation_run_log", return_value=[]),
            patch("k_machine.ui.app.effective_odds_api_key_present", return_value=False),
            patch("k_machine.ui.app.odds_api_key", return_value=None),
            patch("k_machine.ui.app.effective_odds_api_key", return_value=None),
            patch("k_machine.ui.app.preview_daily_slate", return_value=self._today_preview()),
            patch("k_machine.ui.app.find_cached_line_summary", side_effect=[line_summary, line_summary, line_summary, line_summary]),
            patch("k_machine.ui.app.ensure_runtime_current", return_value=sync_result) as sync_mock,
            patch("k_machine.ui.app.project_daily_slate", return_value=today_result) as project_mock,
            patch("k_machine.ui.app.build_slate_prediction_archive_rows", return_value=[]),
            patch("k_machine.ui.app.render_template", return_value="ok") as render_mock,
        ):
            app = create_app()
            response = app.test_client().post("/today", data={"today_target": "consensus:grp-1"})

        self.assertEqual(response.status_code, 200)
        sync_mock.assert_called_once_with(requested_spec_names=["active", "spec-a"])
        project_mock.assert_called_once_with(
            starts=sync_result.starts,
            model_bundles=sync_result.models,
            selected_spec_names=["active", "spec-a"],
            game_date=pd.to_datetime(self._today_string()),
            compare_to_line=True,
            refresh_live_lines=True,
            search_upcoming=False,
            bookmaker_filter="all",
        )
        self.assertEqual(
            render_mock.call_args.kwargs["today_message"],
            "Ran Morning Board against the all books strikeout lines for today's slate.",
        )
        self.assertEqual(
            render_mock.call_args.kwargs["today_pick_export"]["plaintext"],
            "Max Fried Over 6.5; +0.7",
        )


class ModelDetailsPageTests(unittest.TestCase):
    def test_model_details_page_builds_selected_target(self) -> None:
        app_state = AppState(
            starts=pd.DataFrame(
                [
                    {
                        "player_name": "Max Fried",
                        "batting_team": "SF",
                        "home_start": False,
                        "game_date": pd.Timestamp("2026-03-25"),
                        "strikeouts": 7,
                    }
                ]
            ),
            active_model=object(),
            active_metadata={"model_type": "hist_gradient_boosting_poisson"},
            active_spec_name="active",
            pitchers=["Max Fried"],
            teams=["SF"],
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
                    {"name": "active", "has_trained_model": True, "model_type": "hist_gradient_boosting_poisson", "feature_count": 10, "is_active": True},
                    {"name": "challenger", "has_trained_model": False, "model_type": "hist_gradient_boosting_poisson", "feature_count": 12, "is_active": False},
                ],
            ),
            patch(
                "k_machine.ui.app.load_saved_consensus_groups",
                return_value=[
                    {"id": "group_1", "name": "Favorites", "spec_names": ["active", "challenger"], "created_at": "now"}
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
                "k_machine.ui.app.backfill_prediction_archive_rows_for_lines",
                return_value=([], {"created_rows": 0, "eligible_matchups": 0, "reused_rows": 0, "prediction_errors": 0}),
            ),
            patch(
                "k_machine.ui.app.build_model_detail",
                return_value={
                    "generated_at": "now",
                    "kind": "consensus",
                    "name": "Favorites",
                    "requested_specs": ["active", "challenger"],
                    "selected_specs": ["active"],
                    "missing_specs": ["challenger"],
                    "line_database": {"selected_lines": 1, "settled_matchups": 1, "unsettled_matchups": 0, "history_quotes": 1},
                    "bucket_labels": [],
                    "windows": [],
                    "pitcher_side_accuracy": {"minimum_sample_size": 3, "eligible_count": 0, "most_accurate": [], "least_accurate": []},
                    "pitcher_proximity": {"minimum_sample_size": 3, "eligible_count": 0, "most_accurate": [], "least_accurate": []},
                },
            ) as detail_mock,
            patch("k_machine.ui.app.render_template", return_value="ok") as render_mock,
        ):
            app = create_app()
            response = app.test_client().get("/model-details?detail_target=consensus:group_1")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(render_mock.call_args.args[0], "model_details.html")
        self.assertEqual(render_mock.call_args.kwargs["active_page"], "model_details")
        self.assertEqual(render_mock.call_args.kwargs["model_detail_form"]["target"], "consensus:group_1")
        self.assertEqual(detail_mock.call_args.kwargs["target_kind"], "consensus")
        self.assertEqual(detail_mock.call_args.kwargs["target_name"], "Favorites")
        self.assertEqual(detail_mock.call_args.kwargs["bookmaker_filter"], "all")


if __name__ == "__main__":
    unittest.main()
