from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from k_machine.data.corpus import _should_refresh_cached_chunk
from k_machine.runtime.sync import _corpus_is_current, _ensure_model_current


class RuntimeSyncFallbackTests(unittest.TestCase):
    def test_should_refresh_cached_chunk_for_current_month_day(self) -> None:
        with patch("k_machine.data.corpus.pd.Timestamp.today", return_value=pd.Timestamp("2026-03-31")):
            result = _should_refresh_cached_chunk(
                "2026-03-01",
                "2026-03-31",
                requested_end="2026-03-31",
            )

        self.assertTrue(result)

    def test_should_refresh_cached_chunk_for_previous_month_when_it_contains_yesterday(self) -> None:
        with patch("k_machine.data.corpus.pd.Timestamp.today", return_value=pd.Timestamp("2026-04-01")):
            result = _should_refresh_cached_chunk(
                "2026-03-01",
                "2026-03-31",
                requested_end="2026-04-01",
            )

        self.assertTrue(result)

    def test_should_not_refresh_old_closed_month_chunk(self) -> None:
        with patch("k_machine.data.corpus.pd.Timestamp.today", return_value=pd.Timestamp("2026-04-01")):
            result = _should_refresh_cached_chunk(
                "2026-02-01",
                "2026-02-28",
                requested_end="2026-04-01",
            )

        self.assertFalse(result)

    def test_corpus_is_not_current_when_requested_end_is_today_but_starter_table_lags_yesterday(self) -> None:
        metadata = {
            "requested_end_date": "2026-03-27",
            "included_game_types": ["R"],
            "starter_date_max": "2026-03-25",
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            starter_table_path = Path(temp_dir) / "starter-table.parquet"
            starter_table_path.write_text("placeholder", encoding="ascii")
            with patch("k_machine.runtime.sync.STARTER_TABLE_PATH", starter_table_path):
                result = _corpus_is_current(metadata, pd.Timestamp("2026-03-27"))

        self.assertFalse(result)

    def test_corpus_is_current_when_requested_end_is_today_and_starter_table_reaches_yesterday(self) -> None:
        metadata = {
            "requested_end_date": "2026-03-27",
            "included_game_types": ["R"],
            "starter_date_max": "2026-03-26",
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            starter_table_path = Path(temp_dir) / "starter-table.parquet"
            starter_table_path.write_text("placeholder", encoding="ascii")
            with patch("k_machine.runtime.sync.STARTER_TABLE_PATH", starter_table_path):
                result = _corpus_is_current(metadata, pd.Timestamp("2026-03-27"))

        self.assertTrue(result)

    def test_ensure_model_current_falls_back_to_existing_artifact_when_retrain_fails(self) -> None:
        starts = pd.DataFrame(
            [
                {
                    "game_date": pd.Timestamp("2026-03-25"),
                    "player_name": "Max Fried",
                    "batting_team": "SF",
                    "home_start": False,
                    "strikeouts": 4,
                }
            ]
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            model_path = temp_path / "stale-model.joblib"
            metadata_path = temp_path / "stale-model.metadata.json"
            model_path.write_text("placeholder", encoding="ascii")
            metadata_path.write_text(
                json.dumps(
                    {
                        "spec_name": "h2o-automl-initial",
                        "model_type": "h2o_automl",
                        "model_params": {"max_models": 1},
                        "features": ["home_start"],
                        "training_window": "last_2_months",
                        "metrics": {"source_max_date": "2025-09-28", "ats": {}},
                    }
                ),
                encoding="ascii",
            )

            expected_metadata = json.loads(metadata_path.read_text(encoding="ascii"))
            with (
                patch(
                    "k_machine.runtime.sync.spec_model_artifact_paths",
                    return_value=(model_path, metadata_path),
                ),
                patch(
                    "k_machine.runtime.sync.train_feature_model",
                    side_effect=ValueError("Time split produced an empty train or test partition."),
                ),
                patch(
                    "k_machine.runtime.sync.load_model_bundle",
                    return_value=(object(), expected_metadata),
                ) as load_model_bundle_mock,
            ):
                model, metadata, updated, fallback_used, message = _ensure_model_current(
                    starts=starts,
                    spec_name="h2o-automl-initial",
                    model_type="h2o_automl",
                    selected_features=["home_start"],
                    training_window="last_2_months",
                    model_params={"max_models": 1},
                )

        self.assertIsNotNone(model)
        self.assertEqual(metadata["metrics"]["source_max_date"], "2025-09-28")
        self.assertFalse(updated)
        self.assertTrue(fallback_used)
        self.assertIn("Kept existing spec 'h2o-automl-initial' (h2o_automl)", message)
        self.assertIn("Time split produced an empty train or test partition.", message)
        load_model_bundle_mock.assert_called_once_with(model_path, metadata_path)


if __name__ == "__main__":
    unittest.main()
