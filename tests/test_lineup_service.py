from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from k_machine.lineups import service


def _starts_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "player_name": "Ace Righty",
                "game_date": pd.Timestamp("2026-04-02"),
                "pitcher": 9001,
                "p_throws": "R",
                "batting_team": "PHI",
                "game_pk": 10,
                "pitcher_team": "ATL",
            },
            {
                "player_name": "Other Lefty",
                "game_date": pd.Timestamp("2026-04-03"),
                "pitcher": 8001,
                "p_throws": "L",
                "batting_team": "NYM",
                "game_pk": 101,
                "pitcher_team": "PHI",
            },
            {
                "player_name": "Other Righty",
                "game_date": pd.Timestamp("2026-04-05"),
                "pitcher": 8002,
                "p_throws": "R",
                "batting_team": "NYM",
                "game_pk": 102,
                "pitcher_team": "PHI",
            },
            {
                "player_name": "Latest Righty",
                "game_date": pd.Timestamp("2026-04-08"),
                "pitcher": 8003,
                "p_throws": "R",
                "batting_team": "NYM",
                "game_pk": 103,
                "pitcher_team": "PHI",
            },
        ]
    )


def _statcast_lineup_frame(game_pk: int, batting_team: str, batter_ids: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "game_date": pd.Timestamp("2026-04-08"),
                "game_pk": game_pk,
                "at_bat_number": slot,
                "batter": batter_id,
                "stand": "R" if slot % 2 else "L",
                "batting_team": batting_team,
            }
            for slot, batter_id in enumerate(batter_ids, start=1)
        ]
    )


def _boxscore_payload(team_code: str, player_rows: list[dict]) -> dict:
    players = {}
    for row in player_rows:
        players[f"ID{row['batter']}"] = {
            "person": {"id": row["batter"], "fullName": row["name"]},
            "batSide": {"code": row.get("stand") or ""},
            "position": {"abbreviation": row.get("position") or ""},
        }
    return {
        "teams": {
            "home": {
                "team": {"abbreviation": team_code},
                "players": players,
                "batters": [row["batter"] for row in player_rows],
            }
        }
    }


class LineupServiceTests(unittest.TestCase):
    def test_resolved_monthly_cache_path_uses_latest_partial_month_file(self) -> None:
        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            (temp_path / "statcast_2026-03-01_2026-03-29.parquet").write_text("", encoding="ascii")
            (temp_path / "statcast_2026-03-01_2026-03-30.parquet").write_text("", encoding="ascii")
            service._resolved_monthly_cache_path.cache_clear()
            with patch.object(service, "STATCAST_MONTHLY_DIR", temp_path):
                resolved = service._resolved_monthly_cache_path("2026-03-01", "2026-03-31")

            self.assertEqual(resolved.name, "statcast_2026-03-01_2026-03-30.parquet")
            service._resolved_monthly_cache_path.cache_clear()

    def test_projected_lineup_uses_most_recent_same_hand_game_and_similar_position_replacement(self) -> None:
        starts = _starts_frame()
        previous_game_hitters = [
            {"batter": 1, "name": "H1", "stand": "R", "position": "C"},
            {"batter": 2, "name": "H2", "stand": "L", "position": "1B"},
            {"batter": 3, "name": "Old RF", "stand": "R", "position": "RF"},
            {"batter": 4, "name": "H4", "stand": "L", "position": "2B"},
            {"batter": 5, "name": "H5", "stand": "R", "position": "3B"},
            {"batter": 6, "name": "H6", "stand": "L", "position": "SS"},
            {"batter": 7, "name": "H7", "stand": "R", "position": "LF"},
            {"batter": 8, "name": "H8", "stand": "L", "position": "CF"},
            {"batter": 9, "name": "H9", "stand": "R", "position": "DH"},
        ]
        active_roster = [
            {"batter": 1, "name": "H1", "position": "C"},
            {"batter": 2, "name": "H2", "position": "1B"},
            {"batter": 4, "name": "H4", "position": "2B"},
            {"batter": 5, "name": "H5", "position": "3B"},
            {"batter": 6, "name": "H6", "position": "SS"},
            {"batter": 7, "name": "H7", "position": "LF"},
            {"batter": 8, "name": "H8", "position": "CF"},
            {"batter": 9, "name": "H9", "position": "DH"},
            {"batter": 30, "name": "Center Fielder", "position": "CF"},
            {"batter": 31, "name": "Left Fielder", "position": "LF"},
        ]

        with (
            patch.object(service, "find_cached_lineup", return_value=None),
            patch.object(service, "persist_lineup_snapshot", side_effect=lambda snapshot, _path: snapshot),
            patch.object(service, "_fetch_confirmed_lineup", return_value=None),
            patch.object(service, "_load_cached_statcast_window", return_value=_statcast_lineup_frame(103, "NYM", list(range(1, 10)))),
            patch.object(service, "_fetch_boxscore_payload", return_value=_boxscore_payload("NYM", previous_game_hitters)),
            patch.object(service, "_resolve_team_id", return_value=121),
            patch.object(service, "_fetch_active_roster", return_value=active_roster),
            patch.object(service, "_fetch_player_bat_side", return_value="L"),
            patch.object(service, "_resolve_scheduled_matchup_game", return_value={"gamePk": 555}),
        ):
            snapshot = service.resolve_matchup_lineup(
                starts=starts,
                pitcher="Ace Righty",
                pitcher_team="ATL",
                opponent_team="NYM",
                game_date=pd.Timestamp("2026-04-10"),
                home_start=True,
                attempt_final_confirmation=True,
            )

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot["status"], "projected")
        self.assertEqual(snapshot["source"], "same_hand_recent_game")
        self.assertEqual(snapshot["derived_from_game_pk"], 103)
        self.assertEqual(snapshot["derived_from_pitcher_hand"], "R")
        self.assertEqual(snapshot["official_last_check_result"], "not_found")
        self.assertEqual(snapshot["replacement_count"], 1)
        self.assertEqual(snapshot["replacement_details"][0]["replacement_batter"], 30)
        self.assertEqual(snapshot["hitters"][2]["batter"], 30)
        self.assertEqual(snapshot["hitters"][2]["position"], "CF")

    def test_projected_lineup_returns_none_when_no_same_hand_game_exists_this_season(self) -> None:
        starts = _starts_frame().loc[_starts_frame()["game_pk"] != 103].copy()

        with (
            patch.object(service, "find_cached_lineup", return_value=None),
            patch.object(service, "_fetch_confirmed_lineup", return_value=None),
        ):
            snapshot = service.resolve_matchup_lineup(
                starts=starts,
                pitcher="Ace Righty",
                pitcher_team="ATL",
                opponent_team="NYM",
                game_date=pd.Timestamp("2026-04-10"),
                home_start=True,
                attempt_final_confirmation=True,
            )

        self.assertIsNone(snapshot)

    def test_projected_lineup_returns_none_when_no_same_or_similar_position_replacement_exists(self) -> None:
        starts = _starts_frame()
        previous_game_hitters = [
            {"batter": 1, "name": "H1", "stand": "R", "position": "C"},
            {"batter": 2, "name": "H2", "stand": "L", "position": "1B"},
            {"batter": 3, "name": "Old RF", "stand": "R", "position": "RF"},
            {"batter": 4, "name": "H4", "stand": "L", "position": "2B"},
            {"batter": 5, "name": "H5", "stand": "R", "position": "3B"},
            {"batter": 6, "name": "H6", "stand": "L", "position": "SS"},
            {"batter": 7, "name": "H7", "stand": "R", "position": "LF"},
            {"batter": 8, "name": "H8", "stand": "L", "position": "CF"},
            {"batter": 9, "name": "H9", "stand": "R", "position": "DH"},
        ]
        active_roster = [
            {"batter": 1, "name": "H1", "position": "C"},
            {"batter": 2, "name": "H2", "position": "1B"},
            {"batter": 4, "name": "H4", "position": "2B"},
            {"batter": 5, "name": "H5", "position": "3B"},
            {"batter": 6, "name": "H6", "position": "SS"},
            {"batter": 9, "name": "H9", "position": "DH"},
        ]

        with (
            patch.object(service, "find_cached_lineup", return_value=None),
            patch.object(service, "_fetch_confirmed_lineup", return_value=None),
            patch.object(service, "_load_cached_statcast_window", return_value=_statcast_lineup_frame(103, "NYM", list(range(1, 10)))),
            patch.object(service, "_fetch_boxscore_payload", return_value=_boxscore_payload("NYM", previous_game_hitters)),
            patch.object(service, "_resolve_team_id", return_value=121),
            patch.object(service, "_fetch_active_roster", return_value=active_roster),
            patch.object(service, "_resolve_scheduled_matchup_game", return_value={"gamePk": 555}),
        ):
            snapshot = service.resolve_matchup_lineup(
                starts=starts,
                pitcher="Ace Righty",
                pitcher_team="ATL",
                opponent_team="NYM",
                game_date=pd.Timestamp("2026-04-10"),
                home_start=True,
                attempt_final_confirmation=True,
            )

        self.assertIsNone(snapshot)

    def test_get_json_with_retries_retries_transient_request_failures(self) -> None:
        response = MagicMock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"ok": True}

        with patch.object(
            service.requests,
            "get",
            side_effect=[
                service.requests.ConnectionError("first failure"),
                service.requests.Timeout("second failure"),
                response,
            ],
        ) as mocked_get, patch.object(service.time, "sleep") as mocked_sleep:
            payload = service._get_json_with_retries(
                "https://statsapi.mlb.com/api/v1/test",
                params={"sportId": 1},
                timeout=5,
                attempts=3,
                backoff_seconds=0.25,
            )

        self.assertEqual(payload, {"ok": True})
        self.assertEqual(mocked_get.call_count, 3)
        self.assertEqual(mocked_sleep.call_count, 2)

    def test_cached_projected_lineup_is_upgraded_to_confirmed_on_final_recheck(self) -> None:
        starts = _starts_frame()
        cached_projected = {
            "game_date": "2026-04-10",
            "game_pk": 555,
            "team": "NYM",
            "opponent_team": "ATL",
            "home_start": True,
            "status": "projected",
            "source": "manual_import",
            "hitters": [],
        }
        confirmed = {
            "game_date": "2026-04-10",
            "game_pk": 555,
            "team": "NYM",
            "opponent_team": "ATL",
            "home_start": True,
            "status": "confirmed",
            "source": "statsapi_confirmed",
            "hitters": [{"batter": 1, "lineup_slot": 1}],
        }

        with (
            patch.object(service, "find_cached_lineup", return_value=cached_projected),
            patch.object(service, "_fetch_confirmed_lineup", return_value=confirmed),
            patch.object(service, "persist_lineup_snapshot", side_effect=lambda snapshot, _path: snapshot),
        ):
            snapshot = service.resolve_matchup_lineup(
                starts=starts,
                pitcher="Ace Righty",
                pitcher_team="ATL",
                opponent_team="NYM",
                game_date=pd.Timestamp("2026-04-10"),
                home_start=True,
                attempt_final_confirmation=True,
            )

        self.assertEqual(snapshot["status"], "confirmed")
        self.assertEqual(snapshot["source"], "statsapi_confirmed")


if __name__ == "__main__":
    unittest.main()
