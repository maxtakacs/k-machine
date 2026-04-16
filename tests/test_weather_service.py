from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from k_machine.weather.service import (
    ScheduledGameContext,
    VenueContext,
    _fetch_venue_contexts,
    WeatherContext,
    _hour_key,
    augment_historical_weather_features,
    build_matchup_weather_context,
)


class WeatherServiceTests(unittest.TestCase):
    def test_build_matchup_weather_context_uses_forecast_hour(self) -> None:
        scheduled_game = ScheduledGameContext(
            game_pk=10,
            game_date="2026-04-10",
            scheduled_start_utc=pd.Timestamp("2026-04-10T23:05:00Z"),
            home_team="SF",
            away_team="NYY",
            venue_id=1,
        )
        venue = VenueContext(
            venue_id=1,
            venue_name="Oracle Park",
            latitude=37.7786,
            longitude=-122.3893,
            timezone="America/Los_Angeles",
            roof_type="Open",
        )

        def populate_forecast(*, venue: VenueContext, local_hours: list[pd.Timestamp], cache: dict[str, dict]) -> None:
            cache[_hour_key(venue.venue_id, local_hours[0])] = {
                "source": "forecast",
                "venue_name": venue.venue_name,
                "roof_type": venue.roof_type,
                "feature_values": {
                    "weather_temperature_f": 58.0,
                    "weather_apparent_temperature_f": 57.0,
                    "weather_relative_humidity_pct": 72.0,
                    "weather_precipitation_probability_pct": 12.0,
                    "weather_wind_speed_mph": 14.0,
                    "weather_wind_gusts_mph": 19.0,
                    "weather_venue_has_roof": 0.0,
                },
            }

        with (
            patch("k_machine.weather.service._find_scheduled_game", return_value=scheduled_game),
            patch("k_machine.weather.service._fetch_venue_contexts", return_value={1: venue}),
            patch("k_machine.weather.service._hourly_cache", return_value={}),
            patch("k_machine.weather.service._ensure_forecast_hourly_cache", side_effect=populate_forecast),
            patch("k_machine.weather.service._save_hourly_cache"),
            patch(
                "k_machine.weather.service.pd.Timestamp.now",
                return_value=pd.Timestamp("2026-04-07T12:00:00", tz=venue.timezone),
            ),
        ):
            context = build_matchup_weather_context(
                pitcher_team="SF",
                opponent_team="NYY",
                game_date=pd.Timestamp("2026-04-10"),
                home_start=True,
            )

        self.assertTrue(context.available)
        self.assertEqual(context.source, "forecast")
        self.assertEqual(context.venue_name, "Oracle Park")
        self.assertEqual(context.feature_values["weather_temperature_f"], 58.0)
        self.assertEqual(context.feature_values["weather_venue_has_roof"], 0.0)

    def test_build_matchup_weather_context_falls_back_to_climatology_when_forecast_is_missing(self) -> None:
        scheduled_game = ScheduledGameContext(
            game_pk=20,
            game_date="2026-05-10",
            scheduled_start_utc=pd.Timestamp("2026-05-10T23:10:00Z"),
            home_team="CHC",
            away_team="STL",
            venue_id=2,
        )
        venue = VenueContext(
            venue_id=2,
            venue_name="Wrigley Field",
            latitude=41.9484,
            longitude=-87.6553,
            timezone="America/Chicago",
            roof_type="Open",
        )

        def populate_history(*, venue: VenueContext, local_hours: list[pd.Timestamp], cache: dict[str, dict]) -> None:
            for index, local_hour in enumerate(local_hours, start=1):
                cache[_hour_key(venue.venue_id, local_hour)] = {
                    "source": "historical",
                    "venue_name": venue.venue_name,
                    "roof_type": venue.roof_type,
                    "feature_values": {
                        "weather_temperature_f": 60.0 + index,
                        "weather_apparent_temperature_f": 59.0 + index,
                        "weather_relative_humidity_pct": 65.0,
                        "weather_precipitation_probability_pct": 20.0,
                        "weather_wind_speed_mph": 11.0,
                        "weather_wind_gusts_mph": 16.0,
                        "weather_venue_has_roof": 0.0,
                    },
                }

        with (
            patch("k_machine.weather.service._find_scheduled_game", return_value=scheduled_game),
            patch("k_machine.weather.service._fetch_venue_contexts", return_value={2: venue}),
            patch("k_machine.weather.service._hourly_cache", return_value={}),
            patch("k_machine.weather.service._ensure_forecast_hourly_cache"),
            patch("k_machine.weather.service._ensure_historical_hourly_cache", side_effect=populate_history),
            patch("k_machine.weather.service._save_hourly_cache"),
            patch(
                "k_machine.weather.service.pd.Timestamp.now",
                return_value=pd.Timestamp("2026-04-07T12:00:00", tz=venue.timezone),
            ),
        ):
            context = build_matchup_weather_context(
                pitcher_team="CHC",
                opponent_team="STL",
                game_date=pd.Timestamp("2026-05-10"),
                home_start=True,
            )

        self.assertTrue(context.available)
        self.assertEqual(context.source, "climatology")
        self.assertAlmostEqual(context.feature_values["weather_temperature_f"], 62.0)

    def test_augment_historical_weather_features_merges_by_game_pk(self) -> None:
        starts = pd.DataFrame(
            [
                {"game_pk": 101, "game_date": pd.Timestamp("2026-04-05"), "home_team": "BOS", "pitcher": 1},
                {"game_pk": 101, "game_date": pd.Timestamp("2026-04-05"), "home_team": "BOS", "pitcher": 2},
                {"game_pk": 202, "game_date": pd.Timestamp("2026-04-06"), "home_team": "SEA", "pitcher": 3},
            ]
        )
        game_contexts = {
            101: ScheduledGameContext(
                game_pk=101,
                game_date="2026-04-05",
                scheduled_start_utc=pd.Timestamp("2026-04-05T23:10:00Z"),
                home_team="BOS",
                away_team="NYY",
                venue_id=11,
            ),
            202: ScheduledGameContext(
                game_pk=202,
                game_date="2026-04-06",
                scheduled_start_utc=pd.Timestamp("2026-04-06T20:10:00Z"),
                home_team="SEA",
                away_team="OAK",
                venue_id=22,
            ),
        }
        venues = {
            11: VenueContext(
                venue_id=11,
                venue_name="Fenway Park",
                latitude=42.3467,
                longitude=-71.0972,
                timezone="America/New_York",
                roof_type="Open",
            ),
            22: VenueContext(
                venue_id=22,
                venue_name="T-Mobile Park",
                latitude=47.5914,
                longitude=-122.3325,
                timezone="America/Los_Angeles",
                roof_type="Retractable Roof",
            ),
        }
        cache = {
            _hour_key(11, pd.Timestamp("2026-04-05 19:00:00")): {
                "source": "historical",
                "venue_name": "Fenway Park",
                "roof_type": "Open",
                "feature_values": {
                    "weather_temperature_f": 51.0,
                    "weather_apparent_temperature_f": 49.0,
                    "weather_relative_humidity_pct": 61.0,
                    "weather_precipitation_probability_pct": 5.0,
                    "weather_wind_speed_mph": 9.0,
                    "weather_wind_gusts_mph": 13.0,
                    "weather_venue_has_roof": 0.0,
                },
            },
            _hour_key(22, pd.Timestamp("2026-04-06 13:00:00")): {
                "source": "historical",
                "venue_name": "T-Mobile Park",
                "roof_type": "Retractable Roof",
                "feature_values": {
                    "weather_temperature_f": 57.0,
                    "weather_apparent_temperature_f": 56.0,
                    "weather_relative_humidity_pct": 70.0,
                    "weather_precipitation_probability_pct": 15.0,
                    "weather_wind_speed_mph": 6.0,
                    "weather_wind_gusts_mph": 10.0,
                    "weather_venue_has_roof": 1.0,
                },
            },
        }

        with (
            patch("k_machine.weather.service._schedule_game_contexts_for_dates", return_value=game_contexts),
            patch("k_machine.weather.service._fetch_venue_contexts", return_value=venues),
            patch("k_machine.weather.service._hourly_cache", return_value=cache),
            patch("k_machine.weather.service._ensure_historical_hourly_cache"),
            patch("k_machine.weather.service._save_hourly_cache"),
        ):
            augmented = augment_historical_weather_features(starts)

        self.assertEqual(len(augmented), 3)
        self.assertEqual(
            augmented.loc[augmented["game_pk"] == 101, "weather_temperature_f"].tolist(),
            [51.0, 51.0],
        )
        self.assertEqual(
            augmented.loc[augmented["game_pk"] == 202, "weather_venue_has_roof"].tolist(),
            [1.0],
        )

    def test_fetch_venue_contexts_infers_timezone_when_api_omits_it(self) -> None:
        venue_payload = {
            "venues": [
                {
                    "id": 2395,
                    "name": "Oracle Park",
                    "location": {
                        "city": "San Francisco",
                        "stateAbbrev": "CA",
                        "country": "USA",
                        "defaultCoordinates": {
                            "latitude": 37.778383,
                            "longitude": -122.389448,
                        },
                    },
                    "fieldInfo": {
                        "roofType": "Open",
                    },
                }
            ]
        }

        with (
            patch("k_machine.weather.service._venue_cache", return_value={}),
            patch("k_machine.weather.service._save_venue_cache"),
            patch("k_machine.weather.service._get_json_with_retries", return_value=venue_payload),
        ):
            venues = _fetch_venue_contexts([2395])

        self.assertIn(2395, venues)
        self.assertEqual(venues[2395].timezone, "America/Los_Angeles")
        self.assertEqual(venues[2395].roof_type, "Open")


if __name__ == "__main__":
    unittest.main()
