from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from k_machine.config import (
    BASELINE_FEATURES,
    BASELINE_TARGET,
    FEATURE_CATALOG,
    LINEUP_MATCHUP_FEATURES,
    WEATHER_FEATURES,
)
from k_machine.features.opponent import augment_opponent_features, build_opponent_feature_snapshot


def prepare_training_frame(starts: pd.DataFrame) -> pd.DataFrame:
    starts = augment_baseline_features(starts)
    columns = ["game_date", BASELINE_TARGET] + BASELINE_FEATURES
    missing = [column for column in columns if column not in starts.columns]
    if missing:
        raise KeyError(f"Starter table is missing required columns: {missing}")
    return starts.loc[:, columns].copy().sort_values("game_date")


def recency_sample_weights(
    dates: pd.Series,
    cutoff_date: pd.Timestamp,
    decay_constant_days: float,
    prior_season_discount: float = 1.0,
) -> np.ndarray:
    normalized_dates = pd.to_datetime(dates)
    normalized_cutoff = pd.to_datetime(cutoff_date)
    age_in_days = (normalized_cutoff - normalized_dates).dt.days.clip(lower=0)
    weights = np.exp(-age_in_days / decay_constant_days).to_numpy(dtype=float)
    if float(prior_season_discount) != 1.0:
        prior_season_mask = normalized_dates.dt.year.to_numpy(dtype=int) < int(normalized_cutoff.year)
        weights = np.where(prior_season_mask, weights * float(prior_season_discount), weights)
    return weights


def _mean_if_enough(series: pd.Series, min_count: int) -> float:
    if len(series) < min_count:
        return np.nan
    return float(series.mean())


def _max_if_enough(series: pd.Series, min_count: int) -> float:
    if len(series) < min_count:
        return np.nan
    return float(series.max())


def _compute_workload_stress(
    *,
    recent_pitch_count: float | int | None,
    current_days_rest: float | int | None,
) -> float:
    if pd.isna(recent_pitch_count) or pd.isna(current_days_rest):
        return np.nan
    return float(float(recent_pitch_count) / max(float(current_days_rest), 4.0))


def _estimate_expected_outs(
    *,
    recent_innings: float | int | None,
    recent_pitch_avg: float | int | None,
    recent_pitch_ceiling: float | int | None,
    removed_mid_inning_rate: float | int | None,
    recent_days_rest: float | int | None,
    current_days_rest: float | int | None,
    home_start: float | int | None,
) -> float:
    if pd.isna(recent_innings):
        return np.nan
    base_outs = float(recent_innings) * 3.0
    rest_adjustment = 0.0
    if not pd.isna(recent_days_rest) and not pd.isna(current_days_rest):
        rest_adjustment = float(np.clip(float(current_days_rest) - float(recent_days_rest), -4.0, 4.0) * 0.35)
    ceiling_adjustment = 0.0
    if not pd.isna(recent_pitch_avg) and not pd.isna(recent_pitch_ceiling):
        ceiling_adjustment = float(max(float(recent_pitch_ceiling) - float(recent_pitch_avg), 0.0) * 0.04)
    removal_penalty = 0.0 if pd.isna(removed_mid_inning_rate) else float(removed_mid_inning_rate) * 1.5
    home_bonus = 0.25 if int(home_start or 0) == 1 else 0.0
    expected_outs = base_outs + rest_adjustment + ceiling_adjustment + home_bonus - removal_penalty
    return float(np.clip(expected_outs, 6.0, 27.0))


def _match_team(team: str, available_teams: Iterable[str]) -> str:
    normalized = team.strip().upper()
    teams = sorted({str(value).upper() for value in available_teams if pd.notna(value)})
    if normalized in teams:
        return normalized
    raise ValueError(f"Unknown team '{team}'. Valid values include: {', '.join(teams[:10])} ...")


def resolve_pitcher_name(starts: pd.DataFrame, pitcher: str) -> str:
    names = pd.Series(sorted(starts["player_name"].dropna().unique()))
    raw_pitcher = pitcher.strip()
    pitcher_key = raw_pitcher.casefold()

    exact = names[names.str.casefold() == pitcher_key]
    if len(exact) == 1:
        return str(exact.iloc[0])

    if " " in raw_pitcher and "," not in raw_pitcher:
        pieces = raw_pitcher.split()
        alternate_key = f"{pieces[-1]}, {' '.join(pieces[:-1])}".casefold()
        exact_alternate = names[names.str.casefold() == alternate_key]
        if len(exact_alternate) == 1:
            return str(exact_alternate.iloc[0])

    contains = names[names.str.casefold().str.contains(pitcher_key, regex=False)]
    if len(contains) == 1:
        return str(contains.iloc[0])

    if len(contains) > 1:
        preview = ", ".join(contains.head(8).tolist())
        raise ValueError(f"Pitcher name '{pitcher}' is ambiguous. Matches: {preview}")

    raise ValueError(f"Pitcher '{pitcher}' was not found in the starter table.")


def _head_to_head_feature_names() -> list[str]:
    return [
        "pitcher_vs_opp_starts_last_365d",
        "pitcher_vs_opp_starts_last_730d",
        "pitcher_vs_opp_avg_strikeouts_last_365d",
        "pitcher_vs_opp_avg_strikeouts_last_730d",
        "pitcher_vs_opp_avg_k_rate_last_365d",
        "pitcher_vs_opp_avg_k_rate_last_730d",
        "pitcher_vs_opp_shrunk_strikeouts_last_365d",
        "pitcher_vs_opp_shrunk_strikeouts_last_730d",
        "pitcher_vs_opp_shrunk_k_rate_last_365d",
        "pitcher_vs_opp_shrunk_k_rate_last_730d",
        "pitcher_vs_opp_prev_strikeouts",
        "pitcher_vs_opp_days_since_last",
    ]


def _all_known_feature_names() -> list[str]:
    names: list[str] = []
    for group_features in FEATURE_CATALOG.values():
        for feature_name, _ in group_features:
            names.append(feature_name)
    return list(dict.fromkeys(names))


def _weighted_hand_rate(
    *,
    left_rate: float | int | None,
    right_rate: float | int | None,
    left_share: float | int | None,
    right_share: float | int | None,
) -> float:
    if pd.isna(left_share) and pd.isna(right_share):
        return np.nan
    if pd.isna(left_share):
        left_share = 1.0 - float(right_share)
    if pd.isna(right_share):
        right_share = 1.0 - float(left_share)
    if pd.isna(left_rate) or pd.isna(right_rate):
        return np.nan
    return float((float(left_rate) * float(left_share)) + (float(right_rate) * float(right_share)))


def _apply_handedness_matchup_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if {"home_start", "opp_home_k_rate_vs_hand", "opp_away_k_rate_vs_hand"}.issubset(frame.columns):
        frame["opp_location_k_rate_vs_hand"] = np.where(
            frame["home_start"] == 1,
            frame["opp_away_k_rate_vs_hand"],
            frame["opp_home_k_rate_vs_hand"],
        )
    if {
        "pitcher_k_rate_vs_lhh_last_5",
        "pitcher_k_rate_vs_rhh_last_5",
        "lineup_lefty_share",
        "lineup_righty_share",
    }.issubset(frame.columns):
        frame["matchup_weighted_pitcher_k_rate_last_5"] = [
            _weighted_hand_rate(
                left_rate=left_rate,
                right_rate=right_rate,
                left_share=left_share,
                right_share=right_share,
            )
            for left_rate, right_rate, left_share, right_share in zip(
                frame["pitcher_k_rate_vs_lhh_last_5"],
                frame["pitcher_k_rate_vs_rhh_last_5"],
                frame["lineup_lefty_share"],
                frame["lineup_righty_share"],
                strict=False,
            )
        ]
    return frame


def _apply_handedness_matchup_row(row: dict[str, float | int]) -> None:
    home_start = row.get("home_start")
    if pd.notna(home_start):
        if int(home_start) == 1:
            row["opp_location_k_rate_vs_hand"] = row.get("opp_away_k_rate_vs_hand", np.nan)
        else:
            row["opp_location_k_rate_vs_hand"] = row.get("opp_home_k_rate_vs_hand", np.nan)
    else:
        row.setdefault("opp_location_k_rate_vs_hand", np.nan)
    row["matchup_weighted_pitcher_k_rate_last_5"] = _weighted_hand_rate(
        left_rate=row.get("pitcher_k_rate_vs_lhh_last_5", np.nan),
        right_rate=row.get("pitcher_k_rate_vs_rhh_last_5", np.nan),
        left_share=row.get("lineup_lefty_share", np.nan),
        right_share=row.get("lineup_righty_share", np.nan),
    )


def _shrink_matchup_average(
    matchup_history: pd.DataFrame,
    pitcher_history: pd.DataFrame,
    *,
    value_column: str,
    prior_starts: float,
) -> float:
    if matchup_history.empty or pitcher_history.empty:
        return np.nan
    matchup_mean = _mean_if_enough(matchup_history[value_column], 1)
    pitcher_mean = _mean_if_enough(pitcher_history[value_column], 1)
    if np.isnan(matchup_mean) or np.isnan(pitcher_mean):
        return np.nan
    matchup_count = float(len(matchup_history))
    return float(
        ((matchup_count * matchup_mean) + (prior_starts * pitcher_mean))
        / (matchup_count + prior_starts)
    )


def _build_head_to_head_snapshot(
    history: pd.DataFrame,
    cutoff_date: pd.Timestamp,
    *,
    pitcher_history: pd.DataFrame | None = None,
) -> dict[str, float]:
    names = _head_to_head_feature_names()
    if history.empty:
        return {name: np.nan for name in names}

    overall_history = pitcher_history if pitcher_history is not None else history
    window_365 = history[history["game_date"] >= cutoff_date - pd.Timedelta(days=365)]
    window_730 = history[history["game_date"] >= cutoff_date - pd.Timedelta(days=730)]
    overall_window_365 = overall_history[overall_history["game_date"] >= cutoff_date - pd.Timedelta(days=365)]
    overall_window_730 = overall_history[overall_history["game_date"] >= cutoff_date - pd.Timedelta(days=730)]
    last_row = history.iloc[-1]
    return {
        "pitcher_vs_opp_starts_last_365d": float(len(window_365)),
        "pitcher_vs_opp_starts_last_730d": float(len(window_730)),
        "pitcher_vs_opp_avg_strikeouts_last_365d": _mean_if_enough(window_365["strikeouts"], 1),
        "pitcher_vs_opp_avg_strikeouts_last_730d": _mean_if_enough(window_730["strikeouts"], 1),
        "pitcher_vs_opp_avg_k_rate_last_365d": _mean_if_enough(window_365["pitcher_k_rate"], 1),
        "pitcher_vs_opp_avg_k_rate_last_730d": _mean_if_enough(window_730["pitcher_k_rate"], 1),
        "pitcher_vs_opp_shrunk_strikeouts_last_365d": _shrink_matchup_average(
            window_365,
            overall_window_365,
            value_column="strikeouts",
            prior_starts=3.0,
        ),
        "pitcher_vs_opp_shrunk_strikeouts_last_730d": _shrink_matchup_average(
            window_730,
            overall_window_730,
            value_column="strikeouts",
            prior_starts=5.0,
        ),
        "pitcher_vs_opp_shrunk_k_rate_last_365d": _shrink_matchup_average(
            window_365,
            overall_window_365,
            value_column="pitcher_k_rate",
            prior_starts=3.0,
        ),
        "pitcher_vs_opp_shrunk_k_rate_last_730d": _shrink_matchup_average(
            window_730,
            overall_window_730,
            value_column="pitcher_k_rate",
            prior_starts=5.0,
        ),
        "pitcher_vs_opp_prev_strikeouts": float(last_row["strikeouts"]),
        "pitcher_vs_opp_days_since_last": float((cutoff_date - last_row["game_date"]).days),
    }


def augment_baseline_features(starts: pd.DataFrame) -> pd.DataFrame:
    frame = starts.copy().sort_values(["pitcher", "batting_team", "game_date", "game_pk"]).reset_index(drop=True)

    rolling_pitcher_specs = [
        ("max_release_speed", [5]),
        ("lefty_batter_share", [5]),
        ("pitcher_k_rate_vs_lhh", [5]),
        ("pitcher_k_rate_vs_rhh", [5]),
        ("pitcher_pas_vs_lhh", [5]),
        ("pitcher_pas_vs_rhh", [5]),
        ("innings_pitched", [5]),
        ("strikeouts_per_inning", [5]),
        ("pitches_per_inning", [5]),
        ("pitches_per_batter", [5]),
        ("last_inning_reached", [5]),
        ("removed_mid_inning", [5]),
        ("days_rest", [5]),
        ("si_share", [5]),
        ("fc_share", [5]),
        ("cu_share", [5]),
        ("strikeouts", [10]),
        ("pitcher_k_rate", [10]),
        ("pas", [10]),
        ("pitches", [3, 5]),
    ]
    for base_column, windows in rolling_pitcher_specs:
        if base_column not in frame.columns:
            continue
        for window in windows:
            feature_name = f"pitcher_{base_column.removeprefix('pitcher_')}_last_{window}"
            if feature_name in frame.columns:
                continue
            min_periods = 2 if window <= 3 else 3
            frame[feature_name] = (
                frame.groupby("pitcher", group_keys=False)[base_column]
                .apply(lambda series: series.shift(1).rolling(window=window, min_periods=min_periods).mean())
            )
    if "pitches" in frame.columns and "pitcher_max_pitches_last_5" not in frame.columns:
        frame["pitcher_max_pitches_last_5"] = (
            frame.groupby("pitcher", group_keys=False)["pitches"]
            .apply(lambda series: series.shift(1).rolling(window=5, min_periods=3).max())
        )
    if {"pitcher_pitches_last_3", "days_rest"}.issubset(frame.columns):
        frame["pitcher_workload_stress_last_3"] = [
            _compute_workload_stress(recent_pitch_count=recent_pitch_count, current_days_rest=days_rest)
            for recent_pitch_count, days_rest in zip(frame["pitcher_pitches_last_3"], frame["days_rest"])
        ]
    if {
        "pitcher_innings_pitched_last_5",
        "pitcher_pitches_last_5",
        "pitcher_max_pitches_last_5",
        "pitcher_removed_mid_inning_last_5",
        "pitcher_days_rest_last_5",
        "days_rest",
        "home_start",
    }.issubset(frame.columns):
        frame["pitcher_removed_mid_inning_rate_last_5"] = frame["pitcher_removed_mid_inning_last_5"]
        frame["pitcher_expected_outs_last_5"] = [
            _estimate_expected_outs(
                recent_innings=recent_innings,
                recent_pitch_avg=recent_pitch_avg,
                recent_pitch_ceiling=recent_pitch_ceiling,
                removed_mid_inning_rate=removed_mid_inning_rate,
                recent_days_rest=recent_days_rest,
                current_days_rest=current_days_rest,
                home_start=home_start,
            )
            for recent_innings, recent_pitch_avg, recent_pitch_ceiling, removed_mid_inning_rate, recent_days_rest, current_days_rest, home_start in zip(
                frame["pitcher_innings_pitched_last_5"],
                frame["pitcher_pitches_last_5"],
                frame["pitcher_max_pitches_last_5"],
                frame["pitcher_removed_mid_inning_rate_last_5"],
                frame["pitcher_days_rest_last_5"],
                frame["days_rest"],
                frame["home_start"],
            )
        ]

    frame = augment_opponent_features(frame)

    feature_names = _head_to_head_feature_names()
    missing_head_to_head = [name for name in feature_names if name not in frame.columns]
    for feature_name in missing_head_to_head:
        frame[feature_name] = np.nan

    if missing_head_to_head:
        grouped = frame.groupby("pitcher", sort=False)
        for _, group in grouped:
            group = group.sort_values(["game_date", "game_pk"])
            prior_pitcher_rows: list[int] = []
            matchup_rows_by_team: dict[str, list[int]] = {}
            for row_index in group.index:
                cutoff_date = pd.Timestamp(frame.at[row_index, "game_date"])
                batting_team = str(frame.at[row_index, "batting_team"])
                prior_history = frame.loc[matchup_rows_by_team.get(batting_team, [])]
                pitcher_history = frame.loc[prior_pitcher_rows]
                snapshot = _build_head_to_head_snapshot(
                    prior_history,
                    cutoff_date,
                    pitcher_history=pitcher_history,
                )
                for feature_name, value in snapshot.items():
                    frame.at[row_index, feature_name] = value
                prior_pitcher_rows.append(row_index)
                matchup_rows_by_team.setdefault(batting_team, []).append(row_index)

    for feature_name in LINEUP_MATCHUP_FEATURES:
        if feature_name not in frame.columns:
            frame[feature_name] = np.nan
    if any(feature_name not in frame.columns for feature_name in WEATHER_FEATURES):
        from k_machine.weather.service import augment_historical_weather_features

        frame = augment_historical_weather_features(frame)
    for feature_name in WEATHER_FEATURES:
        if feature_name not in frame.columns:
            frame[feature_name] = np.nan
    return _apply_handedness_matchup_frame(frame)


def _apply_lineup_overrides(
    row: dict[str, float | int],
    lineup_matchup_overrides: dict[str, float] | None,
) -> None:
    for feature_name in LINEUP_MATCHUP_FEATURES:
        row.setdefault(feature_name, np.nan)
    if not lineup_matchup_overrides:
        return
    for feature_name in LINEUP_MATCHUP_FEATURES:
        if feature_name in lineup_matchup_overrides:
            row[feature_name] = float(lineup_matchup_overrides[feature_name])


def _apply_weather_overrides(
    row: dict[str, float | int],
    weather_matchup_overrides: dict[str, float] | None,
) -> None:
    for feature_name in WEATHER_FEATURES:
        row.setdefault(feature_name, np.nan)
    if not weather_matchup_overrides:
        return
    for feature_name in WEATHER_FEATURES:
        if feature_name in weather_matchup_overrides:
            row[feature_name] = float(weather_matchup_overrides[feature_name])


def build_prediction_feature_row(
    starts: pd.DataFrame,
    pitcher: str,
    opponent_team: str,
    cutoff_date: pd.Timestamp,
    home_start: int,
    pitcher_hand: str | None = None,
    lineup_matchup_overrides: dict[str, float] | None = None,
    weather_matchup_overrides: dict[str, float] | None = None,
) -> pd.DataFrame:
    normalized_team = _match_team(opponent_team, starts["batting_team"])
    resolved_pitcher = resolve_pitcher_name(starts, pitcher)

    history = starts[
        (starts["player_name"] == resolved_pitcher)
        & (starts["game_date"] < cutoff_date)
    ].sort_values("game_date")
    opponent_history = starts[
        (starts["batting_team"] == normalized_team)
        & (starts["game_date"] < cutoff_date)
    ].sort_values("game_date")
    if opponent_history.empty:
        raise ValueError(f"No opponent history found for team '{normalized_team}'.")

    if history.empty:
        if not pitcher_hand:
            raise ValueError(f"No starts found for '{resolved_pitcher}' before {cutoff_date.date()}.")
        row = {feature_name: np.nan for feature_name in _all_known_feature_names()}
        row.update(
            {
                "home_start": int(home_start),
                "month": int(cutoff_date.month),
                "pitcher_start_number": 1.0,
            }
        )
        row.update(build_opponent_feature_snapshot(opponent_history, pitcher_hand=str(pitcher_hand)))
        row.update(
            _build_head_to_head_snapshot(
                pd.DataFrame(columns=starts.columns),
                cutoff_date,
                pitcher_history=pd.DataFrame(columns=starts.columns),
            )
        )
        _apply_lineup_overrides(row, lineup_matchup_overrides)
        _apply_weather_overrides(row, weather_matchup_overrides)
        _apply_handedness_matchup_row(row)
        return pd.DataFrame([row])

    last_pitcher_row = history.iloc[-1]
    pitcher_last_3 = history.tail(3)
    pitcher_last_5 = history.tail(5)
    pitcher_last_10 = history.tail(10)
    p_throws = str(last_pitcher_row["p_throws"])
    matchup_history = history[history["batting_team"] == normalized_team]

    row = {
        "home_start": int(home_start),
        "month": int(cutoff_date.month),
        "days_rest": float((cutoff_date - history["game_date"].max()).days),
        "pitcher_start_number": float(len(history) + 1),
        "prev_start_strikeouts": float(last_pitcher_row["strikeouts"]),
        "pitcher_strikeouts_last_3": _mean_if_enough(pitcher_last_3["strikeouts"], 2),
        "pitcher_strikeouts_last_5": _mean_if_enough(pitcher_last_5["strikeouts"], 3),
        "pitcher_k_rate_last_5": _mean_if_enough(pitcher_last_5["pitcher_k_rate"], 3),
        "pitcher_k_minus_bb_rate_last_5": _mean_if_enough(
            pitcher_last_5["pitcher_k_minus_bb_rate"], 3
        ),
        "pitcher_pas_last_5": _mean_if_enough(pitcher_last_5["pas"], 3),
        "pitcher_pitches_last_5": _mean_if_enough(pitcher_last_5["pitches"], 3),
        "pitcher_strikeouts_last_10": _mean_if_enough(pitcher_last_10["strikeouts"], 3),
        "pitcher_k_rate_last_10": _mean_if_enough(pitcher_last_10["pitcher_k_rate"], 3),
        "pitcher_pas_last_10": _mean_if_enough(pitcher_last_10["pas"], 3),
        "pitcher_whiff_rate_last_5": _mean_if_enough(pitcher_last_5["whiff_rate"], 3),
        "pitcher_csw_rate_last_5": _mean_if_enough(pitcher_last_5["csw_rate"], 3),
        "pitcher_zone_rate_last_5": _mean_if_enough(pitcher_last_5["zone_rate"], 3),
        "pitcher_innings_pitched_last_5": _mean_if_enough(pitcher_last_5["innings_pitched"], 3),
        "pitcher_strikeouts_per_inning_last_5": _mean_if_enough(
            pitcher_last_5["strikeouts_per_inning"], 3
        ),
        "pitcher_pitches_per_inning_last_5": _mean_if_enough(
            pitcher_last_5["pitches_per_inning"], 3
        ),
        "pitcher_pitches_per_batter_last_5": _mean_if_enough(
            pitcher_last_5["pitches_per_batter"], 3
        ),
        "pitcher_last_inning_reached_last_5": _mean_if_enough(
            pitcher_last_5["last_inning_reached"], 3
        ),
        "pitcher_max_pitches_last_5": _max_if_enough(pitcher_last_5["pitches"], 3),
        "pitcher_removed_mid_inning_rate_last_5": _mean_if_enough(
            pitcher_last_5["removed_mid_inning"], 3
        ),
        "pitcher_first_pitch_strike_rate_last_5": _mean_if_enough(
            pitcher_last_5["first_pitch_strike_rate"], 3
        ),
        "pitcher_avg_release_speed_last_5": _mean_if_enough(
            pitcher_last_5["avg_release_speed"], 3
        ),
        "pitcher_avg_spin_rate_last_5": _mean_if_enough(pitcher_last_5["avg_spin_rate"], 3),
        "pitcher_max_release_speed_last_5": _mean_if_enough(
            pitcher_last_5["max_release_speed"], 3
        ),
        "pitcher_lefty_batter_share_last_5": _mean_if_enough(
            pitcher_last_5["lefty_batter_share"], 3
        ),
        "pitcher_k_rate_vs_lhh_last_5": _mean_if_enough(pitcher_last_5["pitcher_k_rate_vs_lhh"], 3),
        "pitcher_k_rate_vs_rhh_last_5": _mean_if_enough(pitcher_last_5["pitcher_k_rate_vs_rhh"], 3),
        "pitcher_pas_vs_lhh_last_5": _mean_if_enough(pitcher_last_5["pitcher_pas_vs_lhh"], 3),
        "pitcher_pas_vs_rhh_last_5": _mean_if_enough(pitcher_last_5["pitcher_pas_vs_rhh"], 3),
        "pitcher_ff_share_last_5": _mean_if_enough(pitcher_last_5["ff_share"], 3),
        "pitcher_si_share_last_5": _mean_if_enough(pitcher_last_5["si_share"], 3),
        "pitcher_fc_share_last_5": _mean_if_enough(pitcher_last_5["fc_share"], 3),
        "pitcher_sl_share_last_5": _mean_if_enough(pitcher_last_5["sl_share"], 3),
        "pitcher_cu_share_last_5": _mean_if_enough(pitcher_last_5["cu_share"], 3),
        "pitcher_ch_share_last_5": _mean_if_enough(pitcher_last_5["ch_share"], 3),
    }
    pitcher_days_rest_last_5 = _mean_if_enough(pitcher_last_5["days_rest"], 3)
    row["pitcher_workload_stress_last_3"] = _compute_workload_stress(
        recent_pitch_count=_mean_if_enough(pitcher_last_3["pitches"], 2),
        current_days_rest=row["days_rest"],
    )
    row["pitcher_expected_outs_last_5"] = _estimate_expected_outs(
        recent_innings=row["pitcher_innings_pitched_last_5"],
        recent_pitch_avg=row["pitcher_pitches_last_5"],
        recent_pitch_ceiling=row["pitcher_max_pitches_last_5"],
        removed_mid_inning_rate=row["pitcher_removed_mid_inning_rate_last_5"],
        recent_days_rest=pitcher_days_rest_last_5,
        current_days_rest=row["days_rest"],
        home_start=row["home_start"],
    )
    row.update(build_opponent_feature_snapshot(opponent_history, pitcher_hand=p_throws))
    row.update(
        _build_head_to_head_snapshot(
            matchup_history,
            cutoff_date,
            pitcher_history=history,
        )
    )
    _apply_lineup_overrides(row, lineup_matchup_overrides)
    _apply_weather_overrides(row, weather_matchup_overrides)
    _apply_handedness_matchup_row(row)
    return pd.DataFrame([row])
