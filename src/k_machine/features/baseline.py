from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from k_machine.config import BASELINE_FEATURES, BASELINE_TARGET, LINEUP_MATCHUP_FEATURES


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
) -> np.ndarray:
    age_in_days = (cutoff_date - pd.to_datetime(dates)).dt.days.clip(lower=0)
    return np.exp(-age_in_days / decay_constant_days).to_numpy(dtype=float)


def _mean_if_enough(series: pd.Series, min_count: int) -> float:
    if len(series) < min_count:
        return np.nan
    return float(series.mean())


def _rate_if_enough(numerator: pd.Series, denominator: pd.Series, min_count: int) -> float:
    if len(numerator) < min_count or float(denominator.sum()) == 0.0:
        return np.nan
    return float(numerator.sum() / denominator.sum())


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
        "pitcher_vs_opp_prev_strikeouts",
        "pitcher_vs_opp_days_since_last",
    ]


def _build_head_to_head_snapshot(history: pd.DataFrame, cutoff_date: pd.Timestamp) -> dict[str, float]:
    names = _head_to_head_feature_names()
    if history.empty:
        return {name: np.nan for name in names}

    window_365 = history[history["game_date"] >= cutoff_date - pd.Timedelta(days=365)]
    window_730 = history[history["game_date"] >= cutoff_date - pd.Timedelta(days=730)]
    last_row = history.iloc[-1]
    return {
        "pitcher_vs_opp_starts_last_365d": float(len(window_365)),
        "pitcher_vs_opp_starts_last_730d": float(len(window_730)),
        "pitcher_vs_opp_avg_strikeouts_last_365d": _mean_if_enough(window_365["strikeouts"], 1),
        "pitcher_vs_opp_avg_strikeouts_last_730d": _mean_if_enough(window_730["strikeouts"], 1),
        "pitcher_vs_opp_avg_k_rate_last_365d": _mean_if_enough(window_365["pitcher_k_rate"], 1),
        "pitcher_vs_opp_avg_k_rate_last_730d": _mean_if_enough(window_730["pitcher_k_rate"], 1),
        "pitcher_vs_opp_prev_strikeouts": float(last_row["strikeouts"]),
        "pitcher_vs_opp_days_since_last": float((cutoff_date - last_row["game_date"]).days),
    }


def augment_baseline_features(starts: pd.DataFrame) -> pd.DataFrame:
    frame = starts.copy().sort_values(["pitcher", "batting_team", "game_date", "game_pk"]).reset_index(drop=True)

    rolling_pitcher_specs = [
        ("max_release_speed", [5]),
        ("lefty_batter_share", [5]),
        ("si_share", [5]),
        ("fc_share", [5]),
        ("cu_share", [5]),
        ("strikeouts", [10]),
        ("pitcher_k_rate", [10]),
        ("pas", [10]),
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

    if "opp_strikeouts_last_10" not in frame.columns:
        frame["opp_strikeouts_last_10"] = (
            frame.groupby("batting_team", group_keys=False)["strikeouts"]
            .apply(lambda series: series.shift(1).rolling(window=10, min_periods=3).mean())
        )
    if "opp_k_rate_last_10" not in frame.columns:
        opp_strikeouts_sum = (
            frame.groupby("batting_team", group_keys=False)["strikeouts"]
            .apply(lambda series: series.shift(1).rolling(window=10, min_periods=3).sum())
        )
        opp_pas_sum = (
            frame.groupby("batting_team", group_keys=False)["pas"]
            .apply(lambda series: series.shift(1).rolling(window=10, min_periods=3).sum())
        )
        frame["opp_k_rate_last_10"] = np.where(opp_pas_sum > 0, opp_strikeouts_sum / opp_pas_sum, np.nan)

    if "opp_strikeouts_vs_hand_last_10" not in frame.columns:
        frame["opp_strikeouts_vs_hand_last_10"] = (
            frame.groupby(["batting_team", "p_throws"], group_keys=False)["strikeouts"]
            .apply(lambda series: series.shift(1).rolling(window=10, min_periods=3).mean())
        )
    if "opp_k_rate_vs_hand_last_10" not in frame.columns:
        opp_vs_hand_strikeouts_sum = (
            frame.groupby(["batting_team", "p_throws"], group_keys=False)["strikeouts"]
            .apply(lambda series: series.shift(1).rolling(window=10, min_periods=3).sum())
        )
        opp_vs_hand_pas_sum = (
            frame.groupby(["batting_team", "p_throws"], group_keys=False)["pas"]
            .apply(lambda series: series.shift(1).rolling(window=10, min_periods=3).sum())
        )
        frame["opp_k_rate_vs_hand_last_10"] = np.where(
            opp_vs_hand_pas_sum > 0,
            opp_vs_hand_strikeouts_sum / opp_vs_hand_pas_sum,
            np.nan,
        )

    feature_names = _head_to_head_feature_names()
    missing_head_to_head = [name for name in feature_names if name not in frame.columns]
    for feature_name in missing_head_to_head:
        frame[feature_name] = np.nan

    if missing_head_to_head:
        grouped = frame.groupby(["pitcher", "batting_team"], sort=False)
        for _, group in grouped:
            group = group.sort_values(["game_date", "game_pk"])
            prior_rows: list[int] = []
            for row_index in group.index:
                cutoff_date = pd.Timestamp(frame.at[row_index, "game_date"])
                prior_history = frame.loc[prior_rows]
                snapshot = _build_head_to_head_snapshot(prior_history, cutoff_date)
                for feature_name, value in snapshot.items():
                    frame.at[row_index, feature_name] = value
                prior_rows.append(row_index)

    for feature_name in LINEUP_MATCHUP_FEATURES:
        if feature_name not in frame.columns:
            frame[feature_name] = np.nan
    return frame


def build_prediction_feature_row(
    starts: pd.DataFrame,
    pitcher: str,
    opponent_team: str,
    cutoff_date: pd.Timestamp,
    home_start: int,
    lineup_matchup_overrides: dict[str, float] | None = None,
) -> pd.DataFrame:
    normalized_team = _match_team(opponent_team, starts["batting_team"])
    resolved_pitcher = resolve_pitcher_name(starts, pitcher)

    history = starts[
        (starts["player_name"] == resolved_pitcher)
        & (starts["game_date"] < cutoff_date)
    ].sort_values("game_date")
    if history.empty:
        raise ValueError(f"No starts found for '{resolved_pitcher}' before {cutoff_date.date()}.")

    last_pitcher_row = history.iloc[-1]
    pitcher_last_3 = history.tail(3)
    pitcher_last_5 = history.tail(5)
    pitcher_last_10 = history.tail(10)
    p_throws = str(last_pitcher_row["p_throws"])

    opponent_history = starts[
        (starts["batting_team"] == normalized_team)
        & (starts["game_date"] < cutoff_date)
    ].sort_values("game_date")
    if opponent_history.empty:
        raise ValueError(f"No opponent history found for team '{normalized_team}'.")

    opponent_history_vs_hand = opponent_history[opponent_history["p_throws"] == p_throws]
    opponent_last_5 = opponent_history.tail(5)
    opponent_last_10 = opponent_history.tail(10)
    opponent_vs_hand_last_5 = opponent_history_vs_hand.tail(5)
    opponent_vs_hand_last_10 = opponent_history_vs_hand.tail(10)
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
        "pitcher_ff_share_last_5": _mean_if_enough(pitcher_last_5["ff_share"], 3),
        "pitcher_si_share_last_5": _mean_if_enough(pitcher_last_5["si_share"], 3),
        "pitcher_fc_share_last_5": _mean_if_enough(pitcher_last_5["fc_share"], 3),
        "pitcher_sl_share_last_5": _mean_if_enough(pitcher_last_5["sl_share"], 3),
        "pitcher_cu_share_last_5": _mean_if_enough(pitcher_last_5["cu_share"], 3),
        "pitcher_ch_share_last_5": _mean_if_enough(pitcher_last_5["ch_share"], 3),
        "opp_strikeouts_vs_hand_last_5": _mean_if_enough(
            opponent_vs_hand_last_5["strikeouts"], 3
        ),
        "opp_k_rate_vs_hand_last_5": _rate_if_enough(
            opponent_vs_hand_last_5["strikeouts"],
            opponent_vs_hand_last_5["pas"],
            3,
        ),
        "opp_whiff_rate_vs_hand_last_5": _mean_if_enough(
            opponent_vs_hand_last_5["whiff_rate"], 3
        ),
        "opp_csw_rate_vs_hand_last_5": _mean_if_enough(opponent_vs_hand_last_5["csw_rate"], 3),
        "opp_first_pitch_strike_rate_vs_hand_last_5": _mean_if_enough(
            opponent_vs_hand_last_5["first_pitch_strike_rate"], 3
        ),
        "opp_pas_vs_hand_last_5": _mean_if_enough(opponent_vs_hand_last_5["pas"], 3),
        "opp_pitcher_k_rate_vs_hand_last_5": _mean_if_enough(
            opponent_vs_hand_last_5["pitcher_k_rate"], 3
        ),
        "opp_strikeouts_last_5": _mean_if_enough(opponent_last_5["strikeouts"], 3),
        "opp_k_rate_last_5": _rate_if_enough(opponent_last_5["strikeouts"], opponent_last_5["pas"], 3),
        "opp_whiff_rate_last_5": _mean_if_enough(opponent_last_5["whiff_rate"], 3),
        "opp_csw_rate_last_5": _mean_if_enough(opponent_last_5["csw_rate"], 3),
        "opp_first_pitch_strike_rate_last_5": _mean_if_enough(
            opponent_last_5["first_pitch_strike_rate"], 3
        ),
        "opp_pas_last_5": _mean_if_enough(opponent_last_5["pas"], 3),
        "opp_pitcher_k_rate_last_5": _mean_if_enough(opponent_last_5["pitcher_k_rate"], 3),
        "opp_strikeouts_last_10": _mean_if_enough(opponent_last_10["strikeouts"], 3),
        "opp_k_rate_last_10": _rate_if_enough(opponent_last_10["strikeouts"], opponent_last_10["pas"], 3),
        "opp_strikeouts_vs_hand_last_10": _mean_if_enough(
            opponent_vs_hand_last_10["strikeouts"], 3
        ),
        "opp_k_rate_vs_hand_last_10": _rate_if_enough(
            opponent_vs_hand_last_10["strikeouts"],
            opponent_vs_hand_last_10["pas"],
            3,
        ),
    }
    row.update(_build_head_to_head_snapshot(matchup_history, cutoff_date))
    row.update({feature_name: np.nan for feature_name in LINEUP_MATCHUP_FEATURES})
    if lineup_matchup_overrides:
        for feature_name in LINEUP_MATCHUP_FEATURES:
            if feature_name in lineup_matchup_overrides:
                row[feature_name] = float(lineup_matchup_overrides[feature_name])
    return pd.DataFrame([row])
