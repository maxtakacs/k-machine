from __future__ import annotations

from collections import defaultdict, deque
from typing import Iterable

import numpy as np
import pandas as pd


ROLLING_WINDOWS: dict[int, int] = {
    5: 3,
    10: 5,
}
SPLIT_MIN_GAMES = 8
SPLIT_MIN_GAMES_VS_HAND = 5

ROLLING_MEAN_COLUMNS = (
    "strikeouts",
    "pas",
    "whiff_rate",
    "csw_rate",
    "first_pitch_strike_rate",
    "pitcher_k_rate",
)
ROLLING_RATE_FEATURES = (
    "opp_k_rate_last_5",
    "opp_k_rate_last_10",
    "opp_k_rate_vs_hand_last_5",
    "opp_k_rate_vs_hand_last_10",
)
SPLIT_FEATURES = (
    "opp_home_games",
    "opp_home_strikeouts",
    "opp_home_pas",
    "opp_home_k_rate",
    "opp_home_games_vs_hand",
    "opp_home_strikeouts_vs_hand",
    "opp_home_pas_vs_hand",
    "opp_home_k_rate_vs_hand",
    "opp_away_games",
    "opp_away_strikeouts",
    "opp_away_pas",
    "opp_away_k_rate",
    "opp_away_games_vs_hand",
    "opp_away_strikeouts_vs_hand",
    "opp_away_pas_vs_hand",
    "opp_away_k_rate_vs_hand",
)


def opponent_feature_names() -> list[str]:
    names: list[str] = []
    for window in sorted(ROLLING_WINDOWS):
        for column in ROLLING_MEAN_COLUMNS:
            names.append(f"opp_{column}_last_{window}")
            names.append(f"opp_{column}_vs_hand_last_{window}")
    names.extend(ROLLING_RATE_FEATURES)
    names.extend(SPLIT_FEATURES)
    return names


def required_opponent_columns() -> list[str]:
    return [
        "batting_team",
        "game_date",
        "game_pk",
        "home_start",
        "p_throws",
        "strikeouts",
        "pas",
        "whiff_rate",
        "csw_rate",
        "first_pitch_strike_rate",
        "pitcher_k_rate",
    ]


def _mean_if_enough(values: Iterable[float], min_count: int) -> float:
    series = pd.Series(list(values), dtype=float).dropna()
    if len(series) < min_count:
        return np.nan
    return float(series.mean())


def _rate_if_enough(
    strikeouts: Iterable[float],
    plate_appearances: Iterable[float],
    min_count: int,
) -> float:
    strikeout_series = pd.Series(list(strikeouts), dtype=float).dropna()
    plate_appearance_series = pd.Series(list(plate_appearances), dtype=float).dropna()
    if len(strikeout_series) < min_count or len(plate_appearance_series) < min_count:
        return np.nan
    denominator = float(plate_appearance_series.sum())
    if denominator <= 0.0:
        return np.nan
    return float(strikeout_series.sum() / denominator)


def _empty_split_bucket() -> dict[str, float]:
    return {
        "games": 0.0,
        "strikeouts": 0.0,
        "pas": 0.0,
    }


def _bucket_snapshot(bucket: dict[str, float], *, min_games: int) -> tuple[float, float, float, float]:
    games = float(bucket["games"])
    strikeouts = float(bucket["strikeouts"])
    pas = float(bucket["pas"])
    k_rate = np.nan
    if games >= min_games and pas > 0.0:
        k_rate = strikeouts / pas
    return games, strikeouts, pas, float(k_rate) if pd.notna(k_rate) else np.nan


def _row_payload(row: pd.Series) -> dict[str, float | str]:
    return {
        "strikeouts": float(row["strikeouts"]),
        "pas": float(row["pas"]),
        "whiff_rate": float(row["whiff_rate"]) if pd.notna(row["whiff_rate"]) else np.nan,
        "csw_rate": float(row["csw_rate"]) if pd.notna(row["csw_rate"]) else np.nan,
        "first_pitch_strike_rate": float(row["first_pitch_strike_rate"])
        if pd.notna(row["first_pitch_strike_rate"])
        else np.nan,
        "pitcher_k_rate": float(row["pitcher_k_rate"]) if pd.notna(row["pitcher_k_rate"]) else np.nan,
        "p_throws": str(row["p_throws"]),
        "opponent_home": int(1 - int(row["home_start"])),
    }


def _window_snapshot(rows: list[dict[str, float | str]], *, window: int, suffix: str) -> dict[str, float]:
    min_games = ROLLING_WINDOWS[window]
    sample = rows[-window:]
    return {
        f"opp_strikeouts{suffix}_last_{window}": _mean_if_enough(
            (row["strikeouts"] for row in sample),
            min_games,
        ),
        f"opp_pas{suffix}_last_{window}": _mean_if_enough((row["pas"] for row in sample), min_games),
        f"opp_k_rate{suffix}_last_{window}": _rate_if_enough(
            (row["strikeouts"] for row in sample),
            (row["pas"] for row in sample),
            min_games,
        ),
        f"opp_whiff_rate{suffix}_last_{window}": _mean_if_enough(
            (row["whiff_rate"] for row in sample),
            min_games,
        ),
        f"opp_csw_rate{suffix}_last_{window}": _mean_if_enough(
            (row["csw_rate"] for row in sample),
            min_games,
        ),
        f"opp_first_pitch_strike_rate{suffix}_last_{window}": _mean_if_enough(
            (row["first_pitch_strike_rate"] for row in sample),
            min_games,
        ),
        f"opp_pitcher_k_rate{suffix}_last_{window}": _mean_if_enough(
            (row["pitcher_k_rate"] for row in sample),
            min_games,
        ),
    }


def _split_snapshot(
    overall_buckets: dict[str, dict[str, float]],
    vs_hand_buckets: dict[tuple[str, str], dict[str, float]],
    pitcher_hand: str,
) -> dict[str, float]:
    features: dict[str, float] = {}
    for location in ("home", "away"):
        games, strikeouts, pas, k_rate = _bucket_snapshot(
            overall_buckets[location],
            min_games=SPLIT_MIN_GAMES,
        )
        features[f"opp_{location}_games"] = games
        features[f"opp_{location}_strikeouts"] = strikeouts
        features[f"opp_{location}_pas"] = pas
        features[f"opp_{location}_k_rate"] = k_rate

        vs_hand_games, vs_hand_strikeouts, vs_hand_pas, vs_hand_k_rate = _bucket_snapshot(
            vs_hand_buckets[(location, pitcher_hand)],
            min_games=SPLIT_MIN_GAMES_VS_HAND,
        )
        features[f"opp_{location}_games_vs_hand"] = vs_hand_games
        features[f"opp_{location}_strikeouts_vs_hand"] = vs_hand_strikeouts
        features[f"opp_{location}_pas_vs_hand"] = vs_hand_pas
        features[f"opp_{location}_k_rate_vs_hand"] = vs_hand_k_rate
    return features


def augment_opponent_features(starts: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in required_opponent_columns() if column not in starts.columns]
    if missing:
        raise KeyError(f"Starter table is missing required opponent columns: {missing}")

    frame = starts.copy().sort_values(["batting_team", "game_date", "game_pk", "pitcher"]).reset_index(drop=True)
    for feature_name in opponent_feature_names():
        frame[feature_name] = np.nan

    for _, group in frame.groupby("batting_team", sort=False):
        overall_history: deque[dict[str, float | str]] = deque(maxlen=max(ROLLING_WINDOWS))
        vs_hand_history: dict[str, deque[dict[str, float | str]]] = defaultdict(
            lambda: deque(maxlen=max(ROLLING_WINDOWS))
        )
        split_buckets = {
            "home": _empty_split_bucket(),
            "away": _empty_split_bucket(),
        }
        split_buckets_vs_hand: dict[tuple[str, str], dict[str, float]] = defaultdict(_empty_split_bucket)

        for row_index in group.index:
            pitcher_hand = str(frame.at[row_index, "p_throws"])
            snapshot: dict[str, float] = {}
            overall_rows = list(overall_history)
            hand_rows = list(vs_hand_history[pitcher_hand])
            for window in ROLLING_WINDOWS:
                snapshot.update(_window_snapshot(overall_rows, window=window, suffix=""))
                snapshot.update(_window_snapshot(hand_rows, window=window, suffix="_vs_hand"))
            snapshot.update(_split_snapshot(split_buckets, split_buckets_vs_hand, pitcher_hand))
            for feature_name, value in snapshot.items():
                frame.at[row_index, feature_name] = value

            payload = _row_payload(frame.loc[row_index])
            overall_history.append(payload)
            vs_hand_history[pitcher_hand].append(payload)
            location = "home" if int(payload["opponent_home"]) == 1 else "away"
            split_bucket = split_buckets[location]
            split_bucket["games"] += 1.0
            split_bucket["strikeouts"] += float(payload["strikeouts"])
            split_bucket["pas"] += float(payload["pas"])

            hand_split_bucket = split_buckets_vs_hand[(location, pitcher_hand)]
            hand_split_bucket["games"] += 1.0
            hand_split_bucket["strikeouts"] += float(payload["strikeouts"])
            hand_split_bucket["pas"] += float(payload["pas"])

    return frame


def build_opponent_feature_snapshot(
    opponent_history: pd.DataFrame,
    pitcher_hand: str,
) -> dict[str, float]:
    features = {feature_name: np.nan for feature_name in opponent_feature_names()}
    if opponent_history.empty:
        return features

    history = opponent_history.copy().sort_values(["game_date", "game_pk"])
    if "opponent_home" not in history.columns:
        history["opponent_home"] = 1 - history["home_start"].astype(int)

    payload_rows = [_row_payload(row) for _, row in history.iterrows()]
    hand_rows = [row for row in payload_rows if str(row["p_throws"]) == pitcher_hand]
    for window in ROLLING_WINDOWS:
        features.update(_window_snapshot(payload_rows, window=window, suffix=""))
        features.update(_window_snapshot(hand_rows, window=window, suffix="_vs_hand"))

    split_buckets = {
        "home": _empty_split_bucket(),
        "away": _empty_split_bucket(),
    }
    split_buckets_vs_hand: dict[tuple[str, str], dict[str, float]] = defaultdict(_empty_split_bucket)
    for payload in payload_rows:
        location = "home" if int(payload["opponent_home"]) == 1 else "away"
        split_bucket = split_buckets[location]
        split_bucket["games"] += 1.0
        split_bucket["strikeouts"] += float(payload["strikeouts"])
        split_bucket["pas"] += float(payload["pas"])

        hand_split_bucket = split_buckets_vs_hand[(location, str(payload["p_throws"]))]
        hand_split_bucket["games"] += 1.0
        hand_split_bucket["strikeouts"] += float(payload["strikeouts"])
        hand_split_bucket["pas"] += float(payload["pas"])
    features.update(_split_snapshot(split_buckets, split_buckets_vs_hand, pitcher_hand))
    return features
