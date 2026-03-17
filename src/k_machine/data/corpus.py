from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from k_machine.config import CORPUS_METADATA_PATH, OUTPUT_DIR, RAW_DATA_DIR, ROOT, STARTER_TABLE_PATH


CACHE_DIR = ROOT / ".pybaseball" / "cache"
MPLCONFIGDIR = ROOT / ".mplconfig"
MONTHLY_CACHE_DIR = RAW_DATA_DIR / "statcast_monthly"

for directory in [RAW_DATA_DIR, OUTPUT_DIR, CACHE_DIR, MPLCONFIGDIR, MONTHLY_CACHE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("PYBASEBALL_CACHE", str(CACHE_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

from pybaseball import statcast


WHIFF_DESCRIPTIONS = {"swinging_strike", "swinging_strike_blocked"}
CALLED_STRIKE_DESCRIPTIONS = {"called_strike", "automatic_strike"}
FIRST_PITCH_STRIKE_DESCRIPTIONS = {
    "called_strike",
    "automatic_strike",
    "swinging_strike",
    "swinging_strike_blocked",
    "foul",
    "foul_tip",
    "foul_bunt",
    "bunt_foul_tip",
    "missed_bunt",
    "hit_into_play",
}
STRIKEOUT_EVENTS = {"strikeout", "strikeout_double_play"}
WALK_EVENTS = {"walk", "intent_walk"}
HIT_EVENTS = {"single", "double", "triple", "home_run"}
INCLUDED_GAME_TYPES = {"R"}
PITCH_GROUPS = {
    "ff_share": {"FF", "FA"},
    "si_share": {"SI", "FT"},
    "fc_share": {"FC"},
    "sl_share": {"SL", "ST", "SV"},
    "cu_share": {"CU", "KC", "CS"},
    "ch_share": {"CH", "FS", "FO", "SC"},
}


def month_chunks(start_date: str, end_date: str) -> list[tuple[str, str]]:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    chunks: list[tuple[str, str]] = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + pd.offsets.MonthEnd(0), end)
        chunks.append((cursor.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))
        cursor = chunk_end + pd.Timedelta(days=1)
    return chunks


def monthly_cache_path(chunk_start: str, chunk_end: str) -> Path:
    return MONTHLY_CACHE_DIR / f"statcast_{chunk_start}_{chunk_end}.parquet"


def _fetch_statcast_chunk(chunk_start: str, chunk_end: str) -> pd.DataFrame:
    # pybaseball currently emits pandas FutureWarnings from its own internals.
    # Limit suppression to those known upstream deprecations at the integration boundary.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="errors='ignore' is deprecated and will raise in a future version.*",
            category=FutureWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message="The behavior of DataFrame concatenation with empty or all-NA entries is deprecated.*",
            category=FutureWarning,
        )
        return statcast(chunk_start, chunk_end)


def fetch_statcast_corpus(start_date: str, end_date: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for chunk_start, chunk_end in month_chunks(start_date, end_date):
        cache_path = monthly_cache_path(chunk_start, chunk_end)
        if cache_path.exists():
            frame = pd.read_parquet(cache_path)
            print(f"Loaded cached Statcast chunk {cache_path.name} ({len(frame):,} rows)")
        else:
            print(f"Fetching Statcast data for {chunk_start} to {chunk_end}")
            frame = _fetch_statcast_chunk(chunk_start, chunk_end)
            frame.to_parquet(cache_path, index=False)
            print(f"Cached {cache_path.name} ({len(frame):,} rows)")
        frames.append(frame)

    non_empty_frames = [frame for frame in frames if not frame.empty]
    if not non_empty_frames:
        return pd.DataFrame()
    return pd.concat(non_empty_frames, ignore_index=True)


def safe_rate(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace(0, np.nan)
    return numerator / denominator


def rolling_shifted_mean(
    frame: pd.DataFrame,
    group_cols: list[str],
    value_col: str,
    window: int,
    min_periods: int,
) -> pd.Series:
    return (
        frame.groupby(group_cols, group_keys=False)[value_col]
        .apply(lambda series: series.shift(1).rolling(window=window, min_periods=min_periods).mean())
    )


def build_start_table(pitches: pd.DataFrame) -> pd.DataFrame:
    data = pitches.copy()
    if "game_type" in data.columns:
        data = data[data["game_type"].isin(INCLUDED_GAME_TYPES)].copy()
    data["game_date"] = pd.to_datetime(data["game_date"])
    data = data.sort_values(["game_date", "game_pk", "inning", "at_bat_number", "pitch_number"])
    data["pitcher_team"] = np.where(data["inning_topbot"] == "Top", data["home_team"], data["away_team"])
    data["batting_team"] = np.where(data["inning_topbot"] == "Top", data["away_team"], data["home_team"])

    starter_keys = (
        data.loc[:, ["game_pk", "pitcher_team", "pitcher", "player_name"]]
        .drop_duplicates(subset=["game_pk", "pitcher_team"], keep="first")
        .assign(is_starter=True)
    )
    starters = data.merge(starter_keys, on=["game_pk", "pitcher_team", "pitcher", "player_name"], how="left")
    starters = starters.loc[starters["is_starter"].eq(True)].copy()

    group_cols = [
        "game_date",
        "game_pk",
        "pitcher",
        "player_name",
        "pitcher_team",
        "batting_team",
        "home_team",
        "away_team",
        "p_throws",
    ]

    starters["is_whiff"] = starters["description"].isin(WHIFF_DESCRIPTIONS).astype(int)
    starters["is_called_strike"] = starters["description"].isin(CALLED_STRIKE_DESCRIPTIONS).astype(int)
    starters["is_csw"] = (starters["is_whiff"] | starters["is_called_strike"]).astype(int)
    starters["is_zone"] = starters["zone"].between(1, 9, inclusive="both").astype(int)
    starters["is_pa_end"] = starters["events"].notna().astype(int)
    starters["is_strikeout"] = starters["events"].isin(STRIKEOUT_EVENTS).astype(int)
    starters["is_walk"] = starters["events"].isin(WALK_EVENTS).astype(int)
    starters["is_hit"] = starters["events"].isin(HIT_EVENTS).astype(int)

    first_pitch = (
        starters.sort_values(["game_date", "game_pk", "pitcher", "at_bat_number", "pitch_number"])
        .drop_duplicates(subset=["game_pk", "pitcher", "at_bat_number"], keep="first")
        .copy()
    )
    first_pitch["is_first_pitch_strike"] = first_pitch["description"].isin(FIRST_PITCH_STRIKE_DESCRIPTIONS).astype(int)
    first_pitch_summary = (
        first_pitch.groupby(group_cols, as_index=False)
        .agg(
            first_pitch_strike_rate=("is_first_pitch_strike", "mean"),
            first_pitch_pa_count=("at_bat_number", "size"),
        )
    )

    start_summary = (
        starters.groupby(group_cols, as_index=False)
        .agg(
            pitches=("pitch_type", "size"),
            pas=("is_pa_end", "sum"),
            strikeouts=("is_strikeout", "sum"),
            walks=("is_walk", "sum"),
            hits_allowed=("is_hit", "sum"),
            whiff_rate=("is_whiff", "mean"),
            csw_rate=("is_csw", "mean"),
            zone_rate=("is_zone", "mean"),
            avg_release_speed=("release_speed", "mean"),
            max_release_speed=("release_speed", "max"),
            avg_spin_rate=("release_spin_rate", "mean"),
            lefty_batter_share=("stand", lambda series: (series == "L").mean()),
        )
    )

    for share_name, pitch_types in PITCH_GROUPS.items():
        starters[share_name] = starters["pitch_type"].isin(pitch_types).astype(int)
        share_summary = starters.groupby(group_cols, as_index=False)[share_name].mean()
        start_summary = start_summary.merge(share_summary, on=group_cols, how="left")

    starts = start_summary.merge(first_pitch_summary, on=group_cols, how="left")
    starts["home_start"] = (starts["pitcher_team"] == starts["home_team"]).astype(int)
    starts["month"] = starts["game_date"].dt.month
    starts["pitcher_k_rate"] = safe_rate(starts["strikeouts"], starts["pas"])
    starts["pitcher_k_minus_bb_rate"] = safe_rate(starts["strikeouts"] - starts["walks"], starts["pas"])

    starts = starts.sort_values(["pitcher", "game_date", "game_pk"]).reset_index(drop=True)
    starts["days_rest"] = starts.groupby("pitcher")["game_date"].diff().dt.days
    starts["pitcher_start_number"] = starts.groupby("pitcher").cumcount() + 1
    starts["prev_start_strikeouts"] = starts.groupby("pitcher")["strikeouts"].shift(1)

    pitcher_roll_specs = [
        ("strikeouts", 3, 2),
        ("strikeouts", 5, 3),
        ("pitcher_k_rate", 5, 3),
        ("pitcher_k_minus_bb_rate", 5, 3),
        ("pas", 5, 3),
        ("pitches", 5, 3),
        ("whiff_rate", 5, 3),
        ("csw_rate", 5, 3),
        ("zone_rate", 5, 3),
        ("first_pitch_strike_rate", 5, 3),
        ("avg_release_speed", 5, 3),
        ("avg_spin_rate", 5, 3),
        ("ff_share", 5, 3),
        ("sl_share", 5, 3),
        ("ch_share", 5, 3),
    ]
    for column_name, window, min_periods in pitcher_roll_specs:
        base_name = column_name.removeprefix("pitcher_")
        feature_name = f"pitcher_{base_name}_last_{window}"
        starts[feature_name] = rolling_shifted_mean(starts, ["pitcher"], column_name, window, min_periods)

    opponent_roll_specs = [
        ("strikeouts", 5, 3),
        ("pitcher_k_rate", 5, 3),
        ("whiff_rate", 5, 3),
        ("csw_rate", 5, 3),
        ("first_pitch_strike_rate", 5, 3),
        ("pas", 5, 3),
    ]
    for column_name, window, min_periods in opponent_roll_specs:
        vs_hand_feature = f"opp_{column_name}_vs_hand_last_{window}"
        all_hand_feature = f"opp_{column_name}_last_{window}"
        starts[vs_hand_feature] = rolling_shifted_mean(
            starts,
            ["batting_team", "p_throws"],
            column_name,
            window,
            min_periods,
        )
        starts[all_hand_feature] = rolling_shifted_mean(
            starts,
            ["batting_team"],
            column_name,
            window,
            min_periods,
        )

    starts["opp_k_rate_vs_hand_last_5"] = safe_rate(
        starts["opp_strikeouts_vs_hand_last_5"],
        starts["opp_pas_vs_hand_last_5"],
    )
    starts["opp_k_rate_last_5"] = safe_rate(starts["opp_strikeouts_last_5"], starts["opp_pas_last_5"])
    return starts


def build_training_corpus(start_date: str, end_date: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    pitches = fetch_statcast_corpus(start_date, end_date)
    starts = build_start_table(pitches)
    metadata: dict[str, object] = {
        "requested_start_date": start_date,
        "requested_end_date": end_date,
        "included_game_types": sorted(INCLUDED_GAME_TYPES),
        "raw_pitch_rows": int(len(pitches)),
        "starter_rows": int(len(starts)),
        "starter_date_min": starts["game_date"].min().strftime("%Y-%m-%d") if len(starts) else None,
        "starter_date_max": starts["game_date"].max().strftime("%Y-%m-%d") if len(starts) else None,
    }
    return pitches, starts, metadata


def save_training_corpus(
    starts: pd.DataFrame,
    metadata: dict[str, object],
    *,
    starter_table_path: Path = STARTER_TABLE_PATH,
    metadata_path: Path = CORPUS_METADATA_PATH,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    starts.to_parquet(starter_table_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="ascii")
