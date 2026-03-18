from __future__ import annotations

import json
import os
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from k_machine.config import (
    CORPUS_METADATA_PATH,
    LINEUP_MATCHUP_FEATURES,
    OUTPUT_DIR,
    RAW_DATA_DIR,
    ROOT,
    STARTER_TABLE_PATH,
)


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
LINEUP_MATCHUP_WINDOWS = {
    "365d": 365,
    "730d": 730,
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


def _build_plate_appearance_table(data: pd.DataFrame) -> pd.DataFrame:
    pa_frame = (
        data.sort_values(["game_date", "game_pk", "inning", "at_bat_number", "pitch_number"])
        .drop_duplicates(subset=["game_pk", "at_bat_number"], keep="last")
        .loc[
            :,
            [
                "game_date",
                "game_pk",
                "at_bat_number",
                "pitcher",
                "player_name",
                "batter",
                "stand",
                "events",
                "batting_team",
            ],
        ]
        .copy()
    )
    pa_frame["is_strikeout"] = pa_frame["events"].isin(STRIKEOUT_EVENTS).astype(int)
    return pa_frame


def _infer_starting_lineups(plate_appearances: pd.DataFrame) -> pd.DataFrame:
    lineup_frame = (
        plate_appearances.sort_values(["game_date", "game_pk", "batting_team", "at_bat_number"])
        .drop_duplicates(subset=["game_pk", "batting_team", "batter"], keep="first")
        .copy()
    )
    lineup_frame["lineup_slot"] = lineup_frame.groupby(["game_pk", "batting_team"]).cumcount() + 1
    return lineup_frame.loc[lineup_frame["lineup_slot"] <= 9, ["game_date", "game_pk", "batting_team", "batter", "lineup_slot"]]


def _default_lineup_matchup_snapshot() -> dict[str, float]:
    snapshot: dict[str, float] = {}
    for suffix in LINEUP_MATCHUP_WINDOWS:
        snapshot[f"lineup_bvp_batters_seen_last_{suffix}"] = 0.0
        snapshot[f"lineup_bvp_pas_last_{suffix}"] = 0.0
        snapshot[f"lineup_bvp_strikeouts_last_{suffix}"] = 0.0
        snapshot[f"lineup_bvp_k_rate_last_{suffix}"] = np.nan
        snapshot[f"lineup_bvp_avg_batter_k_rate_last_{suffix}"] = np.nan
    return snapshot


def _lineup_matchup_snapshot(
    lineup_batters: list[tuple[int, int]],
    history_lookup: dict[tuple[int, int], list[tuple[pd.Timestamp, int]]],
    cutoff_date: pd.Timestamp,
) -> dict[str, float]:
    snapshot = _default_lineup_matchup_snapshot()
    if not lineup_batters:
        return snapshot

    for suffix, window_days in LINEUP_MATCHUP_WINDOWS.items():
        window_start = cutoff_date - pd.Timedelta(days=window_days)
        batters_seen = 0
        total_pas = 0
        total_strikeouts = 0
        batter_k_rates: list[float] = []

        for matchup_history in (history_lookup.get(batter_key, []) for batter_key in lineup_batters):
            window_history = [entry for entry in matchup_history if entry[0] >= window_start]
            if not window_history:
                continue
            pa_count = len(window_history)
            strikeouts = sum(entry[1] for entry in window_history)
            batters_seen += 1
            total_pas += pa_count
            total_strikeouts += strikeouts
            batter_k_rates.append(strikeouts / pa_count)

        snapshot[f"lineup_bvp_batters_seen_last_{suffix}"] = float(batters_seen)
        snapshot[f"lineup_bvp_pas_last_{suffix}"] = float(total_pas)
        snapshot[f"lineup_bvp_strikeouts_last_{suffix}"] = float(total_strikeouts)
        snapshot[f"lineup_bvp_k_rate_last_{suffix}"] = (
            float(total_strikeouts / total_pas) if total_pas else np.nan
        )
        snapshot[f"lineup_bvp_avg_batter_k_rate_last_{suffix}"] = (
            float(np.mean(batter_k_rates)) if batter_k_rates else np.nan
        )
    return snapshot


def _build_lineup_matchup_features(
    starts: pd.DataFrame,
    plate_appearances: pd.DataFrame,
    starting_lineups: pd.DataFrame,
) -> pd.DataFrame:
    default_snapshot = _default_lineup_matchup_snapshot()
    default_frame = starts.loc[:, ["game_date", "game_pk", "pitcher"]].copy()
    for feature_name in LINEUP_MATCHUP_FEATURES:
        default_frame[feature_name] = default_snapshot[feature_name]

    if starts.empty or plate_appearances.empty or starting_lineups.empty:
        return default_frame

    lineup_slots = starts.loc[:, ["game_date", "game_pk", "pitcher", "batting_team"]].merge(
        starting_lineups,
        on=["game_date", "game_pk", "batting_team"],
        how="left",
    )
    if lineup_slots["batter"].dropna().empty:
        return default_frame

    matchup_history: dict[tuple[int, int], list[tuple[pd.Timestamp, int]]] = defaultdict(list)
    lineup_by_game = {
        key: group.sort_values(["pitcher", "lineup_slot"])
        for key, group in lineup_slots.groupby(["game_date", "game_pk"], sort=True)
    }
    pa_by_game = {
        key: group.sort_values("at_bat_number")
        for key, group in plate_appearances.groupby(["game_date", "game_pk"], sort=True)
    }

    feature_rows: list[dict[str, float | int | pd.Timestamp]] = []
    game_keys = sorted(set(lineup_by_game) | set(pa_by_game))
    for game_key in game_keys:
        game_date, game_pk = game_key
        lineup_game = lineup_by_game.get(game_key)
        if lineup_game is not None:
            for (pitcher, _), start_group in lineup_game.groupby(["pitcher", "batting_team"], sort=False):
                lineup_batters = [
                    (int(pitcher), int(batter))
                    for batter in start_group["batter"].dropna().tolist()
                ]
                snapshot = _lineup_matchup_snapshot(
                    lineup_batters=lineup_batters,
                    history_lookup=matchup_history,
                    cutoff_date=pd.Timestamp(game_date),
                )
                snapshot.update(
                    {
                        "game_date": pd.Timestamp(game_date),
                        "game_pk": int(game_pk),
                        "pitcher": int(pitcher),
                    }
                )
                feature_rows.append(snapshot)

        pa_game = pa_by_game.get(game_key)
        if pa_game is None:
            continue
        for row in pa_game.itertuples(index=False):
            if pd.isna(row.pitcher) or pd.isna(row.batter):
                continue
            matchup_history[(int(row.pitcher), int(row.batter))].append(
                (pd.Timestamp(row.game_date), int(row.is_strikeout))
            )

    lineup_feature_frame = pd.DataFrame(feature_rows)
    if lineup_feature_frame.empty:
        return default_frame

    merged = default_frame.merge(
        lineup_feature_frame,
        on=["game_date", "game_pk", "pitcher"],
        how="left",
        suffixes=("", "_computed"),
    )
    for feature_name in LINEUP_MATCHUP_FEATURES:
        computed_name = f"{feature_name}_computed"
        if computed_name in merged.columns:
            merged[feature_name] = merged[computed_name].combine_first(merged[feature_name])
            merged = merged.drop(columns=[computed_name])
    return merged


def build_start_table(pitches: pd.DataFrame) -> pd.DataFrame:
    data = pitches.copy()
    if "game_type" in data.columns:
        data = data[data["game_type"].isin(INCLUDED_GAME_TYPES)].copy()
    data["game_date"] = pd.to_datetime(data["game_date"])
    data = data.sort_values(["game_date", "game_pk", "inning", "at_bat_number", "pitch_number"])
    data["pitcher_team"] = np.where(data["inning_topbot"] == "Top", data["home_team"], data["away_team"])
    data["batting_team"] = np.where(data["inning_topbot"] == "Top", data["away_team"], data["home_team"])
    plate_appearances = _build_plate_appearance_table(data)
    starting_lineups = _infer_starting_lineups(plate_appearances)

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
    starters["is_zone"] = starters["zone"].between(1, 9, inclusive="both").fillna(False).astype(int)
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
    lineup_matchup_features = _build_lineup_matchup_features(starts, plate_appearances, starting_lineups)
    starts = starts.merge(lineup_matchup_features, on=["game_date", "game_pk", "pitcher"], how="left")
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
