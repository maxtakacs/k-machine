from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs"
CACHE_DIR = ROOT / ".pybaseball" / "cache"
MPLCONFIGDIR = ROOT / ".mplconfig"

for directory in [DATA_DIR, OUTPUT_DIR, CACHE_DIR, MPLCONFIGDIR]:
    directory.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("PYBASEBALL_CACHE", str(CACHE_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

from pybaseball import statcast

START_DATE = "2024-03-28"
END_DATE = "2024-09-30"
RAW_CACHE_PATH = DATA_DIR / f"statcast_{START_DATE}_{END_DATE}.parquet"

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


def fetch_statcast_range(start_date: str, end_date: str) -> pd.DataFrame:
    if RAW_CACHE_PATH.exists():
        return pd.read_parquet(RAW_CACHE_PATH)

    frames = []
    for chunk_start, chunk_end in month_chunks(start_date, end_date):
        print(f"Fetching Statcast data for {chunk_start} to {chunk_end}")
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
            frame = statcast(chunk_start, chunk_end)
        frames.append(frame)
    non_empty_frames = [frame for frame in frames if not frame.empty]
    if not non_empty_frames:
        return pd.DataFrame()
    data = pd.concat(non_empty_frames, ignore_index=True)
    data.to_parquet(RAW_CACHE_PATH, index=False)
    return data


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


def rolling_shifted_sum(
    frame: pd.DataFrame,
    group_cols: list[str],
    value_col: str,
    window: int,
    min_periods: int,
) -> pd.Series:
    return (
        frame.groupby(group_cols, group_keys=False)[value_col]
        .apply(lambda series: series.shift(1).rolling(window=window, min_periods=min_periods).sum())
    )


def quartile_delta(feature: pd.Series, target: pd.Series) -> float:
    valid = feature.notna() & target.notna()
    if valid.sum() < 100:
        return np.nan
    q1 = feature[valid].quantile(0.25)
    q3 = feature[valid].quantile(0.75)
    low = target[valid & (feature <= q1)].mean()
    high = target[valid & (feature >= q3)].mean()
    return float(high - low)


def build_start_table(pitches: pd.DataFrame) -> pd.DataFrame:
    data = pitches.copy()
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


def analyze_features(starts: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    feature_cols = [
        "home_start",
        "month",
        "days_rest",
        "pitcher_start_number",
        "prev_start_strikeouts",
        "pitcher_strikeouts_last_3",
        "pitcher_strikeouts_last_5",
        "pitcher_k_rate_last_5",
        "pitcher_k_minus_bb_rate_last_5",
        "pitcher_pas_last_5",
        "pitcher_pitches_last_5",
        "pitcher_whiff_rate_last_5",
        "pitcher_csw_rate_last_5",
        "pitcher_zone_rate_last_5",
        "pitcher_first_pitch_strike_rate_last_5",
        "pitcher_avg_release_speed_last_5",
        "pitcher_avg_spin_rate_last_5",
        "pitcher_ff_share_last_5",
        "pitcher_sl_share_last_5",
        "pitcher_ch_share_last_5",
        "opp_strikeouts_vs_hand_last_5",
        "opp_k_rate_vs_hand_last_5",
        "opp_whiff_rate_vs_hand_last_5",
        "opp_csw_rate_vs_hand_last_5",
        "opp_first_pitch_strike_rate_vs_hand_last_5",
        "opp_pas_vs_hand_last_5",
        "opp_strikeouts_last_5",
        "opp_k_rate_last_5",
        "opp_whiff_rate_last_5",
        "opp_csw_rate_last_5",
    ]
    target = "strikeouts"

    model_frame = starts.loc[:, ["game_date", target] + feature_cols].copy()
    model_frame = model_frame.dropna(subset=[target]).sort_values("game_date")

    split_date = model_frame["game_date"].quantile(0.75)
    train_mask = model_frame["game_date"] < split_date

    X_train = model_frame.loc[train_mask, feature_cols]
    y_train = model_frame.loc[train_mask, target]
    X_test = model_frame.loc[~train_mask, feature_cols]
    y_test = model_frame.loc[~train_mask, target]

    model = HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.05,
        max_depth=5,
        max_iter=300,
        min_samples_leaf=20,
        random_state=42,
    )
    model.fit(X_train, y_train)

    predictions = np.clip(model.predict(X_test), a_min=0.0, a_max=None)
    metrics = {
        "train_rows": float(len(X_train)),
        "test_rows": float(len(X_test)),
        "split_date": split_date.strftime("%Y-%m-%d"),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
        "baseline_mae": float(mean_absolute_error(y_test, np.repeat(y_train.mean(), len(y_test)))),
    }

    filled = model_frame[feature_cols].copy()
    filled = filled.fillna(filled.median(numeric_only=True))
    mi = mutual_info_regression(filled, model_frame[target], random_state=42)

    permutation = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=15,
        random_state=42,
        scoring="neg_mean_absolute_error",
    )

    rows = []
    for index, feature_name in enumerate(feature_cols):
        series = model_frame[feature_name]
        spearman = series.corr(model_frame[target], method="spearman")
        delta = quartile_delta(series, model_frame[target])
        rows.append(
            {
                "feature": feature_name,
                "missing_pct": float(series.isna().mean() * 100.0),
                "spearman_r": float(spearman) if pd.notna(spearman) else np.nan,
                "mutual_info": float(mi[index]),
                "permutation_importance": float(permutation.importances_mean[index]),
                "quartile_delta_k": delta,
            }
        )

    feature_analysis = pd.DataFrame(rows).sort_values(
        ["permutation_importance", "mutual_info", "quartile_delta_k"],
        ascending=[False, False, False],
    )
    feature_analysis["direction"] = np.where(
        feature_analysis["spearman_r"] > 0,
        "higher -> more strikeouts",
        "higher -> fewer strikeouts",
    )
    feature_analysis.loc[feature_analysis["spearman_r"].abs() < 0.02, "direction"] = "weak / neutral"
    return feature_analysis, metrics


def main() -> None:
    raw_pitches = fetch_statcast_range(START_DATE, END_DATE)
    starts = build_start_table(raw_pitches)
    starts.to_parquet(OUTPUT_DIR / "starter_game_table.parquet", index=False)

    feature_analysis, metrics = analyze_features(starts)
    feature_analysis.to_csv(OUTPUT_DIR / "feature_analysis.csv", index=False)

    with (OUTPUT_DIR / "model_metrics.json").open("w", encoding="ascii") as handle:
        json.dump(metrics, handle, indent=2)

    print("Model metrics")
    print(json.dumps(metrics, indent=2))
    print("\nTop features")
    print(feature_analysis.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
