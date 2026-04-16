from __future__ import annotations

import os
from pathlib import Path

from k_machine.app_paths import bundle_root, ensure_app_storage_ready, writable_root


ROOT = writable_root()
BUNDLE_ROOT = bundle_root()
ensure_app_storage_ready()
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 1) - 1)))
DATA_DIR = ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
ODDS_DATA_DIR = DATA_DIR / "odds"
LINEUP_DATA_DIR = DATA_DIR / "lineups"
PREDICTION_DATA_DIR = DATA_DIR / "predictions"
WEATHER_DATA_DIR = DATA_DIR / "weather"
DOCS_DIR = ROOT / "docs"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
SLATE_REPORT_DIR = OUTPUT_DIR / "slate_reports"
BACKTEST_REPORT_DIR = OUTPUT_DIR / "backtests"
PREDICTION_REVIEW_DIR = OUTPUT_DIR / "prediction_reviews"
SCRIPT_DIR = ROOT / "scripts"
FEATURE_SPEC_DIR = ROOT / "feature_specs"
MPLCONFIGDIR = ROOT / ".mplconfig"
PYBASEBALL_CACHE_DIR = ROOT / ".pybaseball" / "cache"

STARTER_TABLE_PATH = OUTPUT_DIR / "starter_game_table.parquet"
DEFAULT_MODEL_NAME = "baseline_hgb"
DEFAULT_MODEL_PATH = MODEL_DIR / f"{DEFAULT_MODEL_NAME}.joblib"
DEFAULT_MODEL_METADATA_PATH = MODEL_DIR / f"{DEFAULT_MODEL_NAME}.metadata.json"
CORPUS_METADATA_PATH = OUTPUT_DIR / "corpus_metadata.json"
ODDS_LINE_CACHE_PATH = ODDS_DATA_DIR / "pitcher_strikeout_lines.json"
ODDS_LINE_HISTORY_PATH = ODDS_DATA_DIR / "pitcher_strikeout_line_history.json"
ODDS_SELECTED_LINES_PATH = ODDS_DATA_DIR / "selected_strikeout_lines.json"
ODDS_SAVED_CONSENSUS_GROUPS_PATH = ODDS_DATA_DIR / "saved_consensus_groups.json"
LINEUP_CACHE_PATH = LINEUP_DATA_DIR / "saved_lineups.json"
PREDICTION_ARCHIVE_PATH = PREDICTION_DATA_DIR / "prediction_archive.json"
WEATHER_HOURLY_CACHE_PATH = WEATHER_DATA_DIR / "hourly_weather_cache.json"
WEATHER_SCHEDULE_CACHE_PATH = WEATHER_DATA_DIR / "schedule_cache.json"
WEATHER_VENUE_CACHE_PATH = WEATHER_DATA_DIR / "venue_cache.json"
CORPUS_START_DATE = "2023-01-01"
DEFAULT_TRAINING_WINDOW = "all_available"
DEFAULT_MODEL_TYPE = "hist_gradient_boosting_poisson"
ATS_EDGE_THRESHOLDS = [0.0, 1.0, 2.0, 3.0]
ATS_EDGE_BUCKETS = [
    {"label": "0.01-0.50", "min_exclusive": 0.0, "max_inclusive": 0.5},
    {"label": "0.51-1.00", "min_exclusive": 0.5, "max_inclusive": 1.0},
    {"label": "1.01-2.00", "min_exclusive": 1.0, "max_inclusive": 2.0},
    {"label": "2.01-4.00", "min_exclusive": 2.0, "max_inclusive": 4.0},
    {"label": "4.01+", "min_exclusive": 4.0, "max_inclusive": None},
]
TEAM_DIVISION_MAP = {
    "BAL": "AL East",
    "BOS": "AL East",
    "NYY": "AL East",
    "TB": "AL East",
    "TOR": "AL East",
    "CWS": "AL Central",
    "CLE": "AL Central",
    "DET": "AL Central",
    "KC": "AL Central",
    "MIN": "AL Central",
    "ATH": "AL West",
    "HOU": "AL West",
    "LAA": "AL West",
    "SEA": "AL West",
    "TEX": "AL West",
    "ATL": "NL East",
    "MIA": "NL East",
    "NYM": "NL East",
    "PHI": "NL East",
    "WSH": "NL East",
    "CHC": "NL Central",
    "CIN": "NL Central",
    "MIL": "NL Central",
    "PIT": "NL Central",
    "STL": "NL Central",
    "AZ": "NL West",
    "COL": "NL West",
    "LAD": "NL West",
    "SD": "NL West",
    "SF": "NL West",
}
PITCHER_VS_OPPONENT_SAMPLE_FEATURES = [
    "pitcher_vs_opp_starts_last_365d",
    "pitcher_vs_opp_starts_last_730d",
]
PITCHER_VS_OPPONENT_RAW_AVERAGE_FEATURES = [
    "pitcher_vs_opp_avg_strikeouts_last_365d",
    "pitcher_vs_opp_avg_strikeouts_last_730d",
    "pitcher_vs_opp_avg_k_rate_last_365d",
    "pitcher_vs_opp_avg_k_rate_last_730d",
]
PITCHER_VS_OPPONENT_SHRINKAGE_FEATURES = [
    "pitcher_vs_opp_shrunk_strikeouts_last_365d",
    "pitcher_vs_opp_shrunk_strikeouts_last_730d",
    "pitcher_vs_opp_shrunk_k_rate_last_365d",
    "pitcher_vs_opp_shrunk_k_rate_last_730d",
]
PITCHER_VS_OPPONENT_RECENCY_FEATURES = [
    "pitcher_vs_opp_prev_strikeouts",
    "pitcher_vs_opp_days_since_last",
]
PITCHER_VS_OPPONENT_ALL_FEATURES = (
    PITCHER_VS_OPPONENT_SAMPLE_FEATURES
    + PITCHER_VS_OPPONENT_RAW_AVERAGE_FEATURES
    + PITCHER_VS_OPPONENT_SHRINKAGE_FEATURES
    + PITCHER_VS_OPPONENT_RECENCY_FEATURES
)
PITCHER_HANDEDNESS_SPLIT_FEATURES = [
    "pitcher_k_rate_vs_lhh_last_5",
    "pitcher_k_rate_vs_rhh_last_5",
    "pitcher_pas_vs_lhh_last_5",
    "pitcher_pas_vs_rhh_last_5",
]
LINEUP_COMPOSITION_FEATURES = [
    "lineup_lefty_share",
    "lineup_righty_share",
    "lineup_batters_with_pitcher_hand_history_last_365d",
    "lineup_batters_with_pitcher_hand_history_last_730d",
    "lineup_avg_batter_k_rate_vs_pitcher_hand_last_365d",
    "lineup_avg_batter_k_rate_vs_pitcher_hand_last_730d",
    "lineup_lefty_batter_k_rate_vs_pitcher_hand_last_365d",
    "lineup_lefty_batter_k_rate_vs_pitcher_hand_last_730d",
    "lineup_righty_batter_k_rate_vs_pitcher_hand_last_365d",
    "lineup_righty_batter_k_rate_vs_pitcher_hand_last_730d",
]
HANDEDNESS_MATCHUP_FEATURES = [
    "opp_location_k_rate_vs_hand",
    "matchup_weighted_pitcher_k_rate_last_5",
]
HANDEDNESS_TRACK_FEATURES = (
    PITCHER_HANDEDNESS_SPLIT_FEATURES
    + LINEUP_COMPOSITION_FEATURES
    + HANDEDNESS_MATCHUP_FEATURES
)
WORKLOAD_EFFICIENCY_FEATURES = [
    "pitcher_innings_pitched_last_5",
    "pitcher_strikeouts_per_inning_last_5",
    "pitcher_pitches_per_inning_last_5",
    "pitcher_pitches_per_batter_last_5",
]
WORKLOAD_LEASH_FEATURES = [
    "pitcher_last_inning_reached_last_5",
    "pitcher_max_pitches_last_5",
    "pitcher_removed_mid_inning_rate_last_5",
    "pitcher_workload_stress_last_3",
    "pitcher_expected_outs_last_5",
]
WORKLOAD_TRACK_FEATURES = WORKLOAD_EFFICIENCY_FEATURES + WORKLOAD_LEASH_FEATURES
WEATHER_FEATURES = [
    "weather_temperature_f",
    "weather_apparent_temperature_f",
    "weather_relative_humidity_pct",
    "weather_precipitation_probability_pct",
    "weather_wind_speed_mph",
    "weather_wind_gusts_mph",
    "weather_venue_has_roof",
]
BASELINE_FEATURES = [
    "home_start",
    "month",
    "weather_temperature_f",
    "weather_apparent_temperature_f",
    "weather_relative_humidity_pct",
    "weather_precipitation_probability_pct",
    "weather_wind_speed_mph",
    "weather_wind_gusts_mph",
    "weather_venue_has_roof",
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
    "opp_pas_vs_hand_last_10",
    "opp_pitcher_k_rate_vs_hand_last_10",
    "opp_whiff_rate_vs_hand_last_10",
    "opp_strikeouts_last_5",
    "opp_k_rate_last_5",
    "opp_whiff_rate_last_5",
    "opp_csw_rate_last_5",
    "opp_pas_last_10",
    "opp_pitcher_k_rate_last_10",
    "opp_whiff_rate_last_10",
    "opp_home_k_rate",
    "opp_home_k_rate_vs_hand",
    "opp_away_k_rate",
    "opp_away_k_rate_vs_hand",
]

EXPANDED_OPPONENT_FEATURES = [
    "opp_strikeouts_last_5",
    "opp_k_rate_last_5",
    "opp_whiff_rate_last_5",
    "opp_csw_rate_last_5",
    "opp_first_pitch_strike_rate_last_5",
    "opp_pas_last_5",
    "opp_pitcher_k_rate_last_5",
    "opp_strikeouts_vs_hand_last_5",
    "opp_k_rate_vs_hand_last_5",
    "opp_whiff_rate_vs_hand_last_5",
    "opp_csw_rate_vs_hand_last_5",
    "opp_first_pitch_strike_rate_vs_hand_last_5",
    "opp_pas_vs_hand_last_5",
    "opp_pitcher_k_rate_vs_hand_last_5",
    "opp_strikeouts_last_10",
    "opp_k_rate_last_10",
    "opp_whiff_rate_last_10",
    "opp_csw_rate_last_10",
    "opp_first_pitch_strike_rate_last_10",
    "opp_pas_last_10",
    "opp_pitcher_k_rate_last_10",
    "opp_strikeouts_vs_hand_last_10",
    "opp_k_rate_vs_hand_last_10",
    "opp_whiff_rate_vs_hand_last_10",
    "opp_csw_rate_vs_hand_last_10",
    "opp_first_pitch_strike_rate_vs_hand_last_10",
    "opp_pas_vs_hand_last_10",
    "opp_pitcher_k_rate_vs_hand_last_10",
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
]

BASELINE_TARGET = "strikeouts"

LINEUP_MATCHUP_FEATURES = [
    "lineup_bvp_batters_seen_last_365d",
    "lineup_bvp_pas_last_365d",
    "lineup_bvp_strikeouts_last_365d",
    "lineup_bvp_k_rate_last_365d",
    "lineup_bvp_avg_batter_k_rate_last_365d",
    "lineup_bvp_batters_seen_last_730d",
    "lineup_bvp_pas_last_730d",
    "lineup_bvp_strikeouts_last_730d",
    "lineup_bvp_k_rate_last_730d",
    "lineup_bvp_avg_batter_k_rate_last_730d",
    "lineup_lefty_share",
    "lineup_righty_share",
    "lineup_batters_with_pitcher_hand_history_last_365d",
    "lineup_batters_with_pitcher_hand_history_last_730d",
    "lineup_avg_batter_k_rate_vs_pitcher_hand_last_365d",
    "lineup_avg_batter_k_rate_vs_pitcher_hand_last_730d",
    "lineup_lefty_batter_k_rate_vs_pitcher_hand_last_365d",
    "lineup_lefty_batter_k_rate_vs_pitcher_hand_last_730d",
    "lineup_righty_batter_k_rate_vs_pitcher_hand_last_365d",
    "lineup_righty_batter_k_rate_vs_pitcher_hand_last_730d",
]

SOURCE_DATE_RANGE = {
    "pilot_start": "2024-03-28",
    "pilot_end": "2024-09-30",
}

TRAINING_WINDOW_PRESETS = {
    "all_available": {
        "label": "All available",
        "description": "Use the full regular-season corpus up to the cutoff date.",
    },
    "this_season": {
        "label": "This season",
        "description": "Use starts from the cutoff year only.",
    },
    "last_2_months": {
        "label": "Last 2 months",
        "description": "Use starts from roughly the last two months before the cutoff.",
    },
    "last_6_months": {
        "label": "Last 6 months",
        "description": "Use starts from roughly the last six months before the cutoff.",
    },
    "last_1_year": {
        "label": "Last 1 year",
        "description": "Use starts from the last 365 days before the cutoff.",
    },
    "last_2_years": {
        "label": "Last 2 years",
        "description": "Use starts from the last 730 days before the cutoff.",
    },
}

MODEL_CATALOG = {
    "hist_gradient_boosting_poisson": {
        "label": "HistGB Poisson",
        "description": "Gradient-boosted trees with Poisson loss for count predictions.",
        "artifact_name": "baseline_hgb",
        "artifact_extension": ".joblib",
        "runtime_backend": "sklearn",
        "artifact_strategy": "joblib",
    },
    "extra_trees": {
        "label": "Extra Trees",
        "description": "Randomized tree ensemble that is often strong on noisy tabular data.",
        "artifact_name": "extra_trees",
        "artifact_extension": ".joblib",
        "runtime_backend": "sklearn",
        "artifact_strategy": "joblib",
    },
    "random_forest": {
        "label": "Random Forest",
        "description": "Bagged tree ensemble that captures nonlinear interactions robustly.",
        "artifact_name": "random_forest",
        "artifact_extension": ".joblib",
        "runtime_backend": "sklearn",
        "artifact_strategy": "joblib",
    },
    "poisson_glm": {
        "label": "Poisson GLM",
        "description": "Generalized linear model baseline for count targets with standardized inputs.",
        "artifact_name": "poisson_glm",
        "artifact_extension": ".joblib",
        "runtime_backend": "sklearn",
        "artifact_strategy": "joblib",
    },
    "h2o_automl": {
        "label": "H2O AutoML",
        "description": "Optional local H2O AutoML experiment backend for count-focused tabular ensembles.",
        "artifact_name": "h2o_automl",
        "artifact_extension": ".mojo.zip",
        "runtime_backend": "h2o",
        "artifact_strategy": "h2o_mojo",
    },
}

MODEL_HYPERPARAMETER_CATALOG = {
    "hist_gradient_boosting_poisson": {
        "label": "HistGB Poisson",
        "summary": "Gradient-boosted tree controls for step size, depth, regularization, and iteration count.",
        "fields": [
            {
                "name": "learning_rate",
                "label": "Learning rate",
                "description": "Lower values slow learning and often need more trees.",
                "input": "number",
                "coerce": "float",
                "step": "0.01",
                "default": 0.05,
            },
            {
                "name": "max_depth",
                "label": "Max depth",
                "description": "Leave blank to allow unlimited depth.",
                "input": "text",
                "coerce": "optional_int",
                "placeholder": "None",
                "default": 5,
            },
            {
                "name": "max_iter",
                "label": "Max iterations",
                "description": "Number of boosting stages.",
                "input": "number",
                "coerce": "int",
                "step": "1",
                "default": 300,
            },
            {
                "name": "min_samples_leaf",
                "label": "Min samples leaf",
                "description": "Higher values smooth the trees and reduce variance.",
                "input": "number",
                "coerce": "int",
                "step": "1",
                "default": 20,
            },
            {
                "name": "l2_regularization",
                "label": "L2 regularization",
                "description": "Additional shrinkage on leaf values.",
                "input": "number",
                "coerce": "float",
                "step": "0.01",
                "default": 0.0,
            },
        ],
    },
    "extra_trees": {
        "label": "Extra Trees",
        "summary": "Tree ensemble controls for depth, sampling thresholds, and feature subsampling.",
        "fields": [
            {
                "name": "n_estimators",
                "label": "Estimators",
                "description": "Number of trees in the ensemble.",
                "input": "number",
                "coerce": "int",
                "step": "1",
                "default": 500,
            },
            {
                "name": "min_samples_leaf",
                "label": "Min samples leaf",
                "description": "Higher values smooth splits and reduce variance.",
                "input": "number",
                "coerce": "int",
                "step": "1",
                "default": 4,
            },
            {
                "name": "min_samples_split",
                "label": "Min samples split",
                "description": "Minimum samples required before a node may split.",
                "input": "number",
                "coerce": "int",
                "step": "1",
                "default": 2,
            },
            {
                "name": "max_depth",
                "label": "Max depth",
                "description": "Leave blank to allow unlimited depth.",
                "input": "text",
                "coerce": "optional_int",
                "placeholder": "None",
                "default": None,
            },
            {
                "name": "max_features",
                "label": "Max features",
                "description": "Use values like sqrt, log2, 0.5, or 1.0.",
                "input": "text",
                "coerce": "auto",
                "placeholder": "sqrt",
                "default": "sqrt",
            },
        ],
    },
    "random_forest": {
        "label": "Random Forest",
        "summary": "Bagged tree controls for ensemble size, split thresholds, and feature subsampling.",
        "fields": [
            {
                "name": "n_estimators",
                "label": "Estimators",
                "description": "Number of trees in the ensemble.",
                "input": "number",
                "coerce": "int",
                "step": "1",
                "default": 500,
            },
            {
                "name": "min_samples_leaf",
                "label": "Min samples leaf",
                "description": "Higher values smooth splits and reduce variance.",
                "input": "number",
                "coerce": "int",
                "step": "1",
                "default": 4,
            },
            {
                "name": "min_samples_split",
                "label": "Min samples split",
                "description": "Minimum samples required before a node may split.",
                "input": "number",
                "coerce": "int",
                "step": "1",
                "default": 2,
            },
            {
                "name": "max_depth",
                "label": "Max depth",
                "description": "Leave blank to allow unlimited depth.",
                "input": "text",
                "coerce": "optional_int",
                "placeholder": "None",
                "default": None,
            },
            {
                "name": "max_features",
                "label": "Max features",
                "description": "Use values like sqrt, log2, 0.5, or 1.0.",
                "input": "text",
                "coerce": "auto",
                "placeholder": "sqrt",
                "default": "sqrt",
            },
        ],
    },
    "poisson_glm": {
        "label": "Poisson GLM",
        "summary": "GLM controls for shrinkage strength and optimizer convergence.",
        "fields": [
            {
                "name": "alpha",
                "label": "Alpha",
                "description": "Regularization strength.",
                "input": "number",
                "coerce": "float",
                "step": "0.01",
                "default": 0.5,
            },
            {
                "name": "max_iter",
                "label": "Max iterations",
                "description": "Maximum optimizer iterations.",
                "input": "number",
                "coerce": "int",
                "step": "1",
                "default": 2000,
            },
            {
                "name": "tol",
                "label": "Tolerance",
                "description": "Smaller values push the optimizer harder before stopping.",
                "input": "number",
                "coerce": "float",
                "step": "0.00001",
                "default": 0.0001,
            },
        ],
    },
    "h2o_automl": {
        "label": "H2O AutoML",
        "summary": "Time-safe H2O AutoML controls for local regression experiments using leaderboard frames instead of randomized folds.",
        "fields": [
            {
                "name": "max_models",
                "label": "Max models",
                "description": "Upper bound on H2O model count per run.",
                "input": "number",
                "coerce": "int",
                "step": "1",
                "default": 12,
            },
            {
                "name": "max_runtime_secs",
                "label": "Max runtime secs",
                "description": "Leave blank to use the default bounded runtime budget for the chosen model count.",
                "input": "text",
                "coerce": "optional_int",
                "placeholder": "None",
                "default": None,
            },
            {
                "name": "seed",
                "label": "Seed",
                "description": "Random seed for reproducible AutoML ordering.",
                "input": "number",
                "coerce": "int",
                "step": "1",
                "default": 42,
            },
            {
                "name": "distribution",
                "label": "Distribution",
                "description": "Regression distribution handed to AutoML.",
                "input": "text",
                "coerce": "auto",
                "placeholder": "poisson",
                "default": "poisson",
            },
            {
                "name": "sort_metric",
                "label": "Sort metric",
                "description": "Leaderboard metric for choosing the AutoML leader.",
                "input": "text",
                "coerce": "auto",
                "placeholder": "MAE",
                "default": "MAE",
            },
            {
                "name": "stopping_metric",
                "label": "Stopping metric",
                "description": "Metric used for early stopping inside eligible learners.",
                "input": "text",
                "coerce": "auto",
                "placeholder": "MAE",
                "default": "MAE",
            },
            {
                "name": "include_algos",
                "label": "Include algos",
                "description": "Comma-separated H2O algos. GLM and GBM are the stable phase-1 default; XGBoost and DeepLearning stay disabled.",
                "input": "text",
                "coerce": "auto",
                "placeholder": "GLM, GBM",
                "default": "GLM, GBM",
            },
        ],
    },
}

MLB_TEAM_ALIASES = {
    "ATH": ["Athletics", "Oakland Athletics"],
    "ATL": ["Atlanta Braves", "Braves"],
    "AZ": ["Arizona Diamondbacks", "Diamondbacks"],
    "BAL": ["Baltimore Orioles", "Orioles"],
    "BOS": ["Boston Red Sox", "Red Sox"],
    "CHC": ["Chicago Cubs", "Cubs"],
    "CIN": ["Cincinnati Reds", "Reds"],
    "CLE": ["Cleveland Guardians", "Guardians", "Cleveland Indians"],
    "COL": ["Colorado Rockies", "Rockies"],
    "CWS": ["Chicago White Sox", "White Sox"],
    "DET": ["Detroit Tigers", "Tigers"],
    "HOU": ["Houston Astros", "Astros"],
    "KC": ["Kansas City Royals", "Royals"],
    "LAA": ["Los Angeles Angels", "Angels"],
    "LAD": ["Los Angeles Dodgers", "Dodgers"],
    "MIA": ["Miami Marlins", "Marlins", "Florida Marlins"],
    "MIL": ["Milwaukee Brewers", "Brewers"],
    "MIN": ["Minnesota Twins", "Twins"],
    "NYM": ["New York Mets", "Mets"],
    "NYY": ["New York Yankees", "Yankees"],
    "PHI": ["Philadelphia Phillies", "Phillies"],
    "PIT": ["Pittsburgh Pirates", "Pirates"],
    "SD": ["San Diego Padres", "Padres"],
    "SEA": ["Seattle Mariners", "Mariners"],
    "SF": ["San Francisco Giants", "Giants"],
    "STL": ["St. Louis Cardinals", "St Louis Cardinals", "Cardinals"],
    "TB": ["Tampa Bay Rays", "Rays", "Tampa Bay Devil Rays"],
    "TEX": ["Texas Rangers", "Rangers"],
    "TOR": ["Toronto Blue Jays", "Blue Jays"],
    "WSH": ["Washington Nationals", "Nationals"],
}


def model_artifact_extension(model_type: str) -> str:
    model_meta = MODEL_CATALOG.get(model_type)
    if model_meta is None:
        raise ValueError(f"Unknown model type '{model_type}'.")
    return str(model_meta.get("artifact_extension", ".joblib"))


def model_runtime_backend(model_type: str) -> str:
    model_meta = MODEL_CATALOG.get(model_type)
    if model_meta is None:
        raise ValueError(f"Unknown model type '{model_type}'.")
    return str(model_meta.get("runtime_backend", "sklearn"))


def model_artifact_strategy(model_type: str) -> str:
    model_meta = MODEL_CATALOG.get(model_type)
    if model_meta is None:
        raise ValueError(f"Unknown model type '{model_type}'.")
    return str(model_meta.get("artifact_strategy", "joblib"))


def model_artifact_paths(model_type: str) -> tuple[Path, Path]:
    model_meta = MODEL_CATALOG.get(model_type)
    if model_meta is None:
        raise ValueError(f"Unknown model type '{model_type}'.")
    artifact_name = str(model_meta["artifact_name"])
    artifact_extension = model_artifact_extension(model_type)
    return (
        MODEL_DIR / f"{artifact_name}{artifact_extension}",
        MODEL_DIR / f"{artifact_name}.metadata.json",
    )

FEATURE_CATALOG = {
    "Game Context": [
        ("home_start", "Pitcher is scheduled at home."),
        ("month", "Calendar month of the game date."),
        ("days_rest", "Days since the pitcher's previous start."),
        ("pitcher_start_number", "Season start count for the pitcher."),
        ("prev_start_strikeouts", "Strikeouts in the pitcher's previous start."),
    ],
    "Pitcher Recent Form": [
        ("pitcher_strikeouts_last_3", "Average strikeouts across the last 3 starts."),
        ("pitcher_strikeouts_last_5", "Average strikeouts across the last 5 starts."),
        ("pitcher_k_rate_last_5", "Average strikeout rate across the last 5 starts."),
        ("pitcher_k_minus_bb_rate_last_5", "Average K-BB rate across the last 5 starts."),
        ("pitcher_pas_last_5", "Average batters faced across the last 5 starts."),
        ("pitcher_pitches_last_5", "Average pitches thrown across the last 5 starts."),
        ("pitcher_strikeouts_last_10", "Average strikeouts across the last 10 starts."),
        ("pitcher_k_rate_last_10", "Average strikeout rate across the last 10 starts."),
        ("pitcher_pas_last_10", "Average batters faced across the last 10 starts."),
    ],
    "Pitcher Skill": [
        ("pitcher_whiff_rate_last_5", "Average whiff rate across the last 5 starts."),
        ("pitcher_csw_rate_last_5", "Average CSW rate across the last 5 starts."),
        ("pitcher_zone_rate_last_5", "Average zone rate across the last 5 starts."),
        (
            "pitcher_first_pitch_strike_rate_last_5",
            "Average first-pitch strike rate across the last 5 starts.",
        ),
        (
            "pitcher_avg_release_speed_last_5",
            "Average release velocity across the last 5 starts.",
        ),
        ("pitcher_avg_spin_rate_last_5", "Average spin rate across the last 5 starts."),
        ("pitcher_max_release_speed_last_5", "Average max velocity across the last 5 starts."),
        (
            "pitcher_lefty_batter_share_last_5",
            "Average left-handed batter share across the last 5 starts.",
        ),
    ],
    "Pitcher Handedness Splits": [
        (
            "pitcher_k_rate_vs_lhh_last_5",
            "Average strikeout rate against left-handed hitters across the last 5 starts.",
        ),
        (
            "pitcher_k_rate_vs_rhh_last_5",
            "Average strikeout rate against right-handed hitters across the last 5 starts.",
        ),
        (
            "pitcher_pas_vs_lhh_last_5",
            "Average plate appearances faced from left-handed hitters across the last 5 starts.",
        ),
        (
            "pitcher_pas_vs_rhh_last_5",
            "Average plate appearances faced from right-handed hitters across the last 5 starts.",
        ),
    ],
    "Pitcher Workload and Leash": [
        (
            "pitcher_innings_pitched_last_5",
            "Average innings pitched across the last 5 starts.",
        ),
        (
            "pitcher_strikeouts_per_inning_last_5",
            "Average strikeouts per inning across the last 5 starts.",
        ),
        (
            "pitcher_pitches_per_inning_last_5",
            "Average pitches per inning across the last 5 starts.",
        ),
        (
            "pitcher_pitches_per_batter_last_5",
            "Average pitches per batter faced across the last 5 starts.",
        ),
        (
            "pitcher_last_inning_reached_last_5",
            "Average final inning reached across the last 5 starts.",
        ),
        (
            "pitcher_max_pitches_last_5",
            "Highest pitch count reached in the last 5 starts.",
        ),
        (
            "pitcher_removed_mid_inning_rate_last_5",
            "Share of the last 5 starts that ended with the pitcher removed before the inning was completed.",
        ),
        (
            "pitcher_workload_stress_last_3",
            "Recent pitch-count burden from the prior 3 starts, scaled by the current rest window.",
        ),
        (
            "pitcher_expected_outs_last_5",
            "Heuristic expected outs for the upcoming start based on recent innings, pitch ceiling, rest, and removal patterns.",
        ),
    ],
    "Weather": [
        ("weather_temperature_f", "Forecast or historical game-time temperature at the home venue."),
        (
            "weather_apparent_temperature_f",
            "Forecast or historical game-time apparent temperature at the home venue.",
        ),
        (
            "weather_relative_humidity_pct",
            "Forecast or historical game-time relative humidity at the home venue.",
        ),
        (
            "weather_precipitation_probability_pct",
            "Forecast or historical game-time precipitation probability at the home venue.",
        ),
        ("weather_wind_speed_mph", "Forecast or historical game-time wind speed at the home venue."),
        ("weather_wind_gusts_mph", "Forecast or historical game-time wind gust speed at the home venue."),
        (
            "weather_venue_has_roof",
            "Static home-venue flag indicating whether the park has a roof or dome structure.",
        ),
    ],
    "Pitch Mix": [
        ("pitcher_ff_share_last_5", "Average four-seam usage share across the last 5 starts."),
        ("pitcher_si_share_last_5", "Average sinker usage share across the last 5 starts."),
        ("pitcher_fc_share_last_5", "Average cutter usage share across the last 5 starts."),
        ("pitcher_sl_share_last_5", "Average slider usage share across the last 5 starts."),
        ("pitcher_cu_share_last_5", "Average curveball usage share across the last 5 starts."),
        ("pitcher_ch_share_last_5", "Average changeup-family usage share across the last 5 starts."),
    ],
    "Opponent Trends": [
        ("opp_strikeouts_last_5", "Average strikeouts by the opponent over the last 5 games."),
        ("opp_k_rate_last_5", "Opponent strikeout rate over the last 5 games."),
        ("opp_whiff_rate_last_5", "Opponent whiff rate over the last 5 games."),
        ("opp_csw_rate_last_5", "Opponent CSW rate over the last 5 games."),
        (
            "opp_first_pitch_strike_rate_last_5",
            "Opponent first-pitch strike rate over the last 5 games.",
        ),
        ("opp_pas_last_5", "Opponent average plate appearances over the last 5 games."),
        (
            "opp_pitcher_k_rate_last_5",
            "Average starter strikeout rate produced by the opponent over the last 5 games.",
        ),
        (
            "opp_strikeouts_vs_hand_last_5",
            "Opponent strikeouts over the last 5 games against the same pitcher handedness.",
        ),
        (
            "opp_k_rate_vs_hand_last_5",
            "Opponent strikeout rate over the last 5 games against the same pitcher handedness.",
        ),
        (
            "opp_whiff_rate_vs_hand_last_5",
            "Opponent whiff rate over the last 5 games against the same pitcher handedness.",
        ),
        (
            "opp_csw_rate_vs_hand_last_5",
            "Opponent CSW rate over the last 5 games against the same pitcher handedness.",
        ),
        (
            "opp_first_pitch_strike_rate_vs_hand_last_5",
            "Opponent first-pitch strike rate over the last 5 games against the same pitcher handedness.",
        ),
        ("opp_pas_vs_hand_last_5", "Opponent plate appearances over the last 5 games vs hand."),
        (
            "opp_pitcher_k_rate_vs_hand_last_5",
            "Average starter strikeout rate produced by the opponent over the last 5 same-hand games.",
        ),
        ("opp_strikeouts_last_10", "Average strikeouts by the opponent over the last 10 games."),
        ("opp_k_rate_last_10", "Opponent strikeout rate over the last 10 games."),
        ("opp_whiff_rate_last_10", "Opponent whiff rate over the last 10 games."),
        ("opp_csw_rate_last_10", "Opponent CSW rate over the last 10 games."),
        (
            "opp_first_pitch_strike_rate_last_10",
            "Opponent first-pitch strike rate over the last 10 games.",
        ),
        ("opp_pas_last_10", "Opponent average plate appearances over the last 10 games."),
        (
            "opp_pitcher_k_rate_last_10",
            "Average starter strikeout rate produced by the opponent over the last 10 games.",
        ),
        (
            "opp_strikeouts_vs_hand_last_10",
            "Opponent strikeouts over the last 10 same-hand games.",
        ),
        (
            "opp_k_rate_vs_hand_last_10",
            "Opponent strikeout rate over the last 10 same-hand games.",
        ),
        (
            "opp_whiff_rate_vs_hand_last_10",
            "Opponent whiff rate over the last 10 same-hand games.",
        ),
        (
            "opp_csw_rate_vs_hand_last_10",
            "Opponent CSW rate over the last 10 same-hand games.",
        ),
        (
            "opp_first_pitch_strike_rate_vs_hand_last_10",
            "Opponent first-pitch strike rate over the last 10 same-hand games.",
        ),
        ("opp_pas_vs_hand_last_10", "Opponent plate appearances over the last 10 same-hand games."),
        (
            "opp_pitcher_k_rate_vs_hand_last_10",
            "Average starter strikeout rate produced by the opponent over the last 10 same-hand games.",
        ),
        ("opp_home_games", "Prior opponent home games available for the split snapshot."),
        ("opp_home_strikeouts", "Total strikeouts by the opponent in prior home games."),
        ("opp_home_pas", "Total plate appearances by the opponent in prior home games."),
        ("opp_home_k_rate", "Opponent strikeout rate in prior home games."),
        (
            "opp_home_games_vs_hand",
            "Prior opponent home games against the same pitcher handedness.",
        ),
        (
            "opp_home_strikeouts_vs_hand",
            "Total strikeouts by the opponent in prior home games against the same pitcher handedness.",
        ),
        (
            "opp_home_pas_vs_hand",
            "Total plate appearances by the opponent in prior home games against the same pitcher handedness.",
        ),
        (
            "opp_home_k_rate_vs_hand",
            "Opponent strikeout rate in prior home games against the same pitcher handedness.",
        ),
        ("opp_away_games", "Prior opponent away games available for the split snapshot."),
        ("opp_away_strikeouts", "Total strikeouts by the opponent in prior away games."),
        ("opp_away_pas", "Total plate appearances by the opponent in prior away games."),
        ("opp_away_k_rate", "Opponent strikeout rate in prior away games."),
        (
            "opp_away_games_vs_hand",
            "Prior opponent away games against the same pitcher handedness.",
        ),
        (
            "opp_away_strikeouts_vs_hand",
            "Total strikeouts by the opponent in prior away games against the same pitcher handedness.",
        ),
        (
            "opp_away_pas_vs_hand",
            "Total plate appearances by the opponent in prior away games against the same pitcher handedness.",
        ),
        (
            "opp_away_k_rate_vs_hand",
            "Opponent strikeout rate in prior away games against the same pitcher handedness.",
        ),
    ],
    "Matchup History": [
        (
            "pitcher_vs_opp_starts_last_365d",
            "Starts by this pitcher against this opponent in the last 365 days.",
        ),
        (
            "pitcher_vs_opp_starts_last_730d",
            "Starts by this pitcher against this opponent in the last 730 days.",
        ),
        (
            "pitcher_vs_opp_avg_strikeouts_last_365d",
            "Average strikeouts by this pitcher against this opponent in the last 365 days.",
        ),
        (
            "pitcher_vs_opp_avg_strikeouts_last_730d",
            "Average strikeouts by this pitcher against this opponent in the last 730 days.",
        ),
        (
            "pitcher_vs_opp_avg_k_rate_last_365d",
            "Average strikeout rate by this pitcher against this opponent in the last 365 days.",
        ),
        (
            "pitcher_vs_opp_avg_k_rate_last_730d",
            "Average strikeout rate by this pitcher against this opponent in the last 730 days.",
        ),
        (
            "pitcher_vs_opp_shrunk_strikeouts_last_365d",
            "Last-365-day pitcher-vs-opponent strikeout average, regressed toward the pitcher's own last-365-day baseline.",
        ),
        (
            "pitcher_vs_opp_shrunk_strikeouts_last_730d",
            "Last-730-day pitcher-vs-opponent strikeout average, regressed toward the pitcher's own last-730-day baseline.",
        ),
        (
            "pitcher_vs_opp_shrunk_k_rate_last_365d",
            "Last-365-day pitcher-vs-opponent strikeout rate, regressed toward the pitcher's own last-365-day baseline.",
        ),
        (
            "pitcher_vs_opp_shrunk_k_rate_last_730d",
            "Last-730-day pitcher-vs-opponent strikeout rate, regressed toward the pitcher's own last-730-day baseline.",
        ),
        ("pitcher_vs_opp_prev_strikeouts", "Most recent strikeout total against this opponent."),
        ("pitcher_vs_opp_days_since_last", "Days since the pitcher last faced this opponent."),
    ],
    "Lineup Matchup": [
        (
            "lineup_bvp_batters_seen_last_365d",
            "Number of hitters in that day's starting lineup with prior plate appearances against the pitcher in the last 365 days.",
        ),
        (
            "lineup_bvp_pas_last_365d",
            "Total prior plate appearances by that day's starting lineup against the pitcher in the last 365 days.",
        ),
        (
            "lineup_bvp_strikeouts_last_365d",
            "Total prior strikeouts by that day's starting lineup against the pitcher in the last 365 days.",
        ),
        (
            "lineup_bvp_k_rate_last_365d",
            "Aggregate strikeout rate of that day's starting lineup against the pitcher in the last 365 days.",
        ),
        (
            "lineup_bvp_avg_batter_k_rate_last_365d",
            "Average hitter-level strikeout rate against the pitcher across that day's starting lineup in the last 365 days.",
        ),
        (
            "lineup_bvp_batters_seen_last_730d",
            "Number of hitters in that day's starting lineup with prior plate appearances against the pitcher in the last 730 days.",
        ),
        (
            "lineup_bvp_pas_last_730d",
            "Total prior plate appearances by that day's starting lineup against the pitcher in the last 730 days.",
        ),
        (
            "lineup_bvp_strikeouts_last_730d",
            "Total prior strikeouts by that day's starting lineup against the pitcher in the last 730 days.",
        ),
        (
            "lineup_bvp_k_rate_last_730d",
            "Aggregate strikeout rate of that day's starting lineup against the pitcher in the last 730 days.",
        ),
        (
            "lineup_bvp_avg_batter_k_rate_last_730d",
            "Average hitter-level strikeout rate against the pitcher across that day's starting lineup in the last 730 days.",
        ),
        (
            "lineup_lefty_share",
            "Projected share of the lineup expected to bat left-handed against that pitcher.",
        ),
        (
            "lineup_righty_share",
            "Projected share of the lineup expected to bat right-handed against that pitcher.",
        ),
        (
            "lineup_batters_with_pitcher_hand_history_last_365d",
            "Number of hitters in the lineup with prior plate appearances against pitchers of this hand in the last 365 days.",
        ),
        (
            "lineup_batters_with_pitcher_hand_history_last_730d",
            "Number of hitters in the lineup with prior plate appearances against pitchers of this hand in the last 730 days.",
        ),
        (
            "lineup_avg_batter_k_rate_vs_pitcher_hand_last_365d",
            "Average hitter strikeout rate versus pitchers of this hand across the lineup in the last 365 days.",
        ),
        (
            "lineup_avg_batter_k_rate_vs_pitcher_hand_last_730d",
            "Average hitter strikeout rate versus pitchers of this hand across the lineup in the last 730 days.",
        ),
        (
            "lineup_lefty_batter_k_rate_vs_pitcher_hand_last_365d",
            "Average strikeout rate versus pitchers of this hand among left-handed lineup hitters in the last 365 days.",
        ),
        (
            "lineup_lefty_batter_k_rate_vs_pitcher_hand_last_730d",
            "Average strikeout rate versus pitchers of this hand among left-handed lineup hitters in the last 730 days.",
        ),
        (
            "lineup_righty_batter_k_rate_vs_pitcher_hand_last_365d",
            "Average strikeout rate versus pitchers of this hand among right-handed lineup hitters in the last 365 days.",
        ),
        (
            "lineup_righty_batter_k_rate_vs_pitcher_hand_last_730d",
            "Average strikeout rate versus pitchers of this hand among right-handed lineup hitters in the last 730 days.",
        ),
        (
            "opp_location_k_rate_vs_hand",
            "Opponent strikeout rate for the relevant home or away context against the same pitcher handedness.",
        ),
        (
            "matchup_weighted_pitcher_k_rate_last_5",
            "Pitcher split strikeout rate across the last 5 starts, weighted by the lineup's expected handedness mix.",
        ),
    ],
}
