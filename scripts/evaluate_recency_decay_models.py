from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from k_machine.config import OUTPUT_DIR, WEATHER_FEATURES
from k_machine.data.io import load_starter_table
from k_machine.features.baseline import recency_sample_weights
from k_machine.models.training import _fit_weighted_model, save_trained_model, train_feature_model
from k_machine.odds.cache import load_line_history, load_selected_lines
from k_machine.odds.leaderboard import (
    build_ats_leaderboard,
    collect_ats_evaluation_rows,
    summarize_ats_line_database_rows,
)
from k_machine.odds.service import normalize_game_day
from k_machine.predict.service import load_model_bundle
from k_machine.tuning.specs import load_spec, save_spec, spec_model_artifact_paths


DEFAULT_DECAY_DAYS = [60.0, 75.0, 105.0, 120.0]
DEFAULT_PRIOR_SEASON_DISCOUNTS = [1.0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create saved-spec challengers from the active config by varying only the recency decay "
            "constant, then evaluate them with leaderboard-style ATS grading for the current season."
        )
    )
    parser.add_argument(
        "--base-spec",
        default="active",
        help="Saved spec to clone before applying decay-only changes. Defaults to active.",
    )
    parser.add_argument(
        "--decay-days",
        dest="decay_days",
        action="append",
        type=float,
        help="Decay constants to test. Repeat the flag to add more values.",
    )
    parser.add_argument(
        "--prior-season-discount",
        dest="prior_season_discounts",
        action="append",
        type=float,
        help=(
            "Multiplier applied to weights from earlier seasons. Repeat to test multiple values. "
            "1.0 means no extra penalty."
        ),
    )
    parser.add_argument(
        "--season-year",
        type=int,
        default=None,
        help="Season year to grade. Defaults to the latest season present in the synced starter table.",
    )
    parser.add_argument(
        "--name-prefix",
        default=None,
        help="Optional saved-spec prefix. Defaults to '<base-spec>-recency'.",
    )
    parser.add_argument(
        "--report-path",
        default=None,
        help="Optional JSON report path. Defaults to outputs/recency_decay_reports/<base-spec>-season-<year>.json.",
    )
    parser.add_argument(
        "--overwrite-specs",
        action="store_true",
        help="Overwrite any existing saved spec definitions for the generated challengers.",
    )
    parser.add_argument(
        "--walk-forward-splits",
        type=int,
        default=0,
        help=(
            "Walk-forward folds to compute for the generated challengers. Defaults to 0 so the sweep "
            "focuses on saved-artifact creation and leaderboard-style ATS grading."
        ),
    )
    parser.add_argument(
        "--fit-only",
        action="store_true",
        help=(
            "Skip holdout/walk-forward evaluation and fit the final weighted model directly on the full "
            "training frame. Useful for faster leaderboard-only sweeps."
        ),
    )
    parser.add_argument(
        "--exclude-base-spec",
        action="store_true",
        help="Do not include the base spec in the trained/evaluated set.",
    )
    return parser.parse_args()


def _format_decay_label(decay_days: float) -> str:
    if float(decay_days).is_integer():
        return f"{int(decay_days)}d"
    return f"{str(decay_days).replace('.', '-')}" + "d"


def _default_name_prefix(base_spec_name: str) -> str:
    return f"{base_spec_name}-recency"


def _variant_spec_name(*, prefix: str, decay_days: float) -> str:
    return f"{prefix}-{_format_decay_label(decay_days)}"


def _format_prior_season_discount_label(discount: float) -> str:
    return f"psd-{int(round(float(discount) * 100)):03d}pct"


def _variant_grid_spec_name(
    *,
    prefix: str,
    decay_days: float,
    prior_season_discount: float,
    include_discount_label: bool,
) -> str:
    name = _variant_spec_name(prefix=prefix, decay_days=decay_days)
    if include_discount_label:
        name = f"{name}-{_format_prior_season_discount_label(prior_season_discount)}"
    return name


def _season_filter(rows: list[dict], season_year: int) -> list[dict]:
    return [
        row
        for row in rows
        if _line_entry_season_year(row) == int(season_year)
    ]


def _line_entry_season_year(entry: dict) -> int | None:
    game_date = entry.get("game_date")
    if game_date is None:
        return None
    return int(normalize_game_day(pd.to_datetime(game_date)).year)


def _save_decay_variant_spec(
    *,
    base_spec: dict,
    spec_name: str,
    decay_constant_days: float,
    prior_season_discount: float,
    overwrite: bool,
    metrics: dict | None = None,
) -> None:
    base_name = str(base_spec.get("name", "active"))
    save_spec(
        name=spec_name,
        features=list(base_spec.get("features", [])),
        training_window=str(base_spec.get("training_window", "all_available")),
        model_type=str(base_spec.get("model_type", "hist_gradient_boosting_poisson")),
        model_params=dict(base_spec.get("model_params", {})),
        decay_constant_days=float(decay_constant_days),
        prior_season_discount=float(prior_season_discount),
        overwrite=overwrite,
        metrics=metrics,
        notes=(
            f"Weighting challenger cloned from '{base_name}' to test recency and cross-season "
            f"sample weighting for leaderboard-style ATS grading."
        ),
        rationale=(
            "Keeps the active spec feature set, model family, hyperparameters, and training window fixed "
            f"while shifting the exponential recency decay constant to {float(decay_constant_days):g} days "
            f"and the prior-season discount to {float(prior_season_discount):g}."
        ),
        tags=["recency-decay", "prior-season-discount", "ats-eval", f"season-{pd.Timestamp.today().year}"],
        runtime_backend=str(base_spec.get("runtime_backend", "sklearn")),
        artifact_strategy=str(base_spec.get("artifact_strategy", "joblib")),
    )


def _report_path(base_spec_name: str, season_year: int, configured_path: str | None) -> Path:
    if configured_path:
        return Path(configured_path)
    return OUTPUT_DIR / "recency_decay_reports" / f"{base_spec_name}-season-{season_year}.json"


@contextlib.contextmanager
def _offline_safe_weather_augmentation(selected_features: list[str]):
    if any(feature_name in WEATHER_FEATURES for feature_name in selected_features):
        yield
        return

    from k_machine.weather import service as weather_service

    original = weather_service.augment_historical_weather_features
    weather_service.augment_historical_weather_features = lambda starts: starts
    try:
        yield
    finally:
        weather_service.augment_historical_weather_features = original


def _build_cached_training_frame(starts: pd.DataFrame, selected_features: list[str]) -> pd.DataFrame:
    frame = starts.copy()
    frame = frame.sort_values(["pitcher", "game_date", "game_pk"]).copy()

    def rolling_prior_mean(column_name: str, window_size: int, target_name: str) -> None:
        if target_name in frame.columns:
            return
        frame[target_name] = (
            frame.groupby("pitcher", sort=False)[column_name]
            .transform(lambda series: series.shift(1).rolling(window_size, min_periods=3).mean())
        )

    rolling_prior_mean("strikeouts", 10, "pitcher_strikeouts_last_10")
    rolling_prior_mean("pitcher_k_rate", 10, "pitcher_k_rate_last_10")
    rolling_prior_mean("pas", 10, "pitcher_pas_last_10")
    rolling_prior_mean("max_release_speed", 5, "pitcher_max_release_speed_last_5")
    rolling_prior_mean("lefty_batter_share", 5, "pitcher_lefty_batter_share_last_5")
    rolling_prior_mean("si_share", 5, "pitcher_si_share_last_5")
    rolling_prior_mean("fc_share", 5, "pitcher_fc_share_last_5")
    rolling_prior_mean("cu_share", 5, "pitcher_cu_share_last_5")

    missing = [feature_name for feature_name in selected_features if feature_name not in frame.columns]
    if missing:
        raise KeyError(f"Cached starter table is missing required selected features: {missing}")
    return frame


@contextlib.contextmanager
def _precomputed_training_frame(starts: pd.DataFrame, selected_features: list[str]):
    from k_machine.models import training as training_module

    frame = _build_cached_training_frame(starts, selected_features)
    original = training_module.augment_baseline_features
    training_module.augment_baseline_features = lambda _starts: frame.copy()
    try:
        yield
    finally:
        training_module.augment_baseline_features = original


def _train_decay_variant_bundle(
    *,
    starts: pd.DataFrame,
    base_spec: dict,
    spec_name: str,
    decay_constant_days: float,
    prior_season_discount: float,
    walk_forward_splits: int,
    fit_only: bool,
) -> tuple[object, dict]:
    selected_features = list(base_spec.get("features", []))
    model_type = str(base_spec.get("model_type", "hist_gradient_boosting_poisson"))
    model_params = dict(base_spec.get("model_params", {}))
    training_window = str(base_spec.get("training_window", "all_available"))
    training_cutoff = pd.to_datetime(starts["game_date"]).max()

    if fit_only:
        frame = _build_cached_training_frame(starts, selected_features)
        frame = frame[frame["game_date"] <= training_cutoff].sort_values("game_date").reset_index(drop=True)
        sample_weights = recency_sample_weights(
            dates=frame["game_date"],
            cutoff_date=training_cutoff,
            decay_constant_days=decay_constant_days,
            prior_season_discount=prior_season_discount,
        )
        trained_model = _fit_weighted_model(
            model_type=model_type,
            model_params=model_params,
            x_train=frame.loc[:, selected_features],
            y_train=frame["strikeouts"],
            sample_weights=sample_weights,
        )
        metrics = {
            "model_type": model_type,
            "model_params": model_params,
            "training_cutoff": training_cutoff.strftime("%Y-%m-%d"),
            "training_window": training_window,
            "training_start_date": frame["game_date"].min().strftime("%Y-%m-%d"),
            "split_date": None,
            "train_rows": float(len(frame)),
            "test_rows": 0.0,
            "mae": None,
            "rmse": None,
            "r2": None,
            "baseline_mae": None,
            "decay_constant_days": float(decay_constant_days),
            "prior_season_discount": float(prior_season_discount),
            "source_max_date": frame["game_date"].max().strftime("%Y-%m-%d"),
            "feature_count": float(len(selected_features)),
            "test_fraction": 0.0,
            "walk_forward": {
                "enabled": False,
                "split_count": 0,
                "mae": None,
                "rmse": None,
                "r2": None,
                "folds": [],
            },
            "ats": {},
        }
    else:
        trained_model, metrics = train_feature_model(
            starts=starts,
            selected_features=selected_features,
            training_cutoff=training_cutoff,
            decay_constant_days=decay_constant_days,
            prior_season_discount=prior_season_discount,
            training_window=training_window,
            model_type=model_type,
            model_params=model_params,
            test_fraction=0.2,
            walk_forward_splits=walk_forward_splits,
        )
    model_path, metadata_path = spec_model_artifact_paths(spec_name, model_type)
    save_trained_model(
        model=trained_model,
        selected_features=selected_features,
        training_window=training_window,
        model_type=model_type,
        spec_name=spec_name,
        model_params=model_params,
        metrics=metrics,
        model_path=model_path,
        metadata_path=metadata_path,
    )
    _save_decay_variant_spec(
        base_spec=base_spec,
        spec_name=spec_name,
        decay_constant_days=decay_constant_days,
        prior_season_discount=prior_season_discount,
        overwrite=True,
        metrics=metrics,
    )
    return load_model_bundle(model_path, metadata_path)


def _load_base_spec_bundle(base_spec: dict) -> tuple[object, dict]:
    spec_name = str(base_spec.get("name", "active"))
    model_type = str(base_spec.get("model_type", "hist_gradient_boosting_poisson"))
    model_path, metadata_path = spec_model_artifact_paths(spec_name, model_type)
    return load_model_bundle(model_path, metadata_path)


def main() -> None:
    args = parse_args()
    requested_decay_days = args.decay_days or DEFAULT_DECAY_DAYS
    requested_prior_season_discounts = args.prior_season_discounts or DEFAULT_PRIOR_SEASON_DISCOUNTS
    decay_days = [float(value) for value in requested_decay_days]
    prior_season_discounts = [float(value) for value in requested_prior_season_discounts]
    if any(value <= 0.0 for value in decay_days):
        raise ValueError("All decay constants must be positive.")
    if any(value < 0.0 for value in prior_season_discounts):
        raise ValueError("Prior-season discounts must be zero or positive.")

    base_spec = load_spec(args.base_spec)
    base_spec_name = str(base_spec.get("name", args.base_spec))
    name_prefix = args.name_prefix or _default_name_prefix(base_spec_name)
    include_discount_label = len(prior_season_discounts) > 1 or any(value != 1.0 for value in prior_season_discounts)
    variant_configs = [
        {
            "spec_name": _variant_grid_spec_name(
                prefix=name_prefix,
                decay_days=decay_constant_days,
                prior_season_discount=prior_season_discount,
                include_discount_label=include_discount_label,
            ),
            "decay_constant_days": decay_constant_days,
            "prior_season_discount": prior_season_discount,
        }
        for decay_constant_days in decay_days
        for prior_season_discount in prior_season_discounts
    ]

    for config in variant_configs:
        _save_decay_variant_spec(
            base_spec=base_spec,
            spec_name=str(config["spec_name"]),
            decay_constant_days=float(config["decay_constant_days"]),
            prior_season_discount=float(config["prior_season_discount"]),
            overwrite=args.overwrite_specs,
        )

    requested_spec_names = [str(config["spec_name"]) for config in variant_configs]
    if not args.exclude_base_spec:
        requested_spec_names.insert(0, base_spec_name)

    starts = load_starter_table()
    model_bundles: dict[str, tuple[object, dict]] = {}
    with _offline_safe_weather_augmentation(list(base_spec.get("features", []))), _precomputed_training_frame(
        starts,
        list(base_spec.get("features", [])),
    ):
        if not args.exclude_base_spec:
            model_bundles[base_spec_name] = _load_base_spec_bundle(base_spec)
        for config in variant_configs:
            spec_name = str(config["spec_name"])
            model_bundles[spec_name] = _train_decay_variant_bundle(
                starts=starts,
                base_spec=base_spec,
                spec_name=spec_name,
                decay_constant_days=float(config["decay_constant_days"]),
                prior_season_discount=float(config["prior_season_discount"]),
                walk_forward_splits=int(args.walk_forward_splits),
                fit_only=bool(args.fit_only),
            )
    season_year = int(args.season_year or pd.to_datetime(starts["game_date"]).dt.year.max())

    selected_lines = _season_filter(load_selected_lines(), season_year)
    line_history = _season_filter(load_line_history(), season_year)
    evaluation_rows, _ = collect_ats_evaluation_rows(
        starts=starts,
        selected_lines=selected_lines,
        line_history=line_history,
    )
    season_line_database = summarize_ats_line_database_rows(
        selected_lines=selected_lines,
        line_history=line_history,
        evaluation_rows=evaluation_rows,
    )

    leaderboard = build_ats_leaderboard(
        starts=starts,
        model_bundles={spec_name: model_bundles[spec_name] for spec_name in requested_spec_names},
        spec_names=requested_spec_names,
        evaluation_rows=evaluation_rows,
        line_database=season_line_database,
    )

    report_path = _report_path(base_spec_name, season_year, args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "base_spec": {
            "name": base_spec_name,
            "training_window": base_spec.get("training_window"),
            "model_type": base_spec.get("model_type"),
            "model_params": base_spec.get("model_params", {}),
            "decay_constant_days": base_spec.get("decay_constant_days"),
            "prior_season_discount": base_spec.get("prior_season_discount", 1.0),
            "feature_count": len(base_spec.get("features", [])),
        },
        "season_year": season_year,
        "tested_decays": decay_days,
        "tested_prior_season_discounts": prior_season_discounts,
        "walk_forward_splits": int(args.walk_forward_splits),
        "fit_only": bool(args.fit_only),
        "generated_specs": [
            {
                "name": str(config["spec_name"]),
                "decay_constant_days": float(
                    model_bundles[str(config["spec_name"])][1].get("metrics", {}).get("decay_constant_days", 0.0)
                ),
                "prior_season_discount": float(
                    model_bundles[str(config["spec_name"])][1]
                    .get("metrics", {})
                    .get("prior_season_discount", 1.0)
                ),
            }
            for config in variant_configs
        ],
        "requested_specs": requested_spec_names,
        "sync_message": (
            "Loaded the local starter table and trained decay-only challenger specs directly "
            "from the cached corpus."
        ),
        "line_database": season_line_database,
        "leaderboard": leaderboard,
    }
    report_path.write_text(json.dumps(payload, indent=2), encoding="ascii")

    season_window = next((window for window in leaderboard["windows"] if window["key"] == "all_time"), None)
    ranking_rows = season_window["rows"] if season_window is not None else []
    print(f"Saved recency decay evaluation to {report_path}")
    print(f"Season year: {season_year}")
    print(f"Settled season matchups: {season_line_database['settled_matchups']}")
    for index, row in enumerate(ranking_rows, start=1):
        win_rate = row["win_rate"]
        win_rate_text = f"{win_rate:.3f}" if win_rate is not None else "n/a"
        print(
            f"{index}. {row['spec_name']}: win_rate={win_rate_text}, "
            f"graded={row['graded']}, wins={row['wins']}, losses={row['losses']}, pushes={row['pushes']}"
        )


if __name__ == "__main__":
    main()
