from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from k_machine.archive.service import (
    build_single_prediction_archive_rows,
    build_slate_prediction_archive_rows,
    persist_prediction_archive_rows,
)
from k_machine.config import DEFAULT_MODEL_TYPE, MODEL_CATALOG
from k_machine.features.baseline import resolve_pitcher_name
from k_machine.lineups.service import build_matchup_lineup_context
from k_machine.odds.service import build_matchup_line_context, line_context_to_comparison
from k_machine.predict.service import predict_matchup
from k_machine.runtime.sync import ensure_runtime_current
from k_machine.slate.service import DEFAULT_UPCOMING_SEARCH_DAYS, project_daily_slate
from k_machine.tuning.specs import load_spec, list_saved_specs, normalize_model_type, spec_exists


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict strikeouts for a selected pitcher vs team.")
    parser.add_argument("--pitcher", help='Pitcher name, for example "Zac Gallen".')
    parser.add_argument("--team", help='Opponent team code, for example "LAD".')
    parser.add_argument(
        "--cutoff-date",
        default=pd.Timestamp.today().strftime("%Y-%m-%d"),
        help="Prediction cutoff date in YYYY-MM-DD. Defaults to today.",
    )
    parser.add_argument(
        "--today",
        action="store_true",
        help=(
            "Project the next available regular-season or postseason slate starting from today. "
            "If there are no games today, the script searches ahead up to 30 days."
        ),
    )
    parser.add_argument(
        "--slate-date",
        help=(
            "Project the next available regular-season or postseason slate starting from this date "
            "in YYYY-MM-DD."
        ),
    )
    parser.add_argument(
        "--upcoming-window-days",
        type=int,
        default=DEFAULT_UPCOMING_SEARCH_DAYS,
        help="How many days ahead slate mode may search. Defaults to 30.",
    )
    parser.add_argument(
        "--home-start",
        choices=["home", "away"],
        default="home",
        help="Whether to assume the selected pitcher is pitching at home or away.",
    )
    parser.add_argument(
        "--developer-mode",
        action="store_true",
        help="Developer mode for historical cutoff testing and feature inspection.",
    )
    parser.add_argument(
        "--compare-lines",
        action="store_true",
        help=(
            "Compare the prediction to a cached historical strikeout line for past dates, "
            "or to a live The Odds API line for today/future dates when ODDS_API_KEY is set."
        ),
    )
    parser.add_argument(
        "--spec",
        action="append",
        dest="spec_names",
        help=(
            "Saved spec name to run. Repeat this flag to compare multiple saved specs at once. "
            "Defaults to the active spec."
        ),
    )
    parser.add_argument(
        "--model-type",
        action="append",
        dest="legacy_model_types",
        help=(
            "Deprecated compatibility flag. Prefer --spec. If provided, the value must resolve "
            "to an existing saved spec or to a model type that maps to exactly one saved spec."
        ),
    )
    return parser.parse_args()


def _selected_spec_names(args: argparse.Namespace) -> list[str]:
    active_spec = load_spec()
    if args.spec_names:
        selected = []
        for spec_name in args.spec_names:
            if not spec_exists(spec_name):
                raise SystemExit(f"Saved spec '{spec_name}' does not exist.")
            selected.append(str(load_spec(spec_name).get("name", spec_name)))
        return list(dict.fromkeys(selected))

    if args.legacy_model_types:
        saved_specs = list_saved_specs()
        resolved: list[str] = []
        for raw_value in args.legacy_model_types:
            if spec_exists(raw_value):
                resolved.append(str(load_spec(raw_value).get("name", raw_value)))
                continue
            model_type = normalize_model_type(raw_value)
            matches = [str(spec["name"]) for spec in saved_specs if spec.get("model_type") == model_type]
            if len(matches) == 1:
                resolved.append(matches[0])
                continue
            if not matches:
                raise SystemExit(
                    f"No saved specs use model type '{model_type}'. Create one in the Model Tuner or use --spec."
                )
            raise SystemExit(
                f"Model type '{model_type}' maps to multiple saved specs ({', '.join(matches)}). Use --spec instead."
            )
        return list(dict.fromkeys(resolved))

    return [str(active_spec.get("name", "active"))]


def _run_single_matchup(args: argparse.Namespace, selected_spec_names: list[str]) -> None:
    sync_result = ensure_runtime_current(requested_spec_names=selected_spec_names)
    starts = sync_result.starts
    cutoff_date = pd.to_datetime(args.cutoff_date)
    source_max_date = starts["game_date"].max()
    print(json.dumps({"sync": sync_result.message}, indent=2))
    if cutoff_date > source_max_date:
        print(
            json.dumps(
                {
                    "warning": (
                        f"Requested cutoff {cutoff_date.date()} is later than the latest local data "
                        f"point {source_max_date.date()}. Prediction will use all data currently cached."
                    )
                },
                indent=2,
            )
        )

    results: list[dict] = []
    line_context = None
    resolved_pitcher = resolve_pitcher_name(starts, args.pitcher)
    pitcher_history = starts.loc[starts["player_name"] == resolved_pitcher, "pitcher_team"].dropna()
    resolved_pitcher_team = str(pitcher_history.iloc[-1]).upper() if not pitcher_history.empty else None
    lineup_context = build_matchup_lineup_context(
        starts=starts,
        pitcher=args.pitcher,
        pitcher_team=resolved_pitcher_team or "",
        opponent_team=args.team,
        game_date=cutoff_date,
        home_start=bool(1 if args.home_start == "home" else 0),
        attempt_final_confirmation=True,
    )
    if args.compare_lines:
        line_context = build_matchup_line_context(
            starts=starts,
            pitcher=args.pitcher,
            opponent_team=args.team,
            game_date=cutoff_date,
            home_start=bool(1 if args.home_start == "home" else 0),
            refresh_live=pd.to_datetime(cutoff_date).normalize() >= pd.Timestamp.today().normalize(),
        )
    for spec_name in selected_spec_names:
        model, metadata = sync_result.models[spec_name]
        model_type = metadata.get("model_type", DEFAULT_MODEL_TYPE)
        try:
            result = predict_matchup(
                starts=starts,
                model=model,
                metadata=metadata,
                pitcher=args.pitcher,
                opponent_team=args.team,
                cutoff_date=cutoff_date,
                home_start=1 if args.home_start == "home" else 0,
                pitcher_team=resolved_pitcher_team,
                lineup_context=lineup_context,
            )
            result["developer_mode"] = args.developer_mode
            result["spec_name"] = spec_name
            result["model_type"] = model_type
            result["model_label"] = MODEL_CATALOG[model_type]["label"]
            result["error"] = None
            if args.compare_lines:
                result["line_comparison"] = line_context_to_comparison(
                    line_context=line_context or {},
                    predicted_strikeouts=float(result["predicted_strikeouts"]),
                    game_date=cutoff_date,
                )
        except Exception as exc:  # noqa: BLE001
            result = {
                "pitcher": args.pitcher,
                "pitcher_team": None,
                "opponent_team": args.team.upper(),
                "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
                "home_start": bool(1 if args.home_start == "home" else 0),
                "predicted_strikeouts": None,
                "feature_row": {},
                "model_metrics": metadata.get("metrics", {}),
                "developer_mode": args.developer_mode,
                "spec_name": spec_name,
                "model_type": model_type,
                "model_label": MODEL_CATALOG[model_type]["label"],
                "lineup": {
                    "available": False,
                    "status": "error",
                    "source": "none",
                    "message": str(exc),
                    "is_official": False,
                    "official_last_checked_at": None,
                    "official_last_check_result": "lookup_error",
                    "derived_from_game_pk": None,
                    "derived_from_pitcher_hand": None,
                    "replacement_count": 0,
                    "replacement_details": [],
                    "hitters": [],
                    "used_lineup_features": False,
                    "lineup_feature_count": 0,
                    "lineup_feature_values": {},
                },
                "line_comparison": None,
                "error": str(exc),
            }
        results.append(result)
    if results and not args.developer_mode:
        try:
            archive_rows = build_single_prediction_archive_rows(
                results=results,
                pitcher=args.pitcher,
                opponent_team=args.team,
                cutoff_date=cutoff_date,
                home_start=bool(1 if args.home_start == "home" else 0),
                compare_to_line_requested=args.compare_lines,
                developer_mode=args.developer_mode,
                request_origin="cli",
            )
            archive_status = persist_prediction_archive_rows(starts=starts, new_rows=archive_rows)
            print(json.dumps({"archive": archive_status}, indent=2))
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"archive_warning": str(exc)}, indent=2))
    print(json.dumps({"results": results, "selected_specs": selected_spec_names}, indent=2))


def _run_slate_mode(args: argparse.Namespace, selected_spec_names: list[str]) -> None:
    start_date = pd.to_datetime(args.slate_date or pd.Timestamp.today()).normalize()
    sync_result = ensure_runtime_current(requested_spec_names=selected_spec_names)
    starts = sync_result.starts
    source_max_date = starts["game_date"].max()
    print(json.dumps({"sync": sync_result.message}, indent=2))

    slate_result = project_daily_slate(
        starts=starts,
        model_bundles=sync_result.models,
        selected_spec_names=selected_spec_names,
        game_date=start_date,
        compare_to_line=args.compare_lines,
        search_upcoming=True,
        max_days_ahead=args.upcoming_window_days,
    )
    if slate_result.get("selected_date"):
        actual_date = pd.to_datetime(slate_result["selected_date"])
        cutoff_date = actual_date - pd.Timedelta(days=1)
        if cutoff_date > source_max_date:
            print(
                json.dumps(
                    {
                        "warning": (
                            f"Resolved slate date {actual_date.date()} uses cutoff {cutoff_date.date()}, "
                            f"which is later than the latest local data point {source_max_date.date()}. "
                            "Predictions will use all data currently cached."
                        )
                    },
                    indent=2,
                )
            )
    else:
        print(json.dumps({"message": "No upcoming games could be found."}, indent=2))

    archive_rows = build_slate_prediction_archive_rows(
        slate_result=slate_result,
        request_origin="cli",
    )
    if archive_rows:
        try:
            archive_status = persist_prediction_archive_rows(starts=starts, new_rows=archive_rows)
            print(json.dumps({"archive": archive_status}, indent=2))
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"archive_warning": str(exc)}, indent=2))
    print(json.dumps({"slate": slate_result}, indent=2))


def main() -> None:
    args = parse_args()
    selected_spec_names = _selected_spec_names(args)
    slate_mode = args.today or args.slate_date is not None
    if args.today and args.slate_date:
        raise SystemExit("Use either --today or --slate-date, not both.")
    if slate_mode:
        if args.pitcher or args.team:
            raise SystemExit("Slate mode does not accept --pitcher or --team.")
        _run_slate_mode(args, selected_spec_names)
        return

    if not args.pitcher or not args.team:
        raise SystemExit(
            "Single-matchup mode requires both --pitcher and --team. "
            "Use --today or --slate-date for automatic daily slate predictions."
        )
    _run_single_matchup(args, selected_spec_names)


if __name__ == "__main__":
    main()
