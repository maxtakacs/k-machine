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

from k_machine.backtest.reporting import save_backtest_report_bundle
from k_machine.backtest.service import run_historical_backtest
from k_machine.runtime.sync import ensure_runtime_current
from k_machine.tuning.specs import list_saved_specs, load_spec, spec_exists


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay historical starts through the live prediction path.")
    parser.add_argument("--date-from", required=True, help="Backtest start date in YYYY-MM-DD.")
    parser.add_argument("--date-to", help="Backtest end date in YYYY-MM-DD. Defaults to --date-from.")
    parser.add_argument("--pitcher", help="Optional pitcher filter for exact-match or sliced backtests.")
    parser.add_argument("--team", help="Optional opponent team filter, for example LAD.")
    parser.add_argument(
        "--compare-lines",
        action="store_true",
        help="Attach saved historical line context and ATS outcomes when local lines exist.",
    )
    parser.add_argument(
        "--spec",
        action="append",
        dest="spec_names",
        help="Saved spec name to run. Repeat to compare multiple saved specs. Defaults to the active spec.",
    )
    return parser.parse_args()


def _selected_spec_names(args: argparse.Namespace) -> list[str]:
    active_spec = load_spec()
    if not args.spec_names:
        return [str(active_spec.get("name", "active"))]
    selected: list[str] = []
    for spec_name in args.spec_names:
        if not spec_exists(spec_name):
            raise SystemExit(f"Saved spec '{spec_name}' does not exist.")
        selected.append(str(load_spec(spec_name).get("name", spec_name)))
    return list(dict.fromkeys(selected))


def main() -> None:
    args = parse_args()
    selected_spec_names = _selected_spec_names(args)
    date_from = pd.to_datetime(args.date_from)
    date_to = pd.to_datetime(args.date_to or args.date_from)

    sync_result = ensure_runtime_current(requested_spec_names=selected_spec_names)
    saved_spec_lookup = {str(spec["name"]): spec for spec in list_saved_specs()}
    result = run_historical_backtest(
        starts=sync_result.starts,
        model_bundles=sync_result.models,
        selected_spec_names=selected_spec_names,
        date_from=date_from,
        date_to=date_to,
        pitcher=args.pitcher,
        opponent_team=args.team,
        compare_to_line=args.compare_lines,
    )
    saved_report = save_backtest_report_bundle(result, saved_spec_lookup)
    print(
        json.dumps(
            {
                "sync": sync_result.message,
                "report": saved_report,
                "summary": result["summary"],
                "filters": result["filters"],
                "matchup_count": result["matchup_count"],
                "row_count": result["row_count"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
