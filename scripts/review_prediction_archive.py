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

from k_machine.archive.reporting import save_prediction_review_bundle
from k_machine.archive.service import build_prediction_archive_review, load_prediction_archive, settle_prediction_archive_rows
from k_machine.runtime.sync import ensure_runtime_current


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Review and settle the local prediction archive.")
    parser.add_argument("--date-from", help="Filter archive rows from this game date in YYYY-MM-DD.")
    parser.add_argument("--date-to", help="Filter archive rows through this game date in YYYY-MM-DD.")
    parser.add_argument("--pitcher", help="Optional pitcher filter.")
    parser.add_argument("--team", help="Optional opponent team filter, for example LAD.")
    parser.add_argument("--spec", help="Optional saved spec filter.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    archive_rows = load_prediction_archive()
    if not archive_rows:
        print(json.dumps({"message": "Prediction archive is empty."}, indent=2))
        return

    sync_result = ensure_runtime_current()
    settled_rows = settle_prediction_archive_rows(starts=sync_result.starts, rows=archive_rows)
    review_result = build_prediction_archive_review(
        settled_rows,
        date_from=(pd.to_datetime(args.date_from) if args.date_from else None),
        date_to=(pd.to_datetime(args.date_to) if args.date_to else None),
        pitcher=args.pitcher,
        opponent_team=args.team,
        spec_name=args.spec,
    )
    saved_report = save_prediction_review_bundle(review_result)
    print(
        json.dumps(
            {
                "sync": sync_result.message,
                "row_count": review_result["row_count"],
                "filters": review_result["filters"],
                "summary": review_result["summary"],
                "report": saved_report,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
