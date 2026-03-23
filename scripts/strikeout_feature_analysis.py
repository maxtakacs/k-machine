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

from k_machine.analysis.feature_impact import generate_feature_impact_report
from k_machine.config import OUTPUT_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the shared feature-impact ranking report for strikeout models."
    )
    parser.add_argument(
        "--spec-name",
        default="active",
        help="Saved spec to use as the anchor/reference for the shared feature-impact report.",
    )
    parser.add_argument(
        "--output-path",
        default=str(OUTPUT_DIR / "feature_impact_report.json"),
        help="Where to write the JSON feature-impact report.",
    )
    parser.add_argument(
        "--csv-path",
        default=str(OUTPUT_DIR / "feature_impact_report.csv"),
        help="Where to write the sorted per-feature CSV ranking.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = generate_feature_impact_report(
        spec_name=args.spec_name,
        output_path=Path(args.output_path),
        csv_path=Path(args.csv_path),
    )

    print(json.dumps(payload, indent=2))
    print(f"Saved feature-impact report to {args.output_path}")
    print(f"Saved feature ranking CSV to {args.csv_path}")


if __name__ == "__main__":
    main()
