from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from k_machine.config import CORPUS_METADATA_PATH, STARTER_TABLE_PATH
from k_machine.data.corpus import build_training_corpus, save_training_corpus


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the multi-season starter training corpus.")
    parser.add_argument(
        "--start-date",
        default="2023-01-01",
        help="Inclusive start date for the raw Statcast pull.",
    )
    parser.add_argument(
        "--end-date",
        default=date.today().isoformat(),
        help="Inclusive end date for the raw Statcast pull. Defaults to today.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _, starts, metadata = build_training_corpus(args.start_date, args.end_date)
    save_training_corpus(starts, metadata)

    print(json.dumps(metadata, indent=2))
    print(f"Saved starter corpus to {STARTER_TABLE_PATH}")
    print(f"Saved corpus metadata to {CORPUS_METADATA_PATH}")


if __name__ == "__main__":
    main()
