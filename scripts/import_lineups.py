from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from k_machine.lineups.cache import load_lineup_cache, persist_lineup_snapshot


REQUIRED_COLUMNS = {
    "game_date",
    "team",
    "opponent_team",
    "home_start",
    "batter",
    "lineup_slot",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import projected or confirmed lineups into the local lineup cache.")
    parser.add_argument("--input", required=True, help="Path to a CSV or JSON file.")
    parser.add_argument(
        "--status",
        default="projected",
        choices=["projected", "confirmed"],
        help="Default lineup status if the file does not provide one.",
    )
    parser.add_argument(
        "--source",
        default="manual_import",
        help="Default source label if the file does not provide one.",
    )
    return parser.parse_args()


def load_input(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("rows", payload.get("lineups", payload))
        return pd.DataFrame(payload)
    raise ValueError("Supported input formats are .csv and .json.")


def main() -> None:
    args = parse_args()
    frame = load_input(Path(args.input))
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise KeyError(f"Input file is missing required columns: {sorted(missing)}")

    grouped_rows: dict[tuple[str, str, str, bool], list[dict]] = defaultdict(list)
    for row in frame.fillna("").to_dict(orient="records"):
        game_date = pd.to_datetime(row["game_date"]).strftime("%Y-%m-%d")
        home_start = bool(int(row["home_start"])) if str(row["home_start"]).strip() not in {"True", "False"} else str(row["home_start"]).strip() == "True"
        grouped_rows[(game_date, str(row["team"]).upper(), str(row["opponent_team"]).upper(), home_start)].append(row)

    saved = 0
    for (game_date, team, opponent_team, home_start), rows in grouped_rows.items():
        ordered_rows = sorted(rows, key=lambda row: int(row["lineup_slot"]))
        snapshot = {
            "game_date": game_date,
            "game_pk": int(ordered_rows[0]["game_pk"]) if str(ordered_rows[0].get("game_pk", "")).strip() else None,
            "team": team,
            "opponent_team": opponent_team,
            "home_start": home_start,
            "status": str(ordered_rows[0].get("status", args.status)),
            "source": str(ordered_rows[0].get("source", args.source)),
            "hitters": [
                {
                    "batter": int(row["batter"]),
                    "name": str(row.get("name", "")).strip() or None,
                    "stand": str(row.get("stand", "")).strip() or None,
                    "lineup_slot": int(row["lineup_slot"]),
                }
                for row in ordered_rows
            ],
        }
        persist_lineup_snapshot(snapshot)
        saved += 1

    print(
        json.dumps(
            {
                "saved_lineups": saved,
                "cached_lineups": len(load_lineup_cache()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
