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

from k_machine.odds.cache import persist_line_quotes
from k_machine.odds.service import normalize_pitcher_key, normalize_team_code


REQUIRED_COLUMNS = {
    "game_date",
    "pitcher",
    "opponent_team",
    "home_start",
    "line",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Import historical pitcher strikeout betting lines into the permanent local line database."
    )
    parser.add_argument("--input", required=True, help="Path to a CSV or JSON file.")
    return parser.parse_args()


def load_input(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("quotes", payload.get("rows", []))
        return pd.DataFrame(payload)
    raise ValueError("Supported input formats are .csv and .json.")


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    frame = load_input(input_path)
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise KeyError(f"Input file is missing required columns: {sorted(missing)}")

    normalized_quotes: list[dict] = []
    for row in frame.fillna("").to_dict(orient="records"):
        game_date = pd.to_datetime(row["game_date"]).strftime("%Y-%m-%d")
        pitcher = str(row["pitcher"]).strip()
        normalized_quotes.append(
            {
                "game_date": game_date,
                "pitcher": pitcher,
                "pitcher_key": normalize_pitcher_key(pitcher),
                "pitcher_team": normalize_team_code(str(row.get("pitcher_team", ""))),
                "opponent_team": normalize_team_code(str(row["opponent_team"])),
                "home_start": bool(int(row["home_start"])) if str(row["home_start"]).strip() not in {"True", "False"} else str(row["home_start"]).strip() == "True",
                "event_id": str(row.get("event_id", "")),
                "bookmaker_key": str(row.get("bookmaker_key", "import")),
                "bookmaker_title": str(row.get("bookmaker_title", "Imported")),
                "line": float(row["line"]),
                "over_price": (float(row["over_price"]) if str(row.get("over_price", "")).strip() else None),
                "under_price": (float(row["under_price"]) if str(row.get("under_price", "")).strip() else None),
                "source": str(row.get("source", "imported_historical")),
                "retrieved_at": str(row.get("retrieved_at", pd.Timestamp.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"))),
            }
        )

    persistence = persist_line_quotes(normalized_quotes)
    print(
        json.dumps(
            {
                "imported_quotes": len(normalized_quotes),
                "cache_quotes": len(persistence.cache_quotes),
                "history_quotes": len(persistence.history_quotes),
                "selected_lines": len(persistence.selected_lines),
                "new_history_quotes": persistence.new_history_quotes,
                "new_selected_lines": persistence.new_selected_lines,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
