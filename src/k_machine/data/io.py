from __future__ import annotations

from pathlib import Path

import pandas as pd

from k_machine.config import MODEL_DIR, STARTER_TABLE_PATH


def ensure_model_dir() -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return MODEL_DIR


def load_starter_table(path: Path | None = None) -> pd.DataFrame:
    starter_path = path or STARTER_TABLE_PATH
    if not starter_path.exists():
        raise FileNotFoundError(
            f"Starter table not found at {starter_path}. "
            "Run scripts/build_training_corpus.py first, then rerun training."
        )
    frame = pd.read_parquet(starter_path)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    return frame.sort_values(["game_date", "pitcher", "game_pk"]).reset_index(drop=True)
