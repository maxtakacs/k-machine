from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

from k_machine.config import MODEL_DIR, STARTER_TABLE_PATH


def ensure_model_dir() -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return MODEL_DIR


def read_parquet_quietly(path: Path, **kwargs) -> pd.DataFrame:
    # PyArrow can emit low-signal CPU probe stderr messages in restricted runtimes.
    # Keep parquet reads quiet while still allowing real exceptions to propagate.
    stderr_fd = sys.stderr.fileno()
    saved_stderr_fd = os.dup(stderr_fd)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, stderr_fd)
        return pd.read_parquet(path, **kwargs)
    finally:
        os.dup2(saved_stderr_fd, stderr_fd)
        os.close(saved_stderr_fd)
        os.close(devnull_fd)


def load_starter_table(path: Path | None = None) -> pd.DataFrame:
    starter_path = path or STARTER_TABLE_PATH
    if not starter_path.exists():
        raise FileNotFoundError(
            f"Starter table not found at {starter_path}. "
            "Run scripts/build_training_corpus.py first, then rerun training."
        )
    frame = read_parquet_quietly(starter_path)
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    return frame.sort_values(["game_date", "pitcher", "game_pk"]).reset_index(drop=True)
