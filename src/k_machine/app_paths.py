from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


APP_NAME = "K-Machine"
APP_HOME_ENV = "K_MACHINE_HOME"
PACKAGED_RUNTIME_ENV = "K_MACHINE_PACKAGED"
BUNDLE_ROOT_ENV = "K_MACHINE_BUNDLE_ROOT"
BOOTSTRAP_FILES = [
    "outputs/starter_game_table.parquet",
    "outputs/corpus_metadata.json",
    "outputs/extensive_feature_impact_report.json",
    "outputs/extensive_feature_impact_report.csv",
]
BOOTSTRAP_DIRS = [
    "feature_specs",
    "models",
    "data/raw",
]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def is_packaged_runtime() -> bool:
    return bool(getattr(sys, "frozen", False) or os.environ.get(PACKAGED_RUNTIME_ENV) == "1")


def bundle_root() -> Path:
    configured_root = os.environ.get(BUNDLE_ROOT_ENV, "").strip()
    if configured_root:
        return Path(configured_root).expanduser().resolve()
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass).resolve()
        return Path(sys.executable).resolve().parent
    return repo_root()


def default_user_root() -> Path:
    return Path.home() / "Library" / "Application Support" / APP_NAME


def writable_root() -> Path:
    configured_root = os.environ.get(APP_HOME_ENV, "").strip()
    if configured_root:
        return Path(configured_root).expanduser().resolve()
    if is_packaged_runtime():
        return default_user_root()
    return repo_root()


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _copy_missing_file(source_path: Path, target_path: Path) -> None:
    if not source_path.exists() or target_path.exists():
        return
    ensure_directory(target_path.parent)
    shutil.copy2(source_path, target_path)


def _copy_missing_tree(source_dir: Path, target_dir: Path) -> None:
    if not source_dir.exists():
        return
    ensure_directory(target_dir)
    for source_path in source_dir.rglob("*"):
        if source_path.is_dir():
            continue
        relative_path = source_path.relative_to(source_dir)
        target_path = target_dir / relative_path
        if target_path.exists():
            continue
        ensure_directory(target_path.parent)
        shutil.copy2(source_path, target_path)


def ensure_app_storage_ready() -> Path:
    root = writable_root()
    ensure_directory(root)
    ensure_directory(root / "data")
    ensure_directory(root / "data" / "raw")
    ensure_directory(root / "data" / "odds")
    ensure_directory(root / "data" / "lineups")
    ensure_directory(root / "data" / "predictions")
    ensure_directory(root / "data" / "weather")
    ensure_directory(root / "docs")
    ensure_directory(root / "models")
    ensure_directory(root / "outputs")
    ensure_directory(root / "feature_specs")
    ensure_directory(root / ".mplconfig")
    ensure_directory(root / "settings")
    if not is_packaged_runtime():
        return root

    source_root = bundle_root()
    for relative_dir in BOOTSTRAP_DIRS:
        _copy_missing_tree(source_root / relative_dir, root / relative_dir)
    for relative_file in BOOTSTRAP_FILES:
        _copy_missing_file(source_root / relative_file, root / relative_file)
    return root
