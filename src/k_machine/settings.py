from __future__ import annotations

import json
import os
from pathlib import Path

from k_machine.app_paths import ensure_app_storage_ready, writable_root


ensure_app_storage_ready()
SETTINGS_DIR = writable_root() / "settings"
SETTINGS_PATH = SETTINGS_DIR / "app_settings.json"
AUTOMATION_LOG_PATH = SETTINGS_DIR / "automation_runs.json"


DEFAULT_SETTINGS = {
    "odds_api_key": None,
    "line_pull_automation": {
        "enabled": False,
        "hour": 9,
        "minute": 0,
        "last_run_at": None,
        "last_result": None,
        "last_error": None,
        "schedule_source": "internal",
    },
}


def _deep_merge(base: dict, overrides: dict) -> dict:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def load_settings() -> dict:
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    if not SETTINGS_PATH.exists():
        save_settings(dict(DEFAULT_SETTINGS))
    payload = json.loads(SETTINGS_PATH.read_text(encoding="ascii"))
    return _deep_merge(DEFAULT_SETTINGS, payload)


def save_settings(settings: dict) -> Path:
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    normalized = _deep_merge(DEFAULT_SETTINGS, settings)
    SETTINGS_PATH.write_text(json.dumps(normalized, indent=2), encoding="ascii")
    return SETTINGS_PATH


def odds_api_key() -> str | None:
    value = str(load_settings().get("odds_api_key") or "").strip()
    return value or None


def odds_api_key_present() -> bool:
    return odds_api_key() is not None


def effective_odds_api_key() -> str | None:
    return odds_api_key() or str(os.environ.get("ODDS_API_KEY", "")).strip() or None


def effective_odds_api_key_present() -> bool:
    return effective_odds_api_key() is not None


def set_odds_api_key(value: str) -> Path:
    cleaned = str(value or "").strip()
    if not cleaned:
        raise ValueError("Odds API key cannot be empty.")
    settings = load_settings()
    settings["odds_api_key"] = cleaned
    return save_settings(settings)


def clear_odds_api_key() -> Path:
    settings = load_settings()
    settings["odds_api_key"] = None
    return save_settings(settings)


def load_line_pull_automation_settings() -> dict:
    return dict(load_settings().get("line_pull_automation", {}))


def save_line_pull_automation_settings(automation_settings: dict) -> Path:
    settings = load_settings()
    settings["line_pull_automation"] = _deep_merge(
        DEFAULT_SETTINGS["line_pull_automation"],
        automation_settings,
    )
    return save_settings(settings)


def load_automation_run_log() -> list[dict]:
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    if not AUTOMATION_LOG_PATH.exists():
        return []
    payload = json.loads(AUTOMATION_LOG_PATH.read_text(encoding="ascii"))
    return list(payload if isinstance(payload, list) else [])


def append_automation_run_log(entry: dict, *, max_entries: int = 20) -> Path:
    entries = load_automation_run_log()
    entries.insert(0, dict(entry))
    trimmed = entries[:max_entries]
    AUTOMATION_LOG_PATH.write_text(json.dumps(trimmed, indent=2), encoding="ascii")
    return AUTOMATION_LOG_PATH
