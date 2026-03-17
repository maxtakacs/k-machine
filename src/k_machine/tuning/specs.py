from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from k_machine.config import (
    BASELINE_FEATURES,
    DEFAULT_MODEL_TYPE,
    DEFAULT_TRAINING_WINDOW,
    FEATURE_CATALOG,
    FEATURE_SPEC_DIR,
    MODEL_CATALOG,
    TRAINING_WINDOW_PRESETS,
)


ACTIVE_SPEC_NAME = "active"


def _spec_path(name: str) -> Path:
    FEATURE_SPEC_DIR.mkdir(parents=True, exist_ok=True)
    return FEATURE_SPEC_DIR / f"{name}.json"


def _sanitize_spec_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-_.")
    if not cleaned:
        raise ValueError("Spec name must contain at least one letter or number.")
    return cleaned.lower()


def available_feature_names() -> set[str]:
    names: set[str] = set()
    for group_features in FEATURE_CATALOG.values():
        for feature_name, _ in group_features:
            names.add(feature_name)
    return names


def normalize_feature_selection(features: list[str]) -> list[str]:
    valid_names = available_feature_names()
    cleaned = [feature for feature in features if feature in valid_names]
    deduped = list(dict.fromkeys(cleaned))
    if not deduped:
        raise ValueError("At least one valid feature must be selected.")
    return deduped


def normalize_training_window(training_window: str | None) -> str:
    selected = (training_window or DEFAULT_TRAINING_WINDOW).strip()
    if selected not in TRAINING_WINDOW_PRESETS:
        raise ValueError(f"Unknown training window '{selected}'.")
    return selected


def normalize_model_type(model_type: str | None) -> str:
    selected = (model_type or DEFAULT_MODEL_TYPE).strip()
    if selected not in MODEL_CATALOG:
        raise ValueError(f"Unknown model type '{selected}'.")
    return selected


def ensure_default_specs() -> None:
    active_path = _spec_path(ACTIVE_SPEC_NAME)
    if not active_path.exists():
        payload = {
            "name": ACTIVE_SPEC_NAME,
            "features": BASELINE_FEATURES,
            "training_window": DEFAULT_TRAINING_WINDOW,
            "model_type": DEFAULT_MODEL_TYPE,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "notes": "Auto-generated active spec from baseline feature set.",
        }
        active_path.write_text(json.dumps(payload, indent=2), encoding="ascii")


def load_spec(name: str = ACTIVE_SPEC_NAME) -> dict:
    ensure_default_specs()
    path = _spec_path(name)
    if not path.exists():
        raise FileNotFoundError(f"Feature spec '{name}' does not exist.")
    payload = json.loads(path.read_text(encoding="ascii"))
    payload.setdefault("training_window", DEFAULT_TRAINING_WINDOW)
    payload.setdefault("model_type", DEFAULT_MODEL_TYPE)
    return payload


def save_spec(
    *,
    name: str,
    features: list[str],
    training_window: str = DEFAULT_TRAINING_WINDOW,
    model_type: str = DEFAULT_MODEL_TYPE,
    overwrite: bool = False,
    metrics: dict | None = None,
    notes: str | None = None,
) -> Path:
    ensure_default_specs()
    cleaned_name = _sanitize_spec_name(name)
    path = _spec_path(cleaned_name)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Feature spec '{cleaned_name}' already exists. Enable overwrite to replace it."
        )
    payload = {
        "name": cleaned_name,
        "features": normalize_feature_selection(features),
        "training_window": normalize_training_window(training_window),
        "model_type": normalize_model_type(model_type),
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "notes": notes,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="ascii")
    return path


def save_active_spec(
    features: list[str],
    *,
    training_window: str = DEFAULT_TRAINING_WINDOW,
    model_type: str = DEFAULT_MODEL_TYPE,
    metrics: dict | None = None,
) -> Path:
    return save_spec(
        name=ACTIVE_SPEC_NAME,
        features=features,
        training_window=training_window,
        model_type=model_type,
        overwrite=True,
        metrics=metrics,
        notes="Auto-saved from the feature tuner.",
    )


def list_saved_specs() -> list[dict]:
    ensure_default_specs()
    specs = []
    for path in sorted(FEATURE_SPEC_DIR.glob("*.json")):
        payload = json.loads(path.read_text(encoding="ascii"))
        specs.append(
            {
                "name": payload.get("name", path.stem),
                "feature_count": len(payload.get("features", [])),
                "saved_at": payload.get("saved_at"),
            }
        )
    return specs
