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
    MODEL_DIR,
    MODEL_CATALOG,
    MODEL_HYPERPARAMETER_CATALOG,
    TRAINING_WINDOW_PRESETS,
    model_artifact_paths,
)


ACTIVE_SPEC_NAME = "active"
SPEC_MODEL_DIR = MODEL_DIR / "specs"


def _spec_path(name: str) -> Path:
    FEATURE_SPEC_DIR.mkdir(parents=True, exist_ok=True)
    return FEATURE_SPEC_DIR / f"{name}.json"


def spec_model_artifact_paths(name: str, model_type: str) -> tuple[Path, Path]:
    cleaned_name = _sanitize_spec_name(name)
    normalized_model_type = normalize_model_type(model_type)
    if cleaned_name == ACTIVE_SPEC_NAME:
        return model_artifact_paths(normalized_model_type)
    SPEC_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return (
        SPEC_MODEL_DIR / f"{cleaned_name}.joblib",
        SPEC_MODEL_DIR / f"{cleaned_name}.metadata.json",
    )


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


def default_model_params(model_type: str | None) -> dict[str, object]:
    normalized_model_type = normalize_model_type(model_type)
    config = MODEL_HYPERPARAMETER_CATALOG.get(normalized_model_type, {})
    fields = config.get("fields", [])
    return {str(field["name"]): field.get("default") for field in fields}


def _coerce_model_param(field: dict, raw_value: object) -> object:
    coerce = str(field.get("coerce", "auto"))
    if raw_value is None:
        return field.get("default")
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if stripped == "":
            return None if coerce.startswith("optional_") else field.get("default")
        raw_value = stripped

    if coerce == "int":
        return int(raw_value)
    if coerce == "optional_int":
        return int(raw_value) if raw_value is not None else None
    if coerce == "float":
        return float(raw_value)
    if coerce == "optional_float":
        return float(raw_value) if raw_value is not None else None
    if coerce == "auto":
        if not isinstance(raw_value, str):
            return raw_value
        lowered = raw_value.casefold()
        if lowered in {"none", "null"}:
            return None
        if lowered in {"true", "false"}:
            return lowered == "true"
        try:
            return int(raw_value)
        except ValueError:
            pass
        try:
            return float(raw_value)
        except ValueError:
            return raw_value
    return raw_value


def normalize_model_params(model_type: str | None, model_params: dict[str, object] | None = None) -> dict[str, object]:
    normalized_model_type = normalize_model_type(model_type)
    provided_params = model_params or {}
    defaults = default_model_params(normalized_model_type)
    fields = MODEL_HYPERPARAMETER_CATALOG.get(normalized_model_type, {}).get("fields", [])

    normalized_params: dict[str, object] = {}
    for field in fields:
        field_name = str(field["name"])
        raw_value = provided_params.get(field_name, defaults.get(field_name))
        normalized_params[field_name] = _coerce_model_param(field, raw_value)
    return normalized_params


def ensure_default_specs() -> None:
    active_path = _spec_path(ACTIVE_SPEC_NAME)
    if not active_path.exists():
        payload = {
            "name": ACTIVE_SPEC_NAME,
            "features": BASELINE_FEATURES,
            "training_window": DEFAULT_TRAINING_WINDOW,
            "model_type": DEFAULT_MODEL_TYPE,
            "model_params": default_model_params(DEFAULT_MODEL_TYPE),
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "notes": "Auto-generated active spec from baseline feature set.",
        }
        active_path.write_text(json.dumps(payload, indent=2), encoding="ascii")


def load_spec(name: str = ACTIVE_SPEC_NAME) -> dict:
    ensure_default_specs()
    cleaned_name = _sanitize_spec_name(name)
    path = _spec_path(cleaned_name)
    if not path.exists():
        raise FileNotFoundError(f"Feature spec '{cleaned_name}' does not exist.")
    payload = json.loads(path.read_text(encoding="ascii"))
    payload["name"] = payload.get("name", cleaned_name)
    payload.setdefault("training_window", DEFAULT_TRAINING_WINDOW)
    payload.setdefault("model_type", DEFAULT_MODEL_TYPE)
    payload["model_params"] = normalize_model_params(
        payload.get("model_type", DEFAULT_MODEL_TYPE),
        payload.get("model_params", {}),
    )
    payload.pop("lineup_mode", None)
    return payload


def spec_exists(name: str) -> bool:
    return _spec_path(_sanitize_spec_name(name)).exists()


def save_spec(
    *,
    name: str,
    features: list[str],
    training_window: str = DEFAULT_TRAINING_WINDOW,
    model_type: str = DEFAULT_MODEL_TYPE,
    model_params: dict[str, object] | None = None,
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
    normalized_features = normalize_feature_selection(features)
    payload = {
        "name": cleaned_name,
        "features": normalized_features,
        "training_window": normalize_training_window(training_window),
        "model_type": normalize_model_type(model_type),
        "model_params": normalize_model_params(model_type, model_params),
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
    model_params: dict[str, object] | None = None,
    metrics: dict | None = None,
) -> Path:
    return save_spec(
        name=ACTIVE_SPEC_NAME,
        features=features,
        training_window=training_window,
        model_type=model_type,
        model_params=model_params,
        overwrite=True,
        metrics=metrics,
        notes="Auto-saved from the model tuner.",
    )


def list_saved_specs() -> list[dict]:
    ensure_default_specs()
    specs = []
    for path in sorted(FEATURE_SPEC_DIR.glob("*.json")):
        payload = json.loads(path.read_text(encoding="ascii"))
        spec_name = payload.get("name", path.stem)
        model_type = payload.get("model_type", DEFAULT_MODEL_TYPE)
        model_path, metadata_path = spec_model_artifact_paths(spec_name, model_type)
        specs.append(
            {
                "name": spec_name,
                "feature_count": len(payload.get("features", [])),
                "model_type": model_type,
                "model_params": normalize_model_params(
                    model_type,
                    payload.get("model_params", default_model_params(model_type)),
                ),
                "training_window": payload.get("training_window", DEFAULT_TRAINING_WINDOW),
                "notes": payload.get("notes"),
                "is_active": spec_name == ACTIVE_SPEC_NAME,
                "has_trained_model": model_path.exists() and metadata_path.exists(),
                "saved_at": payload.get("saved_at"),
            }
        )
    return specs


def rename_spec(current_name: str, new_name: str, *, overwrite: bool = False) -> Path:
    cleaned_current_name = _sanitize_spec_name(current_name)
    cleaned_new_name = _sanitize_spec_name(new_name)
    if cleaned_current_name == ACTIVE_SPEC_NAME:
        raise ValueError("The active spec cannot be renamed.")

    current_path = _spec_path(cleaned_current_name)
    if not current_path.exists():
        raise FileNotFoundError(f"Feature spec '{cleaned_current_name}' does not exist.")

    new_path = _spec_path(cleaned_new_name)
    if new_path.exists() and not overwrite:
        raise FileExistsError(f"Feature spec '{cleaned_new_name}' already exists.")

    payload = load_spec(cleaned_current_name)
    old_model_path, old_metadata_path = spec_model_artifact_paths(cleaned_current_name, payload.get("model_type", DEFAULT_MODEL_TYPE))
    new_model_path, new_metadata_path = spec_model_artifact_paths(cleaned_new_name, payload.get("model_type", DEFAULT_MODEL_TYPE))

    payload["name"] = cleaned_new_name
    new_path.write_text(json.dumps(payload, indent=2), encoding="ascii")
    if new_path != current_path:
        current_path.unlink()

    if old_model_path.exists():
        new_model_path.parent.mkdir(parents=True, exist_ok=True)
        if new_model_path.exists():
            new_model_path.unlink()
        old_model_path.replace(new_model_path)
    if old_metadata_path.exists():
        new_metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = json.loads(old_metadata_path.read_text(encoding="ascii"))
        metadata["spec_name"] = cleaned_new_name
        metadata["model_name"] = new_model_path.stem
        new_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="ascii")
        old_metadata_path.unlink()
    return new_path


def delete_spec(name: str) -> None:
    cleaned_name = _sanitize_spec_name(name)
    if cleaned_name == ACTIVE_SPEC_NAME:
        raise ValueError("The active spec cannot be deleted.")

    spec = load_spec(cleaned_name)
    spec_path = _spec_path(cleaned_name)
    if spec_path.exists():
        spec_path.unlink()

    model_path, metadata_path = spec_model_artifact_paths(cleaned_name, spec.get("model_type", DEFAULT_MODEL_TYPE))
    if model_path.exists():
        model_path.unlink()
    if metadata_path.exists():
        metadata_path.unlink()
