from __future__ import annotations

import json
import re
import shutil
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
    model_artifact_extension,
    model_artifact_paths,
    model_artifact_strategy,
    model_runtime_backend,
)


ACTIVE_SPEC_NAME = "active"
SPEC_MODEL_DIR = MODEL_DIR / "specs"
DEFAULT_DECAY_CONSTANT_DAYS = 90.0
DEFAULT_PRIOR_SEASON_DISCOUNT = 1.0
DEFAULT_RUNTIME_BACKEND = "sklearn"
DEFAULT_ARTIFACT_STRATEGY = "joblib"


def _spec_path(name: str) -> Path:
    FEATURE_SPEC_DIR.mkdir(parents=True, exist_ok=True)
    return FEATURE_SPEC_DIR / f"{name}.json"


def spec_model_artifact_paths(name: str, model_type: str) -> tuple[Path, Path]:
    cleaned_name = _sanitize_spec_name(name)
    normalized_model_type = normalize_model_type(model_type)
    if cleaned_name == ACTIVE_SPEC_NAME:
        return model_artifact_paths(normalized_model_type)
    artifact_extension = model_artifact_extension(normalized_model_type)
    SPEC_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return (
        SPEC_MODEL_DIR / f"{cleaned_name}{artifact_extension}",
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


def normalize_tags(tags: list[str] | str | None) -> list[str]:
    if tags is None:
        return []
    raw_values = tags if isinstance(tags, list) else str(tags).split(",")
    cleaned = [str(value).strip() for value in raw_values if str(value).strip()]
    return list(dict.fromkeys(cleaned))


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
    metrics = payload.get("metrics") or {}
    payload["name"] = payload.get("name", cleaned_name)
    payload.setdefault("training_window", DEFAULT_TRAINING_WINDOW)
    payload.setdefault("model_type", DEFAULT_MODEL_TYPE)
    payload["model_params"] = normalize_model_params(
        payload.get("model_type", DEFAULT_MODEL_TYPE),
        payload.get("model_params", {}),
    )
    payload["metrics"] = metrics
    payload["decay_constant_days"] = float(
        payload.get(
            "decay_constant_days",
            metrics.get("decay_constant_days", DEFAULT_DECAY_CONSTANT_DAYS),
        )
    )
    payload["prior_season_discount"] = float(
        payload.get(
            "prior_season_discount",
            metrics.get("prior_season_discount", DEFAULT_PRIOR_SEASON_DISCOUNT),
        )
    )
    payload["tags"] = normalize_tags(payload.get("tags"))
    payload.setdefault("rationale", None)
    payload.setdefault("runtime_backend", model_runtime_backend(payload["model_type"]))
    payload.setdefault("artifact_strategy", model_artifact_strategy(payload["model_type"]))
    payload.setdefault("promoted_from", None)
    payload.setdefault("promoted_at", None)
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
    decay_constant_days: float = DEFAULT_DECAY_CONSTANT_DAYS,
    prior_season_discount: float = DEFAULT_PRIOR_SEASON_DISCOUNT,
    overwrite: bool = False,
    metrics: dict | None = None,
    notes: str | None = None,
    rationale: str | None = None,
    tags: list[str] | str | None = None,
    runtime_backend: str | None = None,
    artifact_strategy: str | None = None,
    promoted_from: str | None = None,
    promoted_at: str | None = None,
    extra_fields: dict[str, object] | None = None,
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
        "decay_constant_days": float(decay_constant_days),
        "prior_season_discount": float(prior_season_discount),
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "notes": notes,
        "rationale": rationale,
        "tags": normalize_tags(tags),
        "runtime_backend": runtime_backend or model_runtime_backend(model_type),
        "artifact_strategy": artifact_strategy or model_artifact_strategy(model_type),
        "promoted_from": promoted_from,
        "promoted_at": promoted_at,
    }
    if extra_fields:
        for key, value in extra_fields.items():
            if key in payload:
                continue
            payload[key] = value
    path.write_text(json.dumps(payload, indent=2), encoding="ascii")
    return path


def save_active_spec(
    features: list[str],
    *,
    training_window: str = DEFAULT_TRAINING_WINDOW,
    model_type: str = DEFAULT_MODEL_TYPE,
    model_params: dict[str, object] | None = None,
    decay_constant_days: float = DEFAULT_DECAY_CONSTANT_DAYS,
    prior_season_discount: float = DEFAULT_PRIOR_SEASON_DISCOUNT,
    metrics: dict | None = None,
    notes: str | None = None,
    rationale: str | None = None,
    tags: list[str] | str | None = None,
    runtime_backend: str | None = None,
    artifact_strategy: str | None = None,
    promoted_from: str | None = None,
    promoted_at: str | None = None,
) -> Path:
    return save_spec(
        name=ACTIVE_SPEC_NAME,
        features=features,
        training_window=training_window,
        model_type=model_type,
        model_params=model_params,
        decay_constant_days=decay_constant_days,
        prior_season_discount=prior_season_discount,
        overwrite=True,
        metrics=metrics,
        notes=notes or "Auto-saved from the model tuner.",
        rationale=rationale,
        tags=tags,
        runtime_backend=runtime_backend or model_runtime_backend(model_type),
        artifact_strategy=artifact_strategy or model_artifact_strategy(model_type),
        promoted_from=promoted_from,
        promoted_at=promoted_at,
    )


def list_saved_specs() -> list[dict]:
    ensure_default_specs()
    specs = []
    for path in sorted(FEATURE_SPEC_DIR.glob("*.json")):
        payload = load_spec(path.stem)
        spec_name = payload.get("name", path.stem)
        model_type = payload.get("model_type", DEFAULT_MODEL_TYPE)
        model_path, metadata_path = spec_model_artifact_paths(spec_name, model_type)
        metrics = payload.get("metrics") or {}
        walk_forward = metrics.get("walk_forward") or {}
        has_trained_model = model_path.exists() and metadata_path.exists()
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
                "decay_constant_days": float(payload.get("decay_constant_days", DEFAULT_DECAY_CONSTANT_DAYS)),
                "prior_season_discount": float(
                    payload.get("prior_season_discount", DEFAULT_PRIOR_SEASON_DISCOUNT)
                ),
                "notes": payload.get("notes"),
                "rationale": payload.get("rationale"),
                "tags": list(payload.get("tags", [])),
                "runtime_backend": payload.get("runtime_backend", DEFAULT_RUNTIME_BACKEND),
                "artifact_strategy": payload.get("artifact_strategy", DEFAULT_ARTIFACT_STRATEGY),
                "is_active": spec_name == ACTIVE_SPEC_NAME,
                "has_trained_model": has_trained_model,
                "saved_at": payload.get("saved_at"),
                "promoted_from": payload.get("promoted_from"),
                "promoted_at": payload.get("promoted_at"),
                "promotion_status": (
                    "active" if spec_name == ACTIVE_SPEC_NAME else ("artifact_ready" if has_trained_model else "untrained")
                ),
                "metrics": metrics,
                "walk_forward_mae": walk_forward.get("mae"),
                "walk_forward_rmse": walk_forward.get("rmse"),
                "walk_forward_r2": walk_forward.get("r2"),
                "holdout_mae": metrics.get("mae"),
                "holdout_rmse": metrics.get("rmse"),
                "holdout_r2": metrics.get("r2"),
            }
        )
    specs.sort(
        key=lambda spec: (
            spec["walk_forward_mae"] is None,
            float(spec["walk_forward_mae"]) if spec["walk_forward_mae"] is not None else float("inf"),
            float(spec["holdout_mae"]) if spec["holdout_mae"] is not None else float("inf"),
            str(spec.get("saved_at") or ""),
        )
    )
    return specs


def _copy_spec_artifacts(source_spec_name: str, target_spec_name: str, model_type: str) -> bool:
    source_model_path, source_metadata_path = spec_model_artifact_paths(source_spec_name, model_type)
    if not source_model_path.exists() or not source_metadata_path.exists():
        return False
    target_model_path, target_metadata_path = spec_model_artifact_paths(target_spec_name, model_type)
    target_model_path.parent.mkdir(parents=True, exist_ok=True)
    target_metadata_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_model_path, target_model_path)
    metadata = json.loads(source_metadata_path.read_text(encoding="ascii"))
    metadata["spec_name"] = target_spec_name
    metadata["model_name"] = target_model_path.stem
    target_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="ascii")
    return True


def promote_spec(name: str) -> dict[str, object]:
    cleaned_name = _sanitize_spec_name(name)
    if cleaned_name == ACTIVE_SPEC_NAME:
        raise ValueError("The active spec is already promoted.")

    payload = load_spec(cleaned_name)
    model_type = payload.get("model_type", DEFAULT_MODEL_TYPE)
    if not _copy_spec_artifacts(cleaned_name, ACTIVE_SPEC_NAME, model_type):
        raise FileNotFoundError(
            f"Saved spec '{cleaned_name}' does not have a trained artifact to promote."
        )

    promoted_at = datetime.now(timezone.utc).isoformat()
    save_active_spec(
        payload.get("features", []),
        training_window=payload.get("training_window", DEFAULT_TRAINING_WINDOW),
        model_type=model_type,
        model_params=payload.get("model_params", {}),
        decay_constant_days=float(payload.get("decay_constant_days", DEFAULT_DECAY_CONSTANT_DAYS)),
        prior_season_discount=float(payload.get("prior_season_discount", DEFAULT_PRIOR_SEASON_DISCOUNT)),
        metrics=payload.get("metrics"),
        notes=payload.get("notes"),
        rationale=payload.get("rationale"),
        tags=payload.get("tags", []),
        runtime_backend=payload.get("runtime_backend", DEFAULT_RUNTIME_BACKEND),
        artifact_strategy=payload.get("artifact_strategy", DEFAULT_ARTIFACT_STRATEGY),
        promoted_from=cleaned_name,
        promoted_at=promoted_at,
    )
    return {
        "name": cleaned_name,
        "model_type": model_type,
        "promoted_at": promoted_at,
    }


def _metric_delta(left_value: object, right_value: object) -> float | None:
    if left_value is None or right_value is None:
        return None
    return float(right_value) - float(left_value)


def compare_specs(left_name: str, right_name: str) -> dict[str, object]:
    left = load_spec(left_name)
    right = load_spec(right_name)
    left_metrics = left.get("metrics") or {}
    right_metrics = right.get("metrics") or {}
    left_walk_forward = left_metrics.get("walk_forward") or {}
    right_walk_forward = right_metrics.get("walk_forward") or {}

    param_names = sorted(set(left.get("model_params", {})) | set(right.get("model_params", {})))
    parameter_diffs = [
        {
            "name": param_name,
            "left_value": left.get("model_params", {}).get(param_name),
            "right_value": right.get("model_params", {}).get(param_name),
            "different": left.get("model_params", {}).get(param_name) != right.get("model_params", {}).get(param_name),
        }
        for param_name in param_names
    ]
    feature_set_left = set(left.get("features", []))
    feature_set_right = set(right.get("features", []))
    metric_rows = [
        {
            "label": "Walk-forward MAE",
            "left_value": left_walk_forward.get("mae"),
            "right_value": right_walk_forward.get("mae"),
            "delta": _metric_delta(left_walk_forward.get("mae"), right_walk_forward.get("mae")),
        },
        {
            "label": "Walk-forward RMSE",
            "left_value": left_walk_forward.get("rmse"),
            "right_value": right_walk_forward.get("rmse"),
            "delta": _metric_delta(left_walk_forward.get("rmse"), right_walk_forward.get("rmse")),
        },
        {
            "label": "Holdout MAE",
            "left_value": left_metrics.get("mae"),
            "right_value": right_metrics.get("mae"),
            "delta": _metric_delta(left_metrics.get("mae"), right_metrics.get("mae")),
        },
        {
            "label": "Holdout RMSE",
            "left_value": left_metrics.get("rmse"),
            "right_value": right_metrics.get("rmse"),
            "delta": _metric_delta(left_metrics.get("rmse"), right_metrics.get("rmse")),
        },
        {
            "label": "Holdout R2",
            "left_value": left_metrics.get("r2"),
            "right_value": right_metrics.get("r2"),
            "delta": _metric_delta(left_metrics.get("r2"), right_metrics.get("r2")),
        },
    ]
    return {
        "left": left,
        "right": right,
        "metric_rows": metric_rows,
        "parameter_diffs": parameter_diffs,
        "shared_features": sorted(feature_set_left & feature_set_right),
        "only_left_features": sorted(feature_set_left - feature_set_right),
        "only_right_features": sorted(feature_set_right - feature_set_left),
    }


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
