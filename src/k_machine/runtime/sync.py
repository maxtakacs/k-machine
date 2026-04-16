from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from k_machine.config import (
    BASELINE_FEATURES,
    CORPUS_METADATA_PATH,
    CORPUS_START_DATE,
    DEFAULT_MODEL_TYPE,
    DEFAULT_TRAINING_WINDOW,
    STARTER_TABLE_PATH,
    model_artifact_strategy,
    model_runtime_backend,
)
from k_machine.data.corpus import build_training_corpus, save_training_corpus
from k_machine.data.io import load_starter_table
from k_machine.models.training import save_trained_model, train_feature_model
from k_machine.predict.service import load_model_bundle
from k_machine.tuning.specs import (
    load_spec,
    normalize_feature_selection,
    normalize_model_type,
    normalize_model_params,
    normalize_training_window,
    spec_model_artifact_paths,
)


@dataclass
class RuntimeSyncResult:
    starts: pd.DataFrame
    models: dict[str, tuple[object, dict]]
    corpus_updated: bool
    model_updates: dict[str, bool]
    model_fallbacks: dict[str, bool]
    message: str


def _load_json(path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="ascii"))


def _today_floor(today: pd.Timestamp | None) -> pd.Timestamp:
    return pd.to_datetime(today or pd.Timestamp.today()).normalize()


def _expected_starter_date_max(today: pd.Timestamp, requested_end: str) -> pd.Timestamp:
    requested_end_date = pd.to_datetime(requested_end).normalize()
    if requested_end_date >= today:
        return today - pd.Timedelta(days=1)
    return requested_end_date


def _active_training_config() -> tuple[str, list[str], str, str, dict[str, object]]:
    active_spec = load_spec()
    return (
        str(active_spec.get("name", "active")),
        normalize_feature_selection(active_spec.get("features", BASELINE_FEATURES)),
        normalize_training_window(active_spec.get("training_window")),
        normalize_model_type(active_spec.get("model_type", DEFAULT_MODEL_TYPE)),
        normalize_model_params(
            active_spec.get("model_type", DEFAULT_MODEL_TYPE),
            active_spec.get("model_params", {}),
        ),
    )


def _corpus_is_current(corpus_metadata: dict | None, today: pd.Timestamp) -> bool:
    if not STARTER_TABLE_PATH.exists() or corpus_metadata is None:
        return False
    if sorted(corpus_metadata.get("included_game_types", [])) != ["R"]:
        return False
    requested_end = corpus_metadata.get("requested_end_date")
    if not requested_end:
        return False
    starter_date_max = corpus_metadata.get("starter_date_max")
    if not starter_date_max:
        return False
    if pd.to_datetime(requested_end).normalize() < today:
        return pd.to_datetime(starter_date_max).normalize() >= pd.to_datetime(requested_end).normalize()
    return pd.to_datetime(starter_date_max).normalize() >= _expected_starter_date_max(today, requested_end)


def _ensure_model_current(
    *,
    starts: pd.DataFrame,
    spec_name: str,
    model_type: str,
    selected_features: list[str],
    training_window: str,
    model_params: dict[str, object],
    decay_constant_days: float,
    prior_season_discount: float,
) -> tuple[object, dict, bool, bool, str]:
    model_path, metadata_path = spec_model_artifact_paths(spec_name, model_type)
    source_max_date = starts["game_date"].max().strftime("%Y-%m-%d")
    model_metadata = _load_json(metadata_path)
    metadata_decay_constant_days = float(
        (model_metadata or {}).get("metrics", {}).get("decay_constant_days", 90.0)
    )
    metadata_prior_season_discount = float(
        (model_metadata or {}).get("metrics", {}).get("prior_season_discount", 1.0)
    )
    model_is_current = (
        model_path.exists()
        and model_metadata is not None
        and model_metadata.get("spec_name", spec_name) == spec_name
        and model_metadata.get("metrics", {}).get("source_max_date") == source_max_date
        and model_metadata.get("features") == selected_features
        and model_metadata.get("training_window") == training_window
        and model_metadata.get("model_type", model_type) == model_type
        and model_metadata.get("model_params", {}) == model_params
        and metadata_decay_constant_days == float(decay_constant_days)
        and metadata_prior_season_discount == float(prior_season_discount)
        and "ats" in model_metadata.get("metrics", {})
    )

    if model_is_current:
        model, metadata = load_model_bundle(model_path, metadata_path)
        return model, metadata, False, False, (
            f"{model_type} is already current through {source_max_date} "
            f"with training window '{training_window}', decay {float(decay_constant_days):g}d, "
            f"and prior-season discount {float(prior_season_discount):g}."
        )

    try:
        trained_model, metrics = train_feature_model(
            starts=starts,
            selected_features=selected_features,
            training_cutoff=starts["game_date"].max(),
            decay_constant_days=decay_constant_days,
            prior_season_discount=prior_season_discount,
            training_window=training_window,
            model_type=model_type,
            model_params=model_params,
            test_fraction=0.2,
        )
    except Exception as exc:  # noqa: BLE001
        if not model_path.exists() or model_metadata is None:
            raise
        model, metadata = load_model_bundle(model_path, metadata_path)
        previous_source_max_date = str(metadata.get("metrics", {}).get("source_max_date") or "unknown date")
        return model, metadata, False, True, (
            f"Kept existing spec '{spec_name}' ({model_type}) trained through {previous_source_max_date} "
            f"because retraining through {source_max_date} with decay {float(decay_constant_days):g}d "
            f"and prior-season discount {float(prior_season_discount):g} failed: {exc}"
        )

    save_trained_model(
        model=trained_model,
        selected_features=selected_features,
        training_window=training_window,
        model_type=model_type,
        spec_name=spec_name,
        model_params=model_params,
        metrics=metrics,
        model_path=model_path,
        metadata_path=metadata_path,
    )
    metadata = _load_json(metadata_path) or {
        "spec_name": spec_name,
        "model_type": model_type,
        "model_params": model_params,
        "features": selected_features,
        "training_window": training_window,
        "metrics": metrics,
        "runtime_backend": model_runtime_backend(model_type),
        "artifact_strategy": model_artifact_strategy(model_type),
    }
    return trained_model, metadata, True, False, (
        f"Retrained spec '{spec_name}' ({model_type}) through {source_max_date} "
        f"using the '{training_window}' training window, decay {float(decay_constant_days):g}d, "
        f"and prior-season discount {float(prior_season_discount):g}."
    )


def ensure_runtime_current(
    today: pd.Timestamp | None = None,
    requested_spec_names: list[str] | None = None,
    force_refresh_corpus: bool = False,
) -> RuntimeSyncResult:
    current_day = _today_floor(today)
    corpus_metadata = _load_json(CORPUS_METADATA_PATH)
    corpus_updated = False
    messages: list[str] = []
    model_updates: dict[str, bool] = {}
    model_fallbacks: dict[str, bool] = {}

    if not force_refresh_corpus and _corpus_is_current(corpus_metadata, current_day):
        starts = load_starter_table()
    else:
        _, starts, corpus_metadata = build_training_corpus(CORPUS_START_DATE, current_day.strftime("%Y-%m-%d"))
        save_training_corpus(starts, corpus_metadata)
        corpus_updated = True
        messages.append(
            "Pulled the latest Statcast corpus through "
            f"{current_day.strftime('%Y-%m-%d')} and rebuilt the regular-season starter table."
        )

    active_spec_name, _, _, _, _ = _active_training_config()
    spec_names = list(dict.fromkeys(requested_spec_names or [active_spec_name]))
    model_bundles: dict[str, tuple[object, dict]] = {}
    model_messages: list[str] = []

    for spec_name in spec_names:
        spec = load_spec(spec_name)
        selected_features = normalize_feature_selection(spec.get("features", BASELINE_FEATURES))
        training_window = normalize_training_window(spec.get("training_window", DEFAULT_TRAINING_WINDOW))
        model_type = normalize_model_type(spec.get("model_type", DEFAULT_MODEL_TYPE))
        model_params = normalize_model_params(model_type, spec.get("model_params", {}))
        decay_constant_days = float(spec.get("decay_constant_days", 90.0))
        prior_season_discount = float(spec.get("prior_season_discount", 1.0))
        model, metadata, updated, fallback_used, message = _ensure_model_current(
            starts=starts,
            spec_name=spec_name,
            model_type=model_type,
            selected_features=selected_features,
            training_window=training_window,
            model_params=model_params,
            decay_constant_days=decay_constant_days,
            prior_season_discount=prior_season_discount,
        )
        model_bundles[spec_name] = (model, metadata)
        model_updates[spec_name] = updated
        model_fallbacks[spec_name] = fallback_used
        model_messages.append(message)

    if corpus_updated:
        messages.extend(model_messages)
    elif any(model_updates.values()) or any(model_fallbacks.values()):
        messages.extend(model_messages)
    else:
        source_max_date = starts["game_date"].max().strftime("%Y-%m-%d")
        spec_list = ", ".join(spec_names)
        messages.append(
            "Local corpus and requested spec set are already current through "
            f"{source_max_date} for: {spec_list}."
        )

    return RuntimeSyncResult(
        starts=starts,
        models=model_bundles,
        corpus_updated=corpus_updated,
        model_updates=model_updates,
        model_fallbacks=model_fallbacks,
        message=" ".join(messages),
    )
