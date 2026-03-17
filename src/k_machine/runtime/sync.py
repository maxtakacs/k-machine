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
    model_artifact_paths,
)
from k_machine.data.corpus import build_training_corpus, save_training_corpus
from k_machine.data.io import load_starter_table
from k_machine.models.training import save_trained_model, train_feature_model
from k_machine.predict.service import load_model_bundle
from k_machine.tuning.specs import (
    load_spec,
    normalize_feature_selection,
    normalize_model_type,
    normalize_training_window,
)


@dataclass
class RuntimeSyncResult:
    starts: pd.DataFrame
    models: dict[str, tuple[object, dict]]
    corpus_updated: bool
    model_updates: dict[str, bool]
    message: str


def _load_json(path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="ascii"))


def _today_floor(today: pd.Timestamp | None) -> pd.Timestamp:
    return pd.to_datetime(today or pd.Timestamp.today()).normalize()


def _active_training_config() -> tuple[list[str], str, str]:
    active_spec = load_spec()
    return (
        normalize_feature_selection(active_spec.get("features", BASELINE_FEATURES)),
        normalize_training_window(active_spec.get("training_window")),
        normalize_model_type(active_spec.get("model_type", DEFAULT_MODEL_TYPE)),
    )


def _corpus_is_current(corpus_metadata: dict | None, today: pd.Timestamp) -> bool:
    if not STARTER_TABLE_PATH.exists() or corpus_metadata is None:
        return False
    if sorted(corpus_metadata.get("included_game_types", [])) != ["R"]:
        return False
    requested_end = corpus_metadata.get("requested_end_date")
    if not requested_end:
        return False
    return pd.to_datetime(requested_end).normalize() >= today


def _ensure_model_current(
    *,
    starts: pd.DataFrame,
    model_type: str,
    selected_features: list[str],
    training_window: str,
) -> tuple[object, dict, bool, str]:
    model_path, metadata_path = model_artifact_paths(model_type)
    source_max_date = starts["game_date"].max().strftime("%Y-%m-%d")
    model_metadata = _load_json(metadata_path)
    model_is_current = (
        model_path.exists()
        and model_metadata is not None
        and model_metadata.get("metrics", {}).get("source_max_date") == source_max_date
        and model_metadata.get("features") == selected_features
        and model_metadata.get("training_window") == training_window
        and model_metadata.get("model_type", model_type) == model_type
        and "ats" in model_metadata.get("metrics", {})
    )

    if model_is_current:
        model, metadata = load_model_bundle(model_path, metadata_path)
        return model, metadata, False, (
            f"{model_type} is already current through {source_max_date} "
            f"with training window '{training_window}'."
        )

    trained_model, metrics = train_feature_model(
        starts=starts,
        selected_features=selected_features,
        training_cutoff=starts["game_date"].max(),
        training_window=training_window,
        model_type=model_type,
        test_fraction=0.2,
    )
    save_trained_model(
        model=trained_model,
        selected_features=selected_features,
        training_window=training_window,
        model_type=model_type,
        metrics=metrics,
        model_path=model_path,
        metadata_path=metadata_path,
    )
    metadata = _load_json(metadata_path) or {
        "model_type": model_type,
        "features": selected_features,
        "training_window": training_window,
        "metrics": metrics,
    }
    return trained_model, metadata, True, (
        f"Retrained {model_type} through {source_max_date} using the '{training_window}' training window."
    )


def ensure_runtime_current(
    today: pd.Timestamp | None = None,
    requested_model_types: list[str] | None = None,
) -> RuntimeSyncResult:
    current_day = _today_floor(today)
    corpus_metadata = _load_json(CORPUS_METADATA_PATH)
    corpus_updated = False
    messages: list[str] = []
    model_updates: dict[str, bool] = {}

    if _corpus_is_current(corpus_metadata, current_day):
        starts = load_starter_table()
    else:
        _, starts, corpus_metadata = build_training_corpus(CORPUS_START_DATE, current_day.strftime("%Y-%m-%d"))
        save_training_corpus(starts, corpus_metadata)
        corpus_updated = True
        messages.append(
            "Pulled the latest Statcast corpus through "
            f"{current_day.strftime('%Y-%m-%d')} and rebuilt the regular-season starter table."
        )

    selected_features, training_window, active_model_type = _active_training_config()
    model_types = list(dict.fromkeys(requested_model_types or [active_model_type]))
    normalized_model_types = [normalize_model_type(model_type) for model_type in model_types]
    model_bundles: dict[str, tuple[object, dict]] = {}
    model_messages: list[str] = []

    for model_type in normalized_model_types:
        model, metadata, updated, message = _ensure_model_current(
            starts=starts,
            model_type=model_type,
            selected_features=selected_features,
            training_window=training_window,
        )
        model_bundles[model_type] = (model, metadata)
        model_updates[model_type] = updated
        model_messages.append(message)

    if corpus_updated:
        messages.extend(model_messages)
    elif any(model_updates.values()):
        messages.extend(model_messages)
    else:
        source_max_date = starts["game_date"].max().strftime("%Y-%m-%d")
        model_list = ", ".join(normalized_model_types)
        messages.append(
            "Local corpus and requested model set are already current through "
            f"{source_max_date} with training window '{training_window}' "
            f"for: {model_list}."
        )

    return RuntimeSyncResult(
        starts=starts,
        models=model_bundles,
        corpus_updated=corpus_updated,
        model_updates=model_updates,
        message=" ".join(messages),
    )
