from __future__ import annotations

import atexit
import os
import shutil
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from k_machine.config import MPLCONFIGDIR, ROOT


H2O_MODEL_TYPE = "h2o_automl"
H2O_RUNTIME_BACKEND = "h2o"
H2O_ARTIFACT_STRATEGY = "h2o_mojo"
H2O_JAVA_HOME = Path("/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home")
H2O_JAVA_BIN = H2O_JAVA_HOME / "bin"
H2O_JVM_CUSTOM_ARGS = ["-Dsys.ai.h2o.ext.core.toggle.XGBoost=false"]
H2O_EXCLUDED_ALGOS = {"XGBoost", "DeepLearning"}
H2O_DEFAULT_INCLUDE_ALGOS = ["GLM", "GBM"]
H2O_WEIGHT_COLUMN = "__sample_weight"
H2O_LEADERBOARD_FRACTION = 0.2
H2O_DEFAULT_RUNTIME_SECS = 60

_H2O_STARTED = False


def _prepare_h2o_environment() -> None:
    if H2O_JAVA_HOME.exists():
        os.environ.setdefault("JAVA_HOME", str(H2O_JAVA_HOME))
    if H2O_JAVA_BIN.exists():
        current_path = os.environ.get("PATH", "")
        java_bin = str(H2O_JAVA_BIN)
        if java_bin not in current_path.split(os.pathsep):
            os.environ["PATH"] = java_bin + os.pathsep + current_path if current_path else java_bin
    MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))


def _normalize_include_algos(raw_value: object) -> list[str]:
    if raw_value is None:
        candidates = H2O_DEFAULT_INCLUDE_ALGOS
    elif isinstance(raw_value, list):
        candidates = [str(value).strip() for value in raw_value]
    else:
        candidates = [part.strip() for part in str(raw_value).split(",")]
    normalized: list[str] = []
    for candidate in candidates:
        if not candidate:
            continue
        if candidate in H2O_EXCLUDED_ALGOS:
            continue
        if candidate not in normalized:
            normalized.append(candidate)
    return normalized or list(H2O_DEFAULT_INCLUDE_ALGOS)


def ensure_h2o_runtime():
    global _H2O_STARTED
    _prepare_h2o_environment()

    import h2o

    if h2o.connection() is None:
        h2o.init(
            max_mem_size="2G",
            nthreads=2,
            verbose=False,
            jvm_custom_args=list(H2O_JVM_CUSTOM_ARGS),
        )
        h2o.no_progress()
        _H2O_STARTED = True
    return h2o


def shutdown_h2o_runtime() -> None:
    global _H2O_STARTED
    if not _H2O_STARTED:
        return
    try:
        import h2o

        if h2o.connection() is not None:
            h2o.cluster().shutdown(prompt=False)
    except Exception:  # noqa: BLE001
        pass
    finally:
        _H2O_STARTED = False


atexit.register(shutdown_h2o_runtime)


def _build_automl_frames(
    *,
    frame: pd.DataFrame,
    feature_names: list[str],
    target_name: str,
    sample_weights: np.ndarray,
):
    h2o = ensure_h2o_runtime()

    working = frame.loc[:, feature_names + [target_name]].copy().reset_index(drop=True)
    for column_name in feature_names + [target_name]:
        working[column_name] = pd.to_numeric(working[column_name], errors="coerce")
    normalized_weights = np.asarray(sample_weights, dtype=float)
    mean_weight = float(np.mean(normalized_weights)) if normalized_weights.size else 0.0
    if mean_weight > 0.0:
        normalized_weights = normalized_weights / mean_weight
    working[H2O_WEIGHT_COLUMN] = normalized_weights

    split_index = max(1, int(len(working) * (1.0 - H2O_LEADERBOARD_FRACTION)))
    split_index = min(split_index, len(working) - 1)
    train_frame = h2o.H2OFrame(working.iloc[:split_index, :])
    leaderboard_frame = h2o.H2OFrame(working.iloc[split_index:, :])
    for column_name in feature_names + [target_name, H2O_WEIGHT_COLUMN]:
        train_frame[column_name] = train_frame[column_name].asnumeric()
        leaderboard_frame[column_name] = leaderboard_frame[column_name].asnumeric()
    return h2o, train_frame, leaderboard_frame


def train_h2o_automl_model(
    *,
    frame: pd.DataFrame,
    selected_features: list[str],
    target_name: str,
    sample_weights: np.ndarray,
    model_params: dict[str, object] | None,
    project_name: str,
):
    h2o = ensure_h2o_runtime()
    from h2o.automl import H2OAutoML

    params = model_params or {}
    include_algos = _normalize_include_algos(params.get("include_algos"))
    h2o.remove_all()
    train_frame, leaderboard_frame = (None, None)
    try:
        h2o, train_frame, leaderboard_frame = _build_automl_frames(
            frame=frame,
            feature_names=selected_features,
            target_name=target_name,
            sample_weights=sample_weights,
        )
        automl_kwargs = {
            "nfolds": 0,
            "max_models": int(params.get("max_models", 12)),
            "seed": int(params.get("seed", 42)),
            "distribution": str(params.get("distribution", "poisson")),
            "sort_metric": str(params.get("sort_metric", "MAE")),
            "stopping_metric": str(params.get("stopping_metric", "MAE")),
            "include_algos": include_algos,
            "keep_cross_validation_predictions": False,
            "keep_cross_validation_models": False,
            "keep_cross_validation_fold_assignment": False,
            "project_name": project_name,
            "verbosity": "warn",
        }
        max_runtime_secs = params.get("max_runtime_secs")
        if max_runtime_secs is None:
            automl_kwargs["max_runtime_secs"] = max(
                H2O_DEFAULT_RUNTIME_SECS,
                int(params.get("max_models", 12)) * 15,
            )
        else:
            automl_kwargs["max_runtime_secs"] = int(max_runtime_secs)
        automl = H2OAutoML(
            **automl_kwargs,
        )
        automl.train(
            x=selected_features,
            y=target_name,
            training_frame=train_frame,
            leaderboard_frame=leaderboard_frame,
            weights_column=H2O_WEIGHT_COLUMN,
        )
        leader = automl.leader
        if leader is None:
            raise ValueError(
                "H2O AutoML did not produce a leader model for this configuration."
            )
        leader._k_machine_h2o_summary = {
            "leader_model_id": leader.model_id,
            "leader_algorithm": getattr(leader, "algo", None),
            "project_name": project_name,
            "include_algos": include_algos,
        }
        return leader
    finally:
        if train_frame is not None:
            h2o.remove(train_frame)
        if leaderboard_frame is not None:
            h2o.remove(leaderboard_frame)


def save_h2o_mojo_model(*, model, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_path.parent) as temp_dir:
        downloaded = Path(model.download_mojo(path=temp_dir, get_genmodel_jar=False))
        if model_path.exists():
            if model_path.is_dir():
                shutil.rmtree(model_path)
            else:
                model_path.unlink()
        shutil.move(str(downloaded), str(model_path))


def load_h2o_mojo_model(model_path: Path):
    h2o = ensure_h2o_runtime()
    return h2o.import_mojo(str(model_path))


def predict_h2o_model(*, model, features: pd.DataFrame) -> np.ndarray:
    h2o = ensure_h2o_runtime()
    normalized_features = features.reset_index(drop=True).copy()
    for column_name in normalized_features.columns:
        normalized_features[column_name] = pd.to_numeric(normalized_features[column_name], errors="coerce")
    prediction_frame = h2o.H2OFrame(normalized_features)
    for column_name in normalized_features.columns:
        prediction_frame[column_name] = prediction_frame[column_name].asnumeric()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Converting H2O frame to pandas dataframe using single-thread.*")
            predictions = model.predict(prediction_frame).as_data_frame(use_pandas=True, use_multi_thread=False)
    finally:
        h2o.remove(prediction_frame)
    prediction_column = predictions.columns[0]
    return predictions.loc[:, prediction_column].to_numpy(dtype=float)
