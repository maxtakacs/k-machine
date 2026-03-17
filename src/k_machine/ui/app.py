from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request

from k_machine.config import (
    DEFAULT_MODEL_TYPE,
    FEATURE_CATALOG,
    MODEL_CATALOG,
    TRAINING_WINDOW_PRESETS,
    model_artifact_paths,
)
from k_machine.models.training import save_trained_model, train_feature_model
from k_machine.odds.service import build_matchup_line_context, line_context_to_comparison
from k_machine.predict.service import predict_matchup
from k_machine.runtime.sync import ensure_runtime_current
from k_machine.slate.service import project_daily_slate
from k_machine.tuning.specs import (
    list_saved_specs,
    load_spec,
    normalize_feature_selection,
    normalize_model_type,
    normalize_training_window,
    save_active_spec,
    save_spec,
)


MODULE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = MODULE_DIR / "templates"
STATIC_DIR = MODULE_DIR / "static"


@dataclass
class AppState:
    starts: pd.DataFrame
    active_model: object
    active_metadata: dict
    active_model_type: str
    pitchers: list[str]
    teams: list[str]
    source_max_date: pd.Timestamp
    feature_catalog: dict
    sync_message: str


def load_app_state() -> AppState:
    active_spec = load_spec()
    active_model_type = normalize_model_type(active_spec.get("model_type", DEFAULT_MODEL_TYPE))
    sync_result = ensure_runtime_current(requested_model_types=[active_model_type])
    starts = sync_result.starts
    active_model, active_metadata = sync_result.models[active_model_type]
    pitchers = sorted(starts["player_name"].dropna().unique().tolist())
    teams = sorted(starts["batting_team"].dropna().unique().tolist())
    return AppState(
        starts=starts,
        active_model=active_model,
        active_metadata=active_metadata,
        active_model_type=active_model_type,
        pitchers=pitchers,
        teams=teams,
        source_max_date=starts["game_date"].max(),
        feature_catalog=FEATURE_CATALOG,
        sync_message=sync_result.message,
    )


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(TEMPLATE_DIR),
        static_folder=str(STATIC_DIR),
    )
    app_state = load_app_state()

    def base_context() -> dict:
        active_spec = load_spec()
        active_model_type = normalize_model_type(active_spec.get("model_type", DEFAULT_MODEL_TYPE))
        return {
            "pitchers": app_state.pitchers,
            "teams": app_state.teams,
            "today": pd.Timestamp.today().strftime("%Y-%m-%d"),
            "source_max_date": app_state.source_max_date.strftime("%Y-%m-%d"),
            "sync_message": app_state.sync_message,
            "result": None,
            "results": [],
            "error": None,
            "warning": None,
            "slate_warning": None,
            "form": {
                "pitcher": "",
                "team": "",
                "cutoff_date": pd.Timestamp.today().strftime("%Y-%m-%d"),
                "home_start": "home",
                "compare_to_line": False,
                "developer_mode": False,
                "selected_model_types": [active_model_type],
            },
            "slate_form": {
                "game_date": pd.Timestamp.today().strftime("%Y-%m-%d"),
                "compare_to_line": False,
                "selected_model_types": [active_model_type],
            },
            "slate_result": None,
            "feature_catalog": app_state.feature_catalog,
            "training_windows": TRAINING_WINDOW_PRESETS,
            "model_catalog": MODEL_CATALOG,
            "saved_specs": list_saved_specs(),
            "tuner_result": None,
            "tuner_message": None,
            "tuner_form": {
                "selected_features": active_spec.get("features", []),
                "training_window": active_spec.get("training_window", "all_available"),
                "model_type": active_model_type,
                "spec_name": "",
                "overwrite_existing": False,
                "load_spec_name": active_spec.get("name", "active"),
            },
        }

    def render_home(context: dict) -> str:
        payload = dict(context)
        payload["active_page"] = "home"
        return render_template("index.html", **payload)

    def render_tuner(context: dict) -> str:
        payload = dict(context)
        payload["active_page"] = "tuner"
        return render_template("tuner.html", **payload)

    @app.get("/")
    def index() -> str:
        return render_home(base_context())

    @app.get("/tuner")
    def feature_tuner_page() -> str:
        return render_tuner(base_context())

    @app.post("/predict")
    def predict() -> str:
        context = base_context()
        selected_model_types = request.form.getlist("model_types") or context["form"]["selected_model_types"]
        form = {
            "pitcher": request.form.get("pitcher", "").strip(),
            "team": request.form.get("team", "").strip().upper(),
            "cutoff_date": request.form.get("cutoff_date", context["today"]).strip(),
            "home_start": request.form.get("home_start", "home"),
            "compare_to_line": request.form.get("compare_to_line") == "on",
            "developer_mode": request.form.get("developer_mode") == "on",
            "selected_model_types": [normalize_model_type(model_type) for model_type in selected_model_types],
        }
        context["form"] = form

        try:
            cutoff_date = pd.to_datetime(form["cutoff_date"])
            if cutoff_date > app_state.source_max_date:
                context["warning"] = (
                    f"The selected cutoff {cutoff_date.date()} is later than the latest local "
                    f"data point {app_state.source_max_date.date()}. The prediction uses the "
                    "most recent data currently cached."
                )

            sync_result = ensure_runtime_current(requested_model_types=form["selected_model_types"])
            context["sync_message"] = sync_result.message
            results: list[dict] = []
            line_context = None
            if form["compare_to_line"]:
                line_context = build_matchup_line_context(
                    starts=sync_result.starts,
                    pitcher=form["pitcher"],
                    opponent_team=form["team"],
                    game_date=cutoff_date,
                    home_start=bool(1 if form["home_start"] == "home" else 0),
                    refresh_live=pd.to_datetime(cutoff_date).normalize() >= pd.Timestamp.today().normalize(),
                )
            for model_type in form["selected_model_types"]:
                model, metadata = sync_result.models[model_type]
                prediction = predict_matchup(
                    starts=sync_result.starts,
                    model=model,
                    metadata=metadata,
                    pitcher=form["pitcher"],
                    opponent_team=form["team"],
                    cutoff_date=cutoff_date,
                    home_start=1 if form["home_start"] == "home" else 0,
                )
                prediction["developer_mode"] = form["developer_mode"]
                prediction["model_type"] = model_type
                prediction["model_label"] = MODEL_CATALOG[model_type]["label"]
                if form["compare_to_line"]:
                    prediction["line_comparison"] = line_context_to_comparison(
                        line_context=line_context or {},
                        predicted_strikeouts=float(prediction["predicted_strikeouts"]),
                        game_date=cutoff_date,
                    )
                results.append(prediction)
            context["results"] = results
            context["result"] = results[0] if len(results) == 1 else None
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)

        return render_home(context)

    @app.post("/slate")
    def slate() -> str:
        context = base_context()
        selected_model_types = request.form.getlist("slate_model_types") or context["slate_form"]["selected_model_types"]
        slate_form = {
            "game_date": request.form.get("game_date", context["today"]).strip(),
            "compare_to_line": request.form.get("slate_compare_to_line") == "on",
            "selected_model_types": [normalize_model_type(model_type) for model_type in selected_model_types],
        }
        context["slate_form"] = slate_form

        try:
            selected_date = pd.to_datetime(slate_form["game_date"])
            if selected_date - pd.Timedelta(days=1) > app_state.source_max_date:
                context["slate_warning"] = (
                    f"The automatic cutoff for this slate is {(selected_date - pd.Timedelta(days=1)).date()}, "
                    f"but the latest local training data point is {app_state.source_max_date.date()}. "
                    "Any projections will use the latest local data currently cached."
                )

            sync_result = ensure_runtime_current(requested_model_types=slate_form["selected_model_types"])
            context["sync_message"] = sync_result.message
            context["slate_result"] = project_daily_slate(
                starts=sync_result.starts,
                model_bundles=sync_result.models,
                selected_model_types=slate_form["selected_model_types"],
                game_date=selected_date,
                compare_to_line=slate_form["compare_to_line"],
            )
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)

        return render_home(context)

    @app.post("/feature-tuner/train")
    def feature_tuner_train() -> str:
        context = base_context()
        try:
            selected_features = normalize_feature_selection(request.form.getlist("features"))
            training_window = normalize_training_window(request.form.get("training_window"))
            model_type = normalize_model_type(request.form.get("model_type"))
            context["tuner_form"] = {
                "selected_features": selected_features,
                "training_window": training_window,
                "model_type": model_type,
                "spec_name": request.form.get("spec_name", "").strip(),
                "overwrite_existing": request.form.get("overwrite_existing") == "on",
                "load_spec_name": request.form.get("load_spec_name", "active"),
            }
            trained_model, metrics = train_feature_model(
                starts=app_state.starts,
                selected_features=selected_features,
                training_cutoff=app_state.source_max_date,
                training_window=training_window,
                model_type=model_type,
                test_fraction=0.2,
            )
            model_path, metadata_path = model_artifact_paths(model_type)
            save_trained_model(
                model=trained_model,
                selected_features=selected_features,
                training_window=training_window,
                model_type=model_type,
                metrics=metrics,
                model_path=model_path,
                metadata_path=metadata_path,
            )
            save_active_spec(
                selected_features,
                training_window=training_window,
                model_type=model_type,
                metrics=metrics,
            )
            app_state.active_model = trained_model
            app_state.active_metadata = {
                "model_name": model_path.stem,
                "model_type": model_type,
                "target": "strikeouts",
                "features": selected_features,
                "training_window": training_window,
                "metrics": metrics,
            }
            app_state.active_model_type = model_type
            context["saved_specs"] = list_saved_specs()
            context["tuner_result"] = {
                "features": selected_features,
                "training_window": training_window,
                "model_type": model_type,
                "metrics": metrics,
            }
            context["tuner_message"] = (
                "Model trained with the selected feature set and time split, saved as the active spec, "
                "and persisted for this model type."
            )
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_tuner(context)

    @app.post("/feature-tuner/save")
    def feature_tuner_save() -> str:
        context = base_context()
        try:
            selected_features = normalize_feature_selection(request.form.getlist("features"))
            training_window = normalize_training_window(request.form.get("training_window"))
            model_type = normalize_model_type(request.form.get("model_type"))
            spec_name = request.form.get("spec_name", "").strip()
            overwrite_existing = request.form.get("overwrite_existing") == "on"
            context["tuner_form"] = {
                "selected_features": selected_features,
                "training_window": training_window,
                "model_type": model_type,
                "spec_name": spec_name,
                "overwrite_existing": overwrite_existing,
                "load_spec_name": request.form.get("load_spec_name", "active"),
            }
            active_spec = load_spec()
            active_metrics = (
                active_spec.get("metrics")
                if active_spec.get("features") == selected_features
                and active_spec.get("training_window", "all_available") == training_window
                and active_spec.get("model_type", DEFAULT_MODEL_TYPE) == model_type
                else None
            )
            save_active_spec(
                selected_features,
                training_window=training_window,
                model_type=model_type,
                metrics=active_metrics,
            )
            saved_path = save_spec(
                name=spec_name,
                features=selected_features,
                training_window=training_window,
                model_type=model_type,
                overwrite=overwrite_existing,
                metrics=active_metrics,
                notes="Saved from the feature tuner.",
            )
            context["saved_specs"] = list_saved_specs()
            context["tuner_message"] = f"Saved feature spec to {saved_path.name}."
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_tuner(context)

    @app.post("/feature-tuner/load")
    def feature_tuner_load() -> str:
        context = base_context()
        try:
            spec_name = request.form.get("load_spec_name", "active").strip()
            loaded_spec = load_spec(spec_name)
            context["saved_specs"] = list_saved_specs()
            context["tuner_form"] = {
                "selected_features": loaded_spec.get("features", []),
                "training_window": loaded_spec.get("training_window", "all_available"),
                "model_type": loaded_spec.get("model_type", DEFAULT_MODEL_TYPE),
                "spec_name": spec_name if spec_name != "active" else "",
                "overwrite_existing": False,
                "load_spec_name": loaded_spec.get("name", spec_name),
            }
            context["tuner_message"] = f"Loaded feature spec '{loaded_spec.get('name', spec_name)}'."
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_tuner(context)

    return app
