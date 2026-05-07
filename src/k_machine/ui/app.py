from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pandas as pd
from flask import Flask, Response, redirect, render_template, request, session, url_for

from k_machine.analysis.feature_impact import (
    DEFAULT_FEATURE_IMPACT_CSV_PATH,
    DEFAULT_FEATURE_IMPACT_JSON_PATH,
    generate_feature_impact_report,
)
from k_machine.automation.line_pull import run_daily_line_pull
from k_machine.automation.scheduler import (
    LAUNCH_AGENT_PATH,
    install_launch_agent,
    launch_agent_installed,
    remove_launch_agent,
)
from k_machine.archive.reporting import save_prediction_review_bundle
from k_machine.archive.service import (
    backfill_prediction_archive_rows_for_lines,
    build_prediction_archive_review,
    build_single_prediction_archive_rows,
    build_slate_prediction_archive_rows,
    load_prediction_archive,
    persist_prediction_archive_rows,
    settle_prediction_archive_rows,
)
from k_machine.backtest.reporting import save_backtest_report_bundle
from k_machine.backtest.service import run_historical_backtest
from k_machine.config import (
    DEFAULT_MODEL_TYPE,
    FEATURE_CATALOG,
    MODEL_CATALOG,
    MODEL_HYPERPARAMETER_CATALOG,
    TRAINING_WINDOW_PRESETS,
    model_artifact_strategy,
    model_runtime_backend,
)
from k_machine.dates import human_date
from k_machine.features.baseline import resolve_pitcher_name
from k_machine.lineups.service import build_matchup_lineup_context
from k_machine.models.training import save_trained_model, train_feature_model
from k_machine.odds.consensus_groups import (
    delete_consensus_group,
    load_saved_consensus_groups,
    save_consensus_group,
)
from k_machine.odds.leaderboard import build_ats_leaderboard, summarize_ats_line_database
from k_machine.odds.leaderboard import build_model_detail
from k_machine.odds.cache import load_selected_lines
from k_machine.odds.service import (
    ALL_BOOKMAKER_FILTER,
    available_bookmaker_options,
    build_matchup_line_context,
    find_cached_line_summary,
    line_comparison_allowed_for_date,
    line_context_to_comparison,
    normalize_bookmaker_filter,
)
from k_machine.predict.service import load_model_bundle, predict_matchup
from k_machine.runtime.sync import RuntimeSyncResult, ensure_runtime_current
from k_machine.settings import (
    clear_odds_api_key,
    effective_odds_api_key,
    effective_odds_api_key_present,
    load_automation_run_log,
    load_line_pull_automation_settings,
    odds_api_key,
    set_odds_api_key,
)
from k_machine.slate.reporting import save_slate_report_bundle, slate_report_csv_bytes, slate_report_json_bytes
from k_machine.slate.service import preview_daily_slate, project_daily_slate
from k_machine.tuning.specs import (
    compare_specs,
    default_model_params,
    delete_spec,
    list_saved_specs,
    load_spec,
    normalize_feature_selection,
    normalize_model_params,
    normalize_model_type,
    normalize_tags,
    normalize_training_window,
    promote_spec,
    rename_spec,
    save_active_spec,
    save_spec,
    spec_exists,
    spec_model_artifact_paths,
)


MODULE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = MODULE_DIR / "templates"
STATIC_DIR = MODULE_DIR / "static"
FEATURE_IMPACT_REPORT_PATH = DEFAULT_FEATURE_IMPACT_JSON_PATH
FEATURE_IMPACT_REPORT_CSV_PATH = DEFAULT_FEATURE_IMPACT_CSV_PATH
TEAM_PRIMARY_COLORS = {
    "ATH": "#003831",
    "ATL": "#CE1141",
    "AZ": "#A71930",
    "BAL": "#DF4601",
    "BOS": "#BD3039",
    "CHC": "#0E3386",
    "CIN": "#C6011F",
    "CLE": "#E31937",
    "COL": "#33006F",
    "CWS": "#27251F",
    "DET": "#0C2340",
    "HOU": "#EB6E1F",
    "KC": "#004687",
    "LAA": "#BA0021",
    "LAD": "#005A9C",
    "MIA": "#00A3E0",
    "MIL": "#12284B",
    "MIN": "#002B5C",
    "NYM": "#002D72",
    "NYY": "#132448",
    "PHI": "#E81828",
    "PIT": "#FDB827",
    "SD": "#2F241D",
    "SEA": "#005C5C",
    "SF": "#FD5A1E",
    "STL": "#C41E3A",
    "TB": "#092C5C",
    "TEX": "#003278",
    "TOR": "#134A8E",
    "WSH": "#AB0003",
}


@dataclass
class AppState:
    starts: pd.DataFrame
    active_model: object
    active_metadata: dict
    active_spec_name: str
    pitchers: list[str]
    teams: list[str]
    source_max_date: pd.Timestamp
    feature_catalog: dict
    sync_message: str


def load_app_state() -> AppState:
    active_spec = load_spec()
    active_spec_name = str(active_spec.get("name", "active"))
    sync_result = ensure_runtime_current(requested_spec_names=[active_spec_name])
    starts = sync_result.starts
    active_model, active_metadata = sync_result.models[active_spec_name]
    pitchers = sorted(starts["player_name"].dropna().unique().tolist())
    teams = sorted(starts["batting_team"].dropna().unique().tolist())
    return AppState(
        starts=starts,
        active_model=active_model,
        active_metadata=active_metadata,
        active_spec_name=active_spec_name,
        pitchers=pitchers,
        teams=teams,
        source_max_date=starts["game_date"].max(),
        feature_catalog=FEATURE_CATALOG,
        sync_message=sync_result.message,
    )


def refresh_app_state_from_sync(
    app_state: AppState,
    sync_result: RuntimeSyncResult,
    *,
    active_spec_name: str | None = None,
) -> None:
    resolved_active_spec_name = active_spec_name or app_state.active_spec_name
    app_state.starts = sync_result.starts
    if resolved_active_spec_name in sync_result.models:
        app_state.active_model, app_state.active_metadata = sync_result.models[resolved_active_spec_name]
        app_state.active_spec_name = resolved_active_spec_name
    app_state.pitchers = sorted(sync_result.starts["player_name"].dropna().unique().tolist())
    app_state.teams = sorted(sync_result.starts["batting_team"].dropna().unique().tolist())
    app_state.source_max_date = sync_result.starts["game_date"].max()
    app_state.sync_message = sync_result.message


def create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(TEMPLATE_DIR),
        static_folder=str(STATIC_DIR),
    )
    app.config["SECRET_KEY"] = os.environ.get("K_MACHINE_UI_SECRET_KEY", "k-machine-local-secret")
    app_state = load_app_state()
    app.add_template_filter(human_date, "human_date")

    def lineup_status_label(value: object) -> str:
        status = str(value or "").strip().lower()
        return {
            "confirmed": "Lineup confirmed",
            "projected": "Projected lineup",
            "historical_actual": "Historical lineup",
            "fallback": "Fallback features",
            "missing": "Lineup unavailable",
            "error": "Lineup lookup error",
        }.get(status, (str(value or "").replace("_", " ").strip().title() or "Unknown lineup status"))

    def lineup_source_label(value: object) -> str | None:
        source = str(value or "").strip().lower()
        if source in {"", "none"}:
            return None
        return {
            "statsapi_confirmed": "MLB Stats API",
            "statcast_actual": "Statcast cache",
            "same_hand_recent_game": "Same-hand game projection",
            "manual_import": "Manual import",
        }.get(source, str(value).replace("_", " ").strip().title())

    app.add_template_filter(lineup_status_label, "lineup_status_label")
    app.add_template_filter(lineup_source_label, "lineup_source_label")

    def build_tuner_form(
        *,
        selected_features: list[str],
        training_window: str,
        model_type: str,
        decay_constant_days: float,
        spec_name: str,
        overwrite_existing: bool,
        load_spec_name: str,
        model_params: dict[str, object] | None = None,
        notes: str | None = None,
        rationale: str | None = None,
        tags: list[str] | None = None,
    ) -> dict:
        model_params_by_type = {
            model_name: default_model_params(model_name)
            for model_name in MODEL_CATALOG
        }
        model_params_by_type[model_type] = normalize_model_params(model_type, model_params)
        return {
            "selected_features": selected_features,
            "training_window": training_window,
            "model_type": model_type,
            "decay_constant_days": float(decay_constant_days),
            "model_params_by_type": model_params_by_type,
            "spec_name": spec_name,
            "overwrite_existing": overwrite_existing,
            "load_spec_name": load_spec_name,
            "notes": notes or "",
            "rationale": rationale or "",
            "tags_text": ", ".join(tags or []),
        }

    def parse_model_params_from_request(model_type: str) -> dict[str, object]:
        raw_params: dict[str, object] = {}
        for field in MODEL_HYPERPARAMETER_CATALOG.get(model_type, {}).get("fields", []):
            field_name = str(field["name"])
            form_key = f"model_param__{model_type}__{field_name}"
            raw_params[field_name] = request.form.get(form_key, "")
        return normalize_model_params(model_type, raw_params)

    def parse_decay_constant_from_request() -> float:
        raw_value = request.form.get("decay_constant_days", "90").strip()
        decay_constant_days = float(raw_value)
        if decay_constant_days <= 0.0:
            raise ValueError("Decay constant must be greater than 0.")
        return decay_constant_days

    def parse_experiment_metadata_from_request() -> tuple[str | None, str | None, list[str]]:
        notes = request.form.get("notes", "").strip() or None
        rationale = request.form.get("rationale", "").strip() or None
        tags = normalize_tags(request.form.get("tags", ""))
        return notes, rationale, tags

    def current_saved_specs() -> list[dict]:
        return list_saved_specs()

    def saved_spec_lookup(saved_specs: list[dict] | None = None) -> dict[str, dict]:
        specs = saved_specs if saved_specs is not None else current_saved_specs()
        return {str(spec["name"]): spec for spec in specs}

    def normalize_selected_spec_names(
        spec_names: list[str] | None,
        *,
        fallback: list[str] | None = None,
    ) -> list[str]:
        resolved: list[str] = []
        for raw_name in spec_names or []:
            candidate = raw_name.strip()
            if not candidate:
                continue
            try:
                resolved.append(str(load_spec(candidate).get("name", candidate)))
            except FileNotFoundError:
                continue
        if resolved:
            return list(dict.fromkeys(resolved))
        if fallback:
            return list(dict.fromkeys(fallback))
        return [str(load_spec().get("name", "active"))]

    def copy_spec_artifacts(source_spec_name: str, target_spec_name: str, model_type: str) -> bool:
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

    def load_feature_impact_snapshot() -> dict | None:
        if not FEATURE_IMPACT_REPORT_PATH.exists():
            return None
        payload = json.loads(FEATURE_IMPACT_REPORT_PATH.read_text(encoding="ascii"))
        feature_rows = [row for row in payload.get("feature_impact", []) if row.get("feature") != "__baseline__"]
        baseline_row = next(
            (row for row in payload.get("feature_impact", []) if row.get("feature") == "__baseline__"),
            {},
        )
        group_rows = list(payload.get("feature_groups", []))
        generated_at = pd.Timestamp(FEATURE_IMPACT_REPORT_PATH.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M")
        return {
            "spec_name": str(payload.get("spec_name", "active")),
            "model_type": payload.get("model_type", DEFAULT_MODEL_TYPE),
            "feature_count": int(payload.get("feature_count", len(feature_rows))),
            "generated_at": generated_at,
            "baseline_holdout_mae": baseline_row.get("baseline_holdout_mae"),
            "baseline_holdout_rmse": baseline_row.get("baseline_holdout_rmse"),
            "top_features": feature_rows[:5],
            "top_groups": group_rows[:3],
        }

    def refresh_feature_impact_report() -> dict:
        generate_feature_impact_report(
            spec_name="active",
            output_path=FEATURE_IMPACT_REPORT_PATH,
            csv_path=FEATURE_IMPACT_REPORT_CSV_PATH,
        )
        snapshot = load_feature_impact_snapshot()
        if snapshot is None:
            raise RuntimeError("Feature-impact refresh completed but no report was written.")
        return snapshot

    def masked_odds_api_key() -> str | None:
        stored_key = odds_api_key()
        if stored_key is None:
            return "Environment variable" if effective_odds_api_key() else None
        if len(stored_key) <= 8:
            return "*" * len(stored_key)
        return f"{stored_key[:4]}{'*' * max(4, len(stored_key) - 8)}{stored_key[-4:]}"

    def current_return_to() -> str:
        query_string = request.query_string.decode("utf-8").strip()
        return f"{request.path}?{query_string}" if query_string else request.path

    def _clean_return_to(candidate: str | None) -> str:
        raw_value = (candidate or "").strip()
        if not raw_value:
            return url_for("index")
        parts = urlsplit(raw_value)
        if parts.scheme or parts.netloc:
            return url_for("index")
        normalized_path = parts.path or "/"
        if not normalized_path.startswith("/"):
            normalized_path = f"/{normalized_path}"
        return urlunsplit(("", "", normalized_path, parts.query, ""))

    def redirect_with_notice(
        *,
        return_to: str | None = None,
        settings_message: str | None = None,
        settings_error: str | None = None,
        automation_message: str | None = None,
        automation_error: str | None = None,
    ) -> Response:
        destination = _clean_return_to(return_to)
        parts = urlsplit(destination)
        query = {
            key: value
            for key, value in parse_qsl(parts.query, keep_blank_values=False)
            if key not in {"settings_message", "settings_error", "automation_message", "automation_error"}
        }
        if settings_message:
            query["settings_message"] = settings_message
        if settings_error:
            query["settings_error"] = settings_error
        if automation_message:
            query["automation_message"] = automation_message
        if automation_error:
            query["automation_error"] = automation_error
        target = urlunsplit(("", "", parts.path, urlencode(query), ""))
        return redirect(target)

    def next_automation_run_display(automation_settings: dict, *, installed: bool) -> str | None:
        if not automation_settings.get("enabled") or not installed:
            return None
        now = pd.Timestamp.now().floor("min")
        scheduled = now.replace(
            hour=int(automation_settings.get("hour", 9)),
            minute=int(automation_settings.get("minute", 0)),
            second=0,
            microsecond=0,
        )
        if scheduled <= now:
            scheduled += pd.Timedelta(days=1)
        return scheduled.strftime("%Y-%m-%d %H:%M")

    def live_line_pull_requires_key(*, game_date: pd.Timestamp, compare_to_line: bool) -> bool:
        normalized_game_date = pd.to_datetime(game_date).normalize()
        today = pd.Timestamp.today().normalize()
        return bool(compare_to_line and normalized_game_date >= today and not effective_odds_api_key_present())

    def get_selected_consensus_spec_names() -> list[str]:
        stored = session.get("leaderboard_consensus_spec_names", [])
        return [str(spec_name).strip() for spec_name in stored if str(spec_name).strip()]

    def set_selected_consensus_spec_names(spec_names: list[str]) -> None:
        session["leaderboard_consensus_spec_names"] = [str(spec_name).strip() for spec_name in spec_names if str(spec_name).strip()]

    def get_today_bookmaker_filter() -> str:
        return normalize_bookmaker_filter(session.get("today_bookmaker_filter"))

    def set_today_bookmaker_filter(bookmaker_filter: str | None) -> None:
        session["today_bookmaker_filter"] = normalize_bookmaker_filter(bookmaker_filter)

    def get_leaderboard_bookmaker_filter() -> str:
        return normalize_bookmaker_filter(session.get("leaderboard_bookmaker_filter"))

    def set_leaderboard_bookmaker_filter(bookmaker_filter: str | None) -> None:
        session["leaderboard_bookmaker_filter"] = normalize_bookmaker_filter(bookmaker_filter)

    def current_bookmaker_options() -> list[dict]:
        return available_bookmaker_options(load_selected_lines())

    def resolve_bookmaker_filter(bookmaker_filter: str | None, options: list[dict]) -> str:
        normalized = normalize_bookmaker_filter(bookmaker_filter)
        available_values = {str(option["value"]) for option in options}
        if normalized in available_values:
            return normalized
        return ALL_BOOKMAKER_FILTER

    def bookmaker_filter_label(bookmaker_filter: str, options: list[dict]) -> str:
        normalized = normalize_bookmaker_filter(bookmaker_filter)
        for option in options:
            if str(option["value"]) == normalized:
                return str(option["label"])
        return "All books"

    def consume_leaderboard_flash_messages() -> dict[str, str | None]:
        stored = session.pop("leaderboard_flash_messages", None)
        if not isinstance(stored, dict):
            stored = {}
        return {
            "leaderboard_message": str(stored.get("leaderboard_message", "")).strip() or None,
            "leaderboard_consensus_message": str(stored.get("leaderboard_consensus_message", "")).strip() or None,
            "leaderboard_consensus_error": str(stored.get("leaderboard_consensus_error", "")).strip() or None,
        }

    def set_leaderboard_flash_messages(**messages: str | None) -> None:
        payload = {
            key: str(value).strip()
            for key, value in messages.items()
            if str(value or "").strip()
        }
        if payload:
            session["leaderboard_flash_messages"] = payload
        else:
            session.pop("leaderboard_flash_messages", None)

    def load_leaderboard_model_bundles(saved_specs: list[dict]) -> tuple[list[str], dict[str, tuple[object, dict]], list[str]]:
        trained_specs = [
            spec
            for spec in saved_specs
            if bool(spec.get("has_trained_model"))
            and normalize_model_type(spec.get("model_type", DEFAULT_MODEL_TYPE)) != "h2o_automl"
        ]
        spec_names = [str(spec["name"]) for spec in trained_specs]
        model_bundles: dict[str, tuple[object, dict]] = {}
        for spec in trained_specs:
            spec_name = str(spec["name"])
            if spec_name == app_state.active_spec_name:
                model_bundles[spec_name] = (app_state.active_model, app_state.active_metadata)
                continue
            model_type = normalize_model_type(spec.get("model_type", DEFAULT_MODEL_TYPE))
            model_path, metadata_path = spec_model_artifact_paths(spec_name, model_type)
            try:
                model_bundles[spec_name] = load_model_bundle(model_path, metadata_path)
            except FileNotFoundError:
                continue
        skipped_specs = [
            str(spec["name"])
            for spec in saved_specs
            if not bool(spec.get("has_trained_model"))
        ]
        skipped_specs.extend(
            str(spec["name"])
            for spec in saved_specs
            if bool(spec.get("has_trained_model"))
            and normalize_model_type(spec.get("model_type", DEFAULT_MODEL_TYPE)) == "h2o_automl"
        )
        return spec_names, model_bundles, skipped_specs

    def populate_leaderboard_result(
        context: dict,
        *,
        refresh_runtime: bool,
        backfill_missing_predictions: bool,
    ) -> dict:
        if refresh_runtime:
            sync_result = ensure_runtime_current(requested_spec_names=[app_state.active_spec_name])
            refresh_app_state_from_sync(app_state, sync_result)
            context.clear()
            context.update(base_context())
        spec_names, model_bundles, skipped_specs = load_leaderboard_model_bundles(context["saved_specs"])
        selected_consensus_spec_names = [
            spec_name
            for spec_name in context.get("selected_consensus_spec_names", [])
            if spec_name in spec_names
        ]
        context["leaderboard_tracked_spec_names"] = spec_names
        context["leaderboard_omitted_spec_names"] = []
        sync_messages = [app_state.sync_message]
        if skipped_specs:
            sync_messages.append(
                "Skipped leaderboard grading for specs without trained artifacts or unsupported runtime requirements: "
                f"{', '.join(skipped_specs)}."
            )
        context["sync_message"] = " ".join(message for message in sync_messages if message)
        archive_rows = load_prediction_archive()
        if backfill_missing_predictions:
            backfilled_rows, backfill_counts = backfill_prediction_archive_rows_for_lines(
                starts=app_state.starts,
                model_bundles=model_bundles,
                spec_names=spec_names,
                rows=archive_rows,
            )
            if backfilled_rows:
                persist_prediction_archive_rows(starts=app_state.starts, new_rows=backfilled_rows)
                archive_rows = load_prediction_archive()
                if not context.get("leaderboard_message"):
                    created_predictions = int(backfill_counts["created_rows"])
                    context["leaderboard_message"] = (
                        f"Backfilled {created_predictions} missing historical leaderboard prediction"
                        f"{'' if created_predictions == 1 else 's'} using prior-day data and the actual lineup."
                    )
        leaderboard_result = build_ats_leaderboard(
            starts=app_state.starts,
            model_bundles=model_bundles,
            spec_names=spec_names,
            consensus_spec_names=selected_consensus_spec_names,
            saved_consensus_groups=context.get("saved_consensus_groups", []),
            archive_rows=archive_rows,
            recompute_missing_predictions=False,
            bookmaker_filter=context["leaderboard_form"]["bookmaker_filter"],
        )
        context["leaderboard_result"] = leaderboard_result
        return leaderboard_result

    def load_model_detail_bundles(spec_names: list[str]) -> tuple[dict[str, tuple[object, dict]], list[str]]:
        model_bundles: dict[str, tuple[object, dict]] = {}
        unavailable_specs: list[str] = []
        for spec_name in spec_names:
            spec = load_spec(spec_name)
            model_type = normalize_model_type(spec.get("model_type", DEFAULT_MODEL_TYPE))
            model_path, metadata_path = spec_model_artifact_paths(spec_name, model_type)
            if spec_name == app_state.active_spec_name:
                model_bundles[spec_name] = (app_state.active_model, app_state.active_metadata)
                continue
            if not model_path.exists() or not metadata_path.exists():
                unavailable_specs.append(spec_name)
                continue
            try:
                model_bundles[spec_name] = load_model_bundle(model_path, metadata_path)
            except FileNotFoundError:
                unavailable_specs.append(spec_name)
        return model_bundles, unavailable_specs

    def populate_model_detail_result(context: dict) -> dict | None:
        target = resolve_model_detail_target(context, context["model_detail_form"]["target"])
        model_bundles, unavailable_specs = load_model_detail_bundles(target["available_spec_names"])
        target["available_spec_names"] = [spec_name for spec_name in target["available_spec_names"] if spec_name in model_bundles]
        if target["kind"] == "spec" and not target["available_spec_names"]:
            context["warning"] = (
                f"{target['name']} does not currently have a trained artifact available for detailed grading."
            )
            return None

        archive_rows = load_prediction_archive()
        if target["available_spec_names"]:
            backfilled_rows, backfill_counts = backfill_prediction_archive_rows_for_lines(
                starts=app_state.starts,
                model_bundles=model_bundles,
                spec_names=target["available_spec_names"],
                rows=archive_rows,
            )
            if backfilled_rows:
                persist_prediction_archive_rows(starts=app_state.starts, new_rows=backfilled_rows)
                archive_rows = load_prediction_archive()
                created_predictions = int(backfill_counts["created_rows"])
                context["model_detail_message"] = (
                    f"Backfilled {created_predictions} missing historical prediction"
                    f"{'' if created_predictions == 1 else 's'} for the selected detail view."
                )

        detail_result = build_model_detail(
            starts=app_state.starts,
            model_bundles=model_bundles,
            target_kind=target["kind"],
            target_name=target["name"],
            target_spec_names=target["available_spec_names"],
            requested_spec_names=target["requested_spec_names"],
            target_group_id=target.get("group_id"),
            archive_rows=archive_rows,
            recompute_missing_predictions=False,
            bookmaker_filter=context["leaderboard_form"]["bookmaker_filter"],
        )
        context["model_detail_result"] = detail_result
        if unavailable_specs and target["kind"] == "consensus":
            unavailable_label = ", ".join(unavailable_specs)
            context["warning"] = (
                f"Some consensus specs do not currently have trained artifacts available: {unavailable_label}."
            )
        return detail_result

    def base_context() -> dict:
        active_spec = load_spec()
        active_model_type = normalize_model_type(active_spec.get("model_type", DEFAULT_MODEL_TYPE))
        active_spec_name = str(active_spec.get("name", "active"))
        saved_specs = current_saved_specs()
        saved_consensus_groups = load_saved_consensus_groups()
        bookmaker_options = current_bookmaker_options()
        today_bookmaker_filter = resolve_bookmaker_filter(get_today_bookmaker_filter(), bookmaker_options)
        leaderboard_bookmaker_filter = resolve_bookmaker_filter(
            get_leaderboard_bookmaker_filter(),
            bookmaker_options,
        )
        selected_consensus_spec_names = get_selected_consensus_spec_names()
        selected_spec_names = [active_spec_name]
        archive_rows = load_prediction_archive()
        automation_settings = load_line_pull_automation_settings()
        automation_installed = launch_agent_installed()
        latest_archive_date = app_state.source_max_date
        if archive_rows:
            latest_archive_date = max(
                pd.to_datetime(row.get("game_date"))
                for row in archive_rows
                if row.get("game_date")
            )
        leaderboard_flash_messages = consume_leaderboard_flash_messages()
        today_target_options = build_today_run_options(saved_specs, saved_consensus_groups)
        default_today_target = today_target_options[0]["value"] if today_target_options else ""
        model_detail_target_options = build_model_detail_target_options(saved_specs, saved_consensus_groups)
        default_detail_target = default_model_detail_target(model_detail_target_options)
        return {
            "pitchers": app_state.pitchers,
            "teams": app_state.teams,
            "today": pd.Timestamp.today().strftime("%Y-%m-%d"),
            "current_return_to": current_return_to(),
            "source_max_date": app_state.source_max_date.strftime("%Y-%m-%d"),
            "sync_message": app_state.sync_message,
            "leaderboard_message": leaderboard_flash_messages["leaderboard_message"],
            "leaderboard_consensus_message": leaderboard_flash_messages["leaderboard_consensus_message"],
            "leaderboard_consensus_error": leaderboard_flash_messages["leaderboard_consensus_error"],
            "result": None,
            "results": [],
            "error": None,
            "warning": None,
            "slate_warning": None,
            "slate_report_message": None,
            "form": {
                "pitcher": "",
                "team": "",
                "cutoff_date": pd.Timestamp.today().strftime("%Y-%m-%d"),
                "home_start": "home",
                "compare_to_line": False,
                "developer_mode": False,
                "selected_spec_names": selected_spec_names,
            },
            "slate_form": {
                "game_date": pd.Timestamp.today().strftime("%Y-%m-%d"),
                "compare_to_line": False,
                "selected_spec_names": selected_spec_names,
            },
            "slate_result": None,
            "slate_preview": None,
            "slate_preview_exact": False,
            "slate_preview_show_banner": True,
            "today_form": {
                "target": default_today_target,
                "bookmaker_filter": today_bookmaker_filter,
            },
            "today_preview": None,
            "today_result": None,
            "today_message": None,
            "today_pick_export": None,
            "model_detail_form": {
                "target": default_detail_target,
            },
            "model_detail_target_options": model_detail_target_options,
            "model_detail_result": None,
            "model_detail_message": None,
            "backtest_form": {
                "date_from": app_state.source_max_date.strftime("%Y-%m-%d"),
                "date_to": app_state.source_max_date.strftime("%Y-%m-%d"),
                "pitcher": "",
                "team": "",
                "compare_to_line": False,
                "selected_spec_names": selected_spec_names,
            },
            "backtest_result": None,
            "backtest_report_message": None,
            "archive_form": {
                "date_from": latest_archive_date.strftime("%Y-%m-%d"),
                "date_to": latest_archive_date.strftime("%Y-%m-%d"),
                "pitcher": "",
                "team": "",
                "spec_name": "",
            },
            "archive_result": None,
            "archive_report_message": None,
            "archive_row_count": len(archive_rows),
            "feature_catalog": app_state.feature_catalog,
            "training_windows": TRAINING_WINDOW_PRESETS,
            "model_catalog": MODEL_CATALOG,
            "model_hyperparameter_catalog": MODEL_HYPERPARAMETER_CATALOG,
            "saved_specs": saved_specs,
            "saved_consensus_groups": saved_consensus_groups,
            "selected_consensus_spec_names": selected_consensus_spec_names,
            "today_target_options": today_target_options,
            "saved_spec_lookup": saved_spec_lookup(saved_specs),
            "active_spec_name": app_state.active_spec_name,
            "team_colors": TEAM_PRIMARY_COLORS,
            "tuner_result": None,
            "tuner_message": None,
            "tuner_form": build_tuner_form(
                selected_features=active_spec.get("features", []),
                training_window=active_spec.get("training_window", "all_available"),
                model_type=active_model_type,
                decay_constant_days=float(active_spec.get("decay_constant_days", 90.0)),
                model_params=active_spec.get("model_params", {}),
                spec_name="",
                overwrite_existing=False,
                load_spec_name=active_spec.get("name", "active"),
                notes=active_spec.get("notes"),
                rationale=active_spec.get("rationale"),
                tags=active_spec.get("tags", []),
            ),
            "spec_manager_form": {
                "rename_from": active_spec_name,
                "rename_to": "",
            },
            "spec_compare_form": {
                "left_spec_name": active_spec_name,
                "right_spec_name": "",
            },
            "spec_comparison": None,
            "leaderboard_result": None,
            "leaderboard_tracked_spec_names": [],
            "leaderboard_omitted_spec_names": [],
            "bookmaker_options": bookmaker_options,
            "leaderboard_form": {
                "bookmaker_filter": leaderboard_bookmaker_filter,
            },
            "feature_impact_snapshot": load_feature_impact_snapshot(),
            "odds_api_key_present": effective_odds_api_key_present(),
            "masked_odds_api_key": masked_odds_api_key(),
            "settings_message": request.args.get("settings_message"),
            "settings_error": request.args.get("settings_error"),
            "automation_settings": automation_settings,
            "automation_launch_agent_installed": automation_installed,
            "automation_launch_agent_path": str(LAUNCH_AGENT_PATH),
            "automation_next_run_at": next_automation_run_display(automation_settings, installed=automation_installed),
            "automation_run_log": load_automation_run_log(),
            "automation_message": request.args.get("automation_message"),
            "automation_error": request.args.get("automation_error"),
        }

    def render_home(context: dict) -> str:
        payload = dict(context)
        payload["active_page"] = "home"
        return render_template("index.html", **payload)

    def render_tuner(context: dict) -> str:
        payload = dict(context)
        payload["active_page"] = "model_tuner"
        return render_template("tuner.html", **payload)

    def render_slate(context: dict) -> str:
        payload = dict(context)
        payload["active_page"] = "slate"
        return render_template("slate.html", **payload)

    def render_today(context: dict) -> str:
        payload = dict(context)
        payload["active_page"] = "today"
        return render_template("today.html", **payload)

    def render_model_detail(context: dict) -> str:
        payload = dict(context)
        payload["active_page"] = "model_details"
        return render_template("model_details.html", **payload)

    def render_leaderboard(context: dict) -> str:
        payload = dict(context)
        payload["active_page"] = "leaderboard"
        return render_template("leaderboard.html", **payload)

    def render_automation(context: dict) -> str:
        payload = dict(context)
        payload["active_page"] = "automation"
        return render_template("automation.html", **payload)

    def render_backtests(context: dict) -> str:
        payload = dict(context)
        payload["active_page"] = "backtests"
        return render_template("backtests.html", **payload)

    def render_archive(context: dict) -> str:
        payload = dict(context)
        payload["active_page"] = "archive"
        return render_template("archive.html", **payload)

    def _annotate_preview_navigation(preview: dict) -> dict:
        display_date_value = preview.get("display_date") or preview.get("selected_date") or preview.get("requested_date")
        if display_date_value:
            display_date = pd.to_datetime(display_date_value)
            preview["display_date"] = display_date.strftime("%Y-%m-%d")
            preview["previous_date"] = (display_date - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            preview["next_date"] = (display_date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        else:
            preview["previous_date"] = None
            preview["next_date"] = None
        return preview

    def _cached_pitcher_line_summary(
        *,
        pitcher_name: str | None,
        opponent_team: str,
        game_date: str | pd.Timestamp,
        home_start: bool,
        starts: pd.DataFrame,
        bookmaker_filter: str,
    ) -> dict | None:
        normalized_name = str(pitcher_name or "").strip()
        if not normalized_name or normalized_name.upper() == "TBD":
            return None
        try:
            resolved_pitcher = resolve_pitcher_name(starts, normalized_name)
        except Exception:  # noqa: BLE001
            resolved_pitcher = normalized_name
        return find_cached_line_summary(
            game_date=pd.to_datetime(game_date),
            pitcher=resolved_pitcher,
            opponent_team=opponent_team,
            home_start=home_start,
            bookmaker_filter=bookmaker_filter,
        )

    def hydrate_matchups_with_cached_lines(matchups: list[dict], *, starts: pd.DataFrame, bookmaker_filter: str) -> list[dict]:
        for matchup in matchups:
            game_date = matchup.get("game_date") or matchup.get("display_date") or matchup.get("selected_date")
            if not game_date:
                continue
            away_line = _cached_pitcher_line_summary(
                pitcher_name=matchup.get("away_pitcher", {}).get("name"),
                opponent_team=str(matchup.get("home_team", "")).upper(),
                game_date=game_date,
                home_start=False,
                starts=starts,
                bookmaker_filter=bookmaker_filter,
            )
            home_line = _cached_pitcher_line_summary(
                pitcher_name=matchup.get("home_pitcher", {}).get("name"),
                opponent_team=str(matchup.get("away_team", "")).upper(),
                game_date=game_date,
                home_start=True,
                starts=starts,
                bookmaker_filter=bookmaker_filter,
            )
            matchup.setdefault("away_pitcher", {})["line_summary"] = away_line
            matchup.setdefault("home_pitcher", {})["line_summary"] = home_line
        return matchups

    def trained_today_specs(saved_specs: list[dict]) -> list[dict]:
        return [spec for spec in saved_specs if bool(spec.get("has_trained_model"))]

    def build_today_run_options(saved_specs: list[dict], saved_consensus_groups: list[dict]) -> list[dict]:
        trained_specs = trained_today_specs(saved_specs)
        trained_spec_names = {str(spec["name"]) for spec in trained_specs}
        options: list[dict] = []
        for spec in trained_specs:
            model_type = str(spec.get("model_type", DEFAULT_MODEL_TYPE))
            model_label = MODEL_CATALOG.get(model_type, {}).get("label", model_type)
            options.append(
                {
                    "value": f"spec:{spec['name']}",
                    "label": str(spec["name"]),
                    "kind": "Model",
                    "description": f"{model_label} · {spec.get('feature_count', 0)} features",
                }
            )
        for group in saved_consensus_groups:
            group_spec_names = [str(spec_name) for spec_name in group.get("spec_names", []) if str(spec_name) in trained_spec_names]
            if len(group_spec_names) < 2 or len(group_spec_names) != len(group.get("spec_names", [])):
                continue
            options.append(
                {
                    "value": f"consensus:{group['id']}",
                    "label": str(group["name"]),
                    "kind": "Consensus",
                    "description": ", ".join(group_spec_names),
                }
            )
        return options

    def build_model_detail_target_options(saved_specs: list[dict], saved_consensus_groups: list[dict]) -> list[dict]:
        options: list[dict] = []
        trained_spec_names = {str(spec["name"]) for spec in saved_specs if bool(spec.get("has_trained_model"))}
        for spec in saved_specs:
            model_type = str(spec.get("model_type", DEFAULT_MODEL_TYPE))
            model_label = MODEL_CATALOG.get(model_type, {}).get("label", model_type)
            trained = bool(spec.get("has_trained_model"))
            options.append(
                {
                    "value": f"spec:{spec['name']}",
                    "label": str(spec["name"]),
                    "kind": "Model",
                    "description": (
                        f"{model_label} · {spec.get('feature_count', 0)} features"
                        f"{'' if trained else ' · no trained artifact'}"
                    ),
                    "available": trained,
                }
            )
        for group in saved_consensus_groups:
            requested_spec_names = [str(spec_name) for spec_name in group.get("spec_names", []) if str(spec_name).strip()]
            available_spec_names = [spec_name for spec_name in requested_spec_names if spec_name in trained_spec_names]
            options.append(
                {
                    "value": f"consensus:{group['id']}",
                    "label": str(group["name"]),
                    "kind": "Consensus",
                    "description": ", ".join(requested_spec_names),
                    "available": len(available_spec_names) >= 2,
                }
            )
        return options

    def resolve_today_run_target(context: dict, target_value: str) -> tuple[str, list[str], str]:
        normalized_value = str(target_value or "").strip()
        saved_specs = {str(spec["name"]): spec for spec in trained_today_specs(context["saved_specs"])}
        saved_groups = {str(group["id"]): group for group in context["saved_consensus_groups"]}
        if normalized_value.startswith("spec:"):
            spec_name = normalized_value.split(":", 1)[1].strip()
            if spec_name not in saved_specs:
                raise ValueError("Select a trained saved spec for Today.")
            return normalized_value, [spec_name], spec_name
        if normalized_value.startswith("consensus:"):
            group_id = normalized_value.split(":", 1)[1].strip()
            group = saved_groups.get(group_id)
            if group is None:
                raise ValueError("Select a saved consensus group for Today.")
            group_spec_names = [str(spec_name) for spec_name in group.get("spec_names", []) if str(spec_name) in saved_specs]
            if len(group_spec_names) < 2 or len(group_spec_names) != len(group.get("spec_names", [])):
                raise ValueError("The selected consensus group is missing one or more trained saved specs.")
            return normalized_value, group_spec_names, str(group.get("name") or "Consensus")
        raise ValueError("Choose a model or saved consensus group before running Today.")

    def default_model_detail_target(options: list[dict]) -> str:
        if not options:
            return ""
        first_available = next((option["value"] for option in options if option.get("available")), None)
        return str(first_available or options[0]["value"])

    def resolve_model_detail_target(context: dict, target_value: str) -> dict:
        normalized_value = str(target_value or "").strip()
        if not normalized_value:
            raise ValueError("Choose a model or consensus to view.")
        spec_lookup = context["saved_spec_lookup"]
        group_lookup = {str(group["id"]): group for group in context["saved_consensus_groups"]}
        if normalized_value.startswith("spec:"):
            spec_name = normalized_value.split(":", 1)[1].strip()
            spec = spec_lookup.get(spec_name)
            if spec is None:
                raise ValueError("The selected model could not be found.")
            return {
                "kind": "spec",
                "value": normalized_value,
                "name": spec_name,
                "requested_spec_names": [spec_name],
                "available_spec_names": ([spec_name] if bool(spec.get("has_trained_model")) else []),
                "description": f"Model · {spec_name}",
            }
        if normalized_value.startswith("consensus:"):
            group_id = normalized_value.split(":", 1)[1].strip()
            group = group_lookup.get(group_id)
            if group is None:
                raise ValueError("The selected consensus could not be found.")
            requested_spec_names = [str(spec_name) for spec_name in group.get("spec_names", []) if str(spec_name).strip()]
            available_spec_names = [
                spec_name
                for spec_name in requested_spec_names
                if bool(spec_lookup.get(spec_name, {}).get("has_trained_model"))
            ]
            return {
                "kind": "consensus",
                "value": normalized_value,
                "name": str(group.get("name") or "Consensus"),
                "group_id": group_id,
                "requested_spec_names": requested_spec_names,
                "available_spec_names": available_spec_names,
                "description": f"Consensus · {str(group.get('name') or 'Consensus')}",
            }
        raise ValueError("Choose a valid model or consensus to view.")

    def populate_today_preview(context: dict) -> dict:
        preview = preview_daily_slate(
            pd.to_datetime(context["today"]),
            search_upcoming=False,
        )
        hydrate_matchups_with_cached_lines(
            preview.get("matchups", []),
            starts=app_state.starts,
            bookmaker_filter=context["today_form"]["bookmaker_filter"],
        )
        context["today_preview"] = preview
        return preview

    def preview_line_coverage(preview: dict) -> tuple[int, int]:
        total_starters = 0
        starters_with_lines = 0
        for matchup in preview.get("matchups", []):
            away_pitcher = matchup.get("away_pitcher", {})
            home_pitcher = matchup.get("home_pitcher", {})
            for pitcher in (away_pitcher, home_pitcher):
                pitcher_name = str(pitcher.get("name", "")).strip()
                if not pitcher_name or pitcher_name.upper() == "TBD":
                    continue
                total_starters += 1
                if pitcher.get("line_summary"):
                    starters_with_lines += 1
        return starters_with_lines, total_starters

    def _format_pick_line_value(value: float) -> str:
        return f"{float(value):.1f}"

    def _format_pick_edge(value: float) -> str:
        return f"{float(value):+.1f}"

    def build_today_pick_export(today_result: dict, *, edge_threshold: float = 0.5) -> dict:
        selected_spec_names = [str(spec_name) for spec_name in today_result.get("selected_spec_names", []) if str(spec_name)]
        pick_rows: list[dict] = []
        if not selected_spec_names:
            return {
                "threshold": edge_threshold,
                "count": 0,
                "plaintext": "",
                "rows": [],
            }

        for row in today_result.get("rows", []):
            line_comparisons = row.get("line_comparisons", {})
            candidate_comparisons = []
            for spec_name in selected_spec_names:
                comparison = line_comparisons.get(spec_name)
                if not comparison or not comparison.get("available"):
                    candidate_comparisons = []
                    break
                predicted_edge = comparison.get("predicted_edge")
                predicted_side = str(comparison.get("predicted_side") or "").lower()
                line_value = comparison.get("line")
                if predicted_edge is None or line_value is None or predicted_side not in {"over", "under"}:
                    candidate_comparisons = []
                    break
                candidate_comparisons.append(
                    {
                        "edge": float(predicted_edge),
                        "side": predicted_side,
                        "line": float(line_value),
                    }
                )

            if not candidate_comparisons:
                continue

            if len(candidate_comparisons) == 1:
                first = candidate_comparisons[0]
                if abs(first["edge"]) < edge_threshold:
                    continue
                avg_edge = first["edge"]
                side = first["side"]
                line_value = first["line"]
            else:
                first_side = candidate_comparisons[0]["side"]
                if any(item["side"] != first_side or abs(item["edge"]) < edge_threshold for item in candidate_comparisons):
                    continue
                avg_edge = sum(item["edge"] for item in candidate_comparisons) / len(candidate_comparisons)
                side = first_side
                line_value = candidate_comparisons[0]["line"]

            pick_rows.append(
                {
                    "pitcher": str(row.get("pitcher", "")).strip(),
                    "side": side,
                    "line": line_value,
                    "avg_edge": avg_edge,
                    "text": (
                        f"{str(row.get('pitcher', '')).strip()} {side.title()} "
                        f"{_format_pick_line_value(line_value)}; {_format_pick_edge(avg_edge)}"
                    ),
                }
            )

        return {
            "threshold": edge_threshold,
            "count": len(pick_rows),
            "plaintext": "\n".join(pick_row["text"] for pick_row in pick_rows),
            "rows": pick_rows,
        }

    def populate_slate_preview(context: dict, game_date: str, *, exact_preview: bool) -> dict:
        preview = preview_daily_slate(
            pd.to_datetime(game_date),
            search_upcoming=not exact_preview,
        )
        context["slate_preview"] = _annotate_preview_navigation(preview)
        context["slate_preview_exact"] = exact_preview
        context["slate_preview_show_banner"] = not exact_preview
        return context["slate_preview"]

    def slate_context_from_request(context: dict) -> tuple[dict, str, bool]:
        selected_spec_names = normalize_selected_spec_names(
            request.args.getlist("slate_spec_names"),
            fallback=context["slate_form"]["selected_spec_names"],
        )
        compare_to_line = request.args.get("slate_compare_to_line") in {"1", "true", "on"}
        prediction_date = request.args.get("game_date", context["slate_form"]["game_date"]).strip()
        preview_date = request.args.get("preview_date", context["today"]).strip()
        exact_preview = request.args.get("exact_preview") == "1"
        slate_form = {
            "game_date": prediction_date,
            "compare_to_line": compare_to_line,
            "selected_spec_names": list(dict.fromkeys(selected_spec_names)),
        }
        context["slate_form"] = slate_form
        return slate_form, preview_date, exact_preview

    def slate_context_from_post(context: dict) -> tuple[str, dict, str, bool]:
        slate_action = request.form.get("slate_action", "custom")
        selected_spec_names = normalize_selected_spec_names(
            request.form.getlist("slate_spec_names"),
            fallback=context["slate_form"]["selected_spec_names"],
        )
        prediction_date = request.form.get("game_date", context["today"]).strip()
        preview_date = request.form.get("preview_date", context["today"]).strip()
        preview_exact = request.form.get("preview_exact") == "1"
        slate_form = {
            "game_date": prediction_date,
            "compare_to_line": request.form.get("slate_compare_to_line") == "on",
            "selected_spec_names": list(dict.fromkeys(selected_spec_names)),
        }
        context["slate_form"] = slate_form
        return slate_action, slate_form, preview_date, preview_exact

    def populate_slate_result(
        context: dict,
        *,
        slate_action: str,
        slate_form: dict,
        preview_date: str,
        preview_exact: bool,
    ) -> dict:
        populate_slate_preview(context, preview_date, exact_preview=preview_exact)
        if slate_action == "preview_analyze":
            selected_date = pd.to_datetime(request.form.get("analysis_game_date", preview_date))
            requested_spec_names = [app_state.active_spec_name]
            compare_to_line = line_comparison_allowed_for_date(selected_date)
        else:
            selected_date = pd.to_datetime(slate_form["game_date"])
            requested_spec_names = slate_form["selected_spec_names"]
            compare_to_line = (
                slate_form["compare_to_line"]
                and line_comparison_allowed_for_date(selected_date)
            )
            context["slate_form"]["compare_to_line"] = compare_to_line
        if live_line_pull_requires_key(game_date=selected_date, compare_to_line=compare_to_line):
            compare_to_line = False
            context["slate_form"]["compare_to_line"] = False
            context["settings_error"] = (
                "Save an Odds API key before requesting live strikeout lines."
            )

        sync_result = ensure_runtime_current(requested_spec_names=requested_spec_names)
        context["sync_message"] = sync_result.message
        if any(sync_result.model_fallbacks.values()):
            context["slate_warning"] = sync_result.message
        context["_runtime_starts"] = sync_result.starts
        slate_result = project_daily_slate(
            starts=sync_result.starts,
            model_bundles=sync_result.models,
            selected_spec_names=requested_spec_names,
            game_date=selected_date,
            compare_to_line=compare_to_line,
            search_upcoming=False,
        )
        context["slate_result"] = slate_result
        if slate_result.get("selected_date"):
            actual_selected_date = pd.to_datetime(slate_result["selected_date"])
            if actual_selected_date - pd.Timedelta(days=1) > app_state.source_max_date:
                context["slate_warning"] = (
                    f"The automatic cutoff for this slate is "
                    f"{human_date(actual_selected_date - pd.Timedelta(days=1))}, "
                    f"but the latest local training data point is {human_date(app_state.source_max_date)}. "
                    "Any projections will use the latest local data currently cached."
                )
        return slate_result

    def populate_backtest_result(context: dict) -> dict:
        selected_spec_names = normalize_selected_spec_names(
            request.form.getlist("backtest_spec_names"),
            fallback=context["backtest_form"]["selected_spec_names"],
        )
        backtest_form = {
            "date_from": request.form.get("date_from", context["backtest_form"]["date_from"]).strip(),
            "date_to": request.form.get("date_to", context["backtest_form"]["date_to"]).strip(),
            "pitcher": request.form.get("pitcher", "").strip(),
            "team": request.form.get("team", "").strip().upper(),
            "compare_to_line": request.form.get("backtest_compare_to_line") == "on",
            "selected_spec_names": list(dict.fromkeys(selected_spec_names)),
        }
        context["backtest_form"] = backtest_form
        date_from = pd.to_datetime(backtest_form["date_from"])
        date_to = pd.to_datetime(backtest_form["date_to"])
        if date_to > app_state.source_max_date:
            context["warning"] = (
                f"The latest local historical row is {human_date(app_state.source_max_date)}. "
                "Any future dates beyond that cannot be replayed until the corpus advances."
            )

        sync_result = ensure_runtime_current(requested_spec_names=backtest_form["selected_spec_names"])
        context["sync_message"] = sync_result.message
        backtest_result = run_historical_backtest(
            starts=sync_result.starts,
            model_bundles=sync_result.models,
            selected_spec_names=backtest_form["selected_spec_names"],
            date_from=date_from,
            date_to=date_to,
            pitcher=backtest_form["pitcher"] or None,
            opponent_team=backtest_form["team"] or None,
            compare_to_line=backtest_form["compare_to_line"],
        )
        context["backtest_result"] = backtest_result
        return backtest_result

    def populate_archive_review(context: dict) -> dict:
        archive_form = {
            "date_from": request.form.get("date_from", context["archive_form"]["date_from"]).strip(),
            "date_to": request.form.get("date_to", context["archive_form"]["date_to"]).strip(),
            "pitcher": request.form.get("pitcher", "").strip(),
            "team": request.form.get("team", "").strip().upper(),
            "spec_name": request.form.get("spec_name", "").strip(),
        }
        context["archive_form"] = archive_form
        archive_rows = load_prediction_archive()
        context["archive_row_count"] = len(archive_rows)
        if not archive_rows:
            context["archive_result"] = build_prediction_archive_review([])
            return context["archive_result"]

        sync_result = ensure_runtime_current()
        context["sync_message"] = sync_result.message
        settled_rows = settle_prediction_archive_rows(starts=sync_result.starts)
        context["archive_row_count"] = len(settled_rows)
        review_result = build_prediction_archive_review(
            settled_rows,
            date_from=pd.to_datetime(archive_form["date_from"]) if archive_form["date_from"] else None,
            date_to=pd.to_datetime(archive_form["date_to"]) if archive_form["date_to"] else None,
            pitcher=archive_form["pitcher"] or None,
            opponent_team=archive_form["team"] or None,
            spec_name=archive_form["spec_name"] or None,
        )
        context["archive_result"] = review_result
        return review_result

    def download_response(payload: bytes, *, filename: str, mimetype: str) -> Response:
        return Response(
            payload,
            mimetype=mimetype,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/")
    def index() -> str:
        return render_home(base_context())

    @app.get("/model-details")
    def model_details_page() -> str:
        context = base_context()
        context["model_detail_form"] = {
            "target": request.args.get("detail_target", context["model_detail_form"]["target"]).strip(),
        }
        try:
            if context["model_detail_target_options"]:
                populate_model_detail_result(context)
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_model_detail(context)

    @app.get("/today")
    def today_page() -> str:
        context = base_context()
        requested_bookmaker_filter = request.args.get("bookmaker_filter")
        if requested_bookmaker_filter is not None:
            context["today_form"]["bookmaker_filter"] = resolve_bookmaker_filter(
                requested_bookmaker_filter,
                context["bookmaker_options"],
            )
            set_today_bookmaker_filter(context["today_form"]["bookmaker_filter"])
        try:
            populate_today_preview(context)
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_today(context)

    @app.get("/slate")
    def slate_page() -> str:
        context = base_context()
        try:
            slate_form, preview_date, exact_preview = slate_context_from_request(context)
            populate_slate_preview(context, preview_date, exact_preview=exact_preview)
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_slate(context)

    @app.get("/model-tuner")
    def model_tuner_page() -> str:
        return render_tuner(base_context())

    @app.get("/automation")
    def automation_page() -> str:
        return render_automation(base_context())

    @app.get("/leaderboard")
    def leaderboard_page() -> str:
        context = base_context()
        requested_bookmaker_filter = request.args.get("bookmaker_filter")
        if requested_bookmaker_filter is not None:
            context["leaderboard_form"]["bookmaker_filter"] = resolve_bookmaker_filter(
                requested_bookmaker_filter,
                context["bookmaker_options"],
            )
            set_leaderboard_bookmaker_filter(context["leaderboard_form"]["bookmaker_filter"])
        try:
            populate_leaderboard_result(
                context,
                refresh_runtime=False,
                backfill_missing_predictions=True,
            )
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_leaderboard(context)

    @app.post("/leaderboard/consensus/select")
    def leaderboard_consensus_select() -> str:
        bookmaker_filter = resolve_bookmaker_filter(
            request.form.get("bookmaker_filter"),
            current_bookmaker_options(),
        )
        set_leaderboard_bookmaker_filter(bookmaker_filter)
        if request.form.get("clear_consensus") == "1":
            set_selected_consensus_spec_names([])
        else:
            set_selected_consensus_spec_names(
                [spec_name.strip() for spec_name in request.form.getlist("consensus_spec") if spec_name.strip()]
            )
        return redirect(url_for("leaderboard_page", bookmaker_filter=bookmaker_filter))

    @app.post("/leaderboard/consensus/save")
    def leaderboard_consensus_save() -> str:
        selected_consensus_spec_names = get_selected_consensus_spec_names()
        consensus_name = request.form.get("consensus_name", "").strip()
        try:
            group = save_consensus_group(consensus_name, selected_consensus_spec_names)
            set_leaderboard_flash_messages(leaderboard_consensus_message=f'Saved consensus "{group["name"]}".')
            return redirect(url_for("leaderboard_page"))
        except Exception as exc:  # noqa: BLE001
            set_leaderboard_flash_messages(leaderboard_consensus_error=str(exc))
            return redirect(url_for("leaderboard_page"))

    @app.post("/leaderboard/consensus/delete")
    def leaderboard_consensus_delete() -> str:
        group_id = request.form.get("group_id", "").strip()
        deleted = delete_consensus_group(group_id)
        message = "Saved consensus deleted." if deleted else "Saved consensus could not be found."
        set_leaderboard_flash_messages(leaderboard_consensus_message=message)
        return redirect(url_for("leaderboard_page"))

    @app.post("/leaderboard/sync")
    def leaderboard_sync() -> str:
        context = base_context()
        posted_bookmaker_filter = request.form.get("bookmaker_filter")
        if posted_bookmaker_filter is not None:
            context["leaderboard_form"]["bookmaker_filter"] = resolve_bookmaker_filter(
                posted_bookmaker_filter,
                context["bookmaker_options"],
            )
            set_leaderboard_bookmaker_filter(context["leaderboard_form"]["bookmaker_filter"])
        try:
            bookmaker_filter = context["leaderboard_form"]["bookmaker_filter"]
            before_sync = summarize_ats_line_database(
                starts=app_state.starts,
                bookmaker_filter=bookmaker_filter,
            )
            sync_result = ensure_runtime_current(
                requested_spec_names=[app_state.active_spec_name],
                force_refresh_corpus=True,
            )
            refresh_app_state_from_sync(app_state, sync_result)
            context.clear()
            context.update(base_context())
            tracked_spec_names, model_bundles, _ = load_leaderboard_model_bundles(context["saved_specs"])
            archive_rows = load_prediction_archive()
            backfilled_rows, backfill_counts = backfill_prediction_archive_rows_for_lines(
                starts=app_state.starts,
                model_bundles=model_bundles,
                spec_names=tracked_spec_names,
                rows=archive_rows,
            )
            if backfilled_rows:
                persist_prediction_archive_rows(starts=app_state.starts, new_rows=backfilled_rows)
            leaderboard_result = populate_leaderboard_result(
                context,
                refresh_runtime=False,
                backfill_missing_predictions=False,
            )
            after_sync = leaderboard_result["line_database"]
            unsettled_before = int(before_sync["unsettled_matchups"])
            unsettled_after = int(after_sync["unsettled_matchups"])
            settled_now = max(unsettled_before - unsettled_after, 0)
            created_predictions = int(backfill_counts["created_rows"])
            if int(before_sync["selected_lines"]) == 0:
                context["leaderboard_message"] = "No saved matchups are available for leaderboard result sync."
            elif unsettled_before == 0:
                if created_predictions > 0:
                    context["leaderboard_message"] = (
                        f"All saved leaderboard matchups were already settled. "
                        f"Backfilled {created_predictions} missing historical prediction"
                        f"{'' if created_predictions == 1 else 's'} into the archive."
                    )
                else:
                    context["leaderboard_message"] = "All saved leaderboard matchups were already settled."
            elif settled_now > 0:
                context["leaderboard_message"] = (
                    f"Checked {unsettled_before} unsettled matchup"
                    f"{'' if unsettled_before == 1 else 's'} and settled {settled_now}. "
                    f"{unsettled_after} matchup{'' if unsettled_after == 1 else 's'} "
                    f"still {'needs' if unsettled_after == 1 else 'need'} results."
                )
                if created_predictions > 0:
                    context["leaderboard_message"] += (
                        f" Backfilled {created_predictions} missing historical prediction"
                        f"{'' if created_predictions == 1 else 's'}."
                    )
            else:
                context["leaderboard_message"] = (
                    f"Checked {unsettled_before} unsettled matchup"
                    f"{'' if unsettled_before == 1 else 's'} and did not find any new final results yet."
                )
                if created_predictions > 0:
                    context["leaderboard_message"] += (
                        f" Backfilled {created_predictions} missing historical prediction"
                        f"{'' if created_predictions == 1 else 's'}."
                    )
            set_leaderboard_flash_messages(leaderboard_message=context["leaderboard_message"])
            return redirect(url_for("leaderboard_page", bookmaker_filter=bookmaker_filter))
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_leaderboard(context)

    @app.get("/backtests")
    def backtests_page() -> str:
        return render_backtests(base_context())

    @app.get("/archive")
    def archive_page() -> str:
        context = base_context()
        try:
            archive_rows = load_prediction_archive()
            if archive_rows:
                sync_result = ensure_runtime_current()
                context["sync_message"] = sync_result.message
                settled_rows = settle_prediction_archive_rows(starts=sync_result.starts)
                context["archive_row_count"] = len(settled_rows)
                context["archive_result"] = build_prediction_archive_review(
                    settled_rows,
                    date_from=pd.to_datetime(context["archive_form"]["date_from"]),
                    date_to=pd.to_datetime(context["archive_form"]["date_to"]),
                )
            else:
                context["archive_result"] = build_prediction_archive_review([])
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_archive(context)

    @app.get("/favicon.ico")
    def favicon() -> object:
        return redirect(url_for("static", filename="favicon.svg"), code=302)

    @app.get("/tuner")
    def legacy_model_tuner_page() -> str:
        return redirect(url_for("model_tuner_page"))

    @app.post("/predict")
    def predict() -> str:
        context = base_context()
        selected_spec_names = normalize_selected_spec_names(
            request.form.getlist("spec_names"),
            fallback=context["form"]["selected_spec_names"],
        )
        form = {
            "pitcher": request.form.get("pitcher", "").strip(),
            "team": request.form.get("team", "").strip().upper(),
            "cutoff_date": request.form.get("cutoff_date", context["today"]).strip(),
            "home_start": request.form.get("home_start", "home"),
            "compare_to_line": request.form.get("compare_to_line") == "on",
            "developer_mode": request.form.get("developer_mode") == "on",
            "selected_spec_names": list(dict.fromkeys(selected_spec_names)),
        }
        context["form"] = form

        try:
            cutoff_date = pd.to_datetime(form["cutoff_date"])
            compare_to_line = form["compare_to_line"] and line_comparison_allowed_for_date(cutoff_date)
            if live_line_pull_requires_key(game_date=cutoff_date, compare_to_line=compare_to_line):
                compare_to_line = False
                context["settings_error"] = (
                    "Save an Odds API key before requesting live strikeout lines."
                )
            context["form"]["compare_to_line"] = compare_to_line
            if cutoff_date > app_state.source_max_date:
                context["warning"] = (
                    f"The selected cutoff {human_date(cutoff_date)} is later than the latest local "
                    f"data point {human_date(app_state.source_max_date)}. The prediction uses the "
                    "most recent data currently cached."
                )

            sync_result = ensure_runtime_current(requested_spec_names=form["selected_spec_names"])
            context["sync_message"] = sync_result.message
            results: list[dict] = []
            line_context = None
            resolved_pitcher = resolve_pitcher_name(sync_result.starts, form["pitcher"])
            pitcher_history = sync_result.starts.loc[
                sync_result.starts["player_name"] == resolved_pitcher,
                "pitcher_team",
            ].dropna()
            resolved_pitcher_team = str(pitcher_history.iloc[-1]).upper() if not pitcher_history.empty else None
            lineup_context = build_matchup_lineup_context(
                starts=sync_result.starts,
                pitcher=form["pitcher"],
                pitcher_team=resolved_pitcher_team or "",
                opponent_team=form["team"],
                game_date=cutoff_date,
                home_start=bool(1 if form["home_start"] == "home" else 0),
                attempt_final_confirmation=True,
            )
            if compare_to_line:
                line_context = build_matchup_line_context(
                    starts=sync_result.starts,
                    pitcher=form["pitcher"],
                    opponent_team=form["team"],
                    game_date=cutoff_date,
                    home_start=bool(1 if form["home_start"] == "home" else 0),
                    refresh_live=pd.to_datetime(cutoff_date).normalize() >= pd.Timestamp.today().normalize(),
                )
            for spec_name in form["selected_spec_names"]:
                model, metadata = sync_result.models[spec_name]
                try:
                    prediction = predict_matchup(
                        starts=sync_result.starts,
                        model=model,
                        metadata=metadata,
                        pitcher=form["pitcher"],
                        opponent_team=form["team"],
                        cutoff_date=cutoff_date,
                        home_start=1 if form["home_start"] == "home" else 0,
                        pitcher_team=resolved_pitcher_team,
                        lineup_context=lineup_context,
                    )
                    prediction["developer_mode"] = form["developer_mode"]
                    prediction["spec_name"] = spec_name
                    prediction["model_type"] = metadata.get("model_type", DEFAULT_MODEL_TYPE)
                    prediction["model_label"] = MODEL_CATALOG[prediction["model_type"]]["label"]
                    prediction["error"] = None
                    if compare_to_line:
                        prediction["line_comparison"] = line_context_to_comparison(
                            line_context=line_context or {},
                            predicted_strikeouts=float(prediction["predicted_strikeouts"]),
                            game_date=cutoff_date,
                        )
                except Exception as exc:  # noqa: BLE001
                    model_type = metadata.get("model_type", DEFAULT_MODEL_TYPE)
                    prediction = {
                        "pitcher": form["pitcher"],
                        "pitcher_team": None,
                        "opponent_team": form["team"],
                        "cutoff_date": cutoff_date.strftime("%Y-%m-%d"),
                        "home_start": bool(1 if form["home_start"] == "home" else 0),
                        "predicted_strikeouts": None,
                        "feature_row": {},
                        "model_metrics": metadata.get("metrics", {}),
                        "developer_mode": form["developer_mode"],
                        "spec_name": spec_name,
                        "model_type": model_type,
                        "model_label": MODEL_CATALOG[model_type]["label"],
                        "lineup": {
                            "available": False,
                            "status": "error",
                            "source": "none",
                            "message": str(exc),
                            "is_official": False,
                            "official_last_checked_at": None,
                            "official_last_check_result": "lookup_error",
                            "derived_from_game_pk": None,
                            "derived_from_pitcher_hand": None,
                            "replacement_count": 0,
                            "replacement_details": [],
                            "hitters": [],
                            "used_lineup_features": False,
                            "lineup_feature_count": 0,
                            "lineup_feature_values": {},
                        },
                        "line_comparison": None,
                        "error": str(exc),
                    }
                results.append(prediction)
            context["results"] = results
            context["result"] = results[0] if len(results) == 1 else None
            if results and not form["developer_mode"]:
                try:
                    archive_rows = build_single_prediction_archive_rows(
                        results=results,
                        pitcher=form["pitcher"],
                        opponent_team=form["team"],
                        cutoff_date=cutoff_date,
                        home_start=bool(1 if form["home_start"] == "home" else 0),
                        compare_to_line_requested=form["compare_to_line"],
                        developer_mode=form["developer_mode"],
                        request_origin="ui",
                    )
                    persist_prediction_archive_rows(starts=sync_result.starts, new_rows=archive_rows)
                except Exception as archive_exc:  # noqa: BLE001
                    context["warning"] = context["warning"] or (
                        f"The prediction ran, but archive capture failed: {archive_exc}"
                    )
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)

        return render_home(context)

    @app.post("/slate")
    def slate() -> str:
        context = base_context()
        try:
            slate_action, slate_form, preview_date, preview_exact = slate_context_from_post(context)
            slate_result = populate_slate_result(
                context,
                slate_action=slate_action,
                slate_form=slate_form,
                preview_date=preview_date,
                preview_exact=preview_exact,
            )
            archive_rows = build_slate_prediction_archive_rows(
                slate_result=slate_result,
                request_origin="ui",
            )
            if archive_rows:
                try:
                    persist_prediction_archive_rows(
                        starts=context.get("_runtime_starts", app_state.starts),
                        new_rows=archive_rows,
                    )
                except Exception as archive_exc:  # noqa: BLE001
                    context["slate_warning"] = context["slate_warning"] or (
                        f"The slate projection ran, but archive capture failed: {archive_exc}"
                    )
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)

        return render_slate(context)

    @app.post("/today")
    def today() -> str:
        context = base_context()
        context["today_form"] = {
            "target": request.form.get("today_target", context["today_form"]["target"]).strip(),
            "bookmaker_filter": resolve_bookmaker_filter(
                request.form.get("bookmaker_filter"),
                context["bookmaker_options"],
            ),
        }
        set_today_bookmaker_filter(context["today_form"]["bookmaker_filter"])
        try:
            today_preview = populate_today_preview(context)
            if not today_preview.get("has_games"):
                raise ValueError("No games are scheduled for today.")
            _, selected_spec_names, selection_label = resolve_today_run_target(
                context,
                context["today_form"]["target"],
            )
            saved_line_count, total_starter_count = preview_line_coverage(today_preview)
            sync_result = ensure_runtime_current(requested_spec_names=selected_spec_names)
            context["sync_message"] = sync_result.message
            today_result = project_daily_slate(
                starts=sync_result.starts,
                model_bundles=sync_result.models,
                selected_spec_names=selected_spec_names,
                game_date=pd.to_datetime(context["today"]),
                compare_to_line=True,
                refresh_live_lines=True,
                search_upcoming=False,
                bookmaker_filter=context["today_form"]["bookmaker_filter"],
            )
            hydrate_matchups_with_cached_lines(
                today_result.get("matchups", []),
                starts=sync_result.starts,
                bookmaker_filter=context["today_form"]["bookmaker_filter"],
            )
            context["today_result"] = today_result
            context["today_pick_export"] = build_today_pick_export(today_result)
            selected_book_label = bookmaker_filter_label(
                context["today_form"]["bookmaker_filter"],
                context["bookmaker_options"],
            )
            context["today_message"] = (
                f"Ran {selection_label} against the {selected_book_label.lower()} strikeout lines for today's slate."
            )
            if total_starter_count and saved_line_count < total_starter_count:
                context["warning"] = (
                    f"Saved lines were available for {saved_line_count} of {total_starter_count} listed starters. "
                    "The remaining pitchers were projected without a line match and were left annotated in the results."
                )
            archive_rows = build_slate_prediction_archive_rows(
                slate_result=today_result,
                request_origin="ui_today",
            )
            if archive_rows:
                try:
                    persist_prediction_archive_rows(
                        starts=sync_result.starts,
                        new_rows=archive_rows,
                    )
                except Exception as archive_exc:  # noqa: BLE001
                    context["warning"] = (
                        f"The Today run completed, but archive capture failed: {archive_exc}"
                    )
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_today(context)

    @app.post("/slate/export/json")
    def slate_export_json() -> Response:
        context = base_context()
        slate_action, slate_form, preview_date, preview_exact = slate_context_from_post(context)
        slate_result = populate_slate_result(
            context,
            slate_action=slate_action,
            slate_form=slate_form,
            preview_date=preview_date,
            preview_exact=preview_exact,
        )
        payload, filename = slate_report_json_bytes(slate_result, context["saved_spec_lookup"])
        return download_response(payload, filename=filename, mimetype="application/json")

    @app.post("/slate/export/csv")
    def slate_export_csv() -> Response:
        context = base_context()
        slate_action, slate_form, preview_date, preview_exact = slate_context_from_post(context)
        slate_result = populate_slate_result(
            context,
            slate_action=slate_action,
            slate_form=slate_form,
            preview_date=preview_date,
            preview_exact=preview_exact,
        )
        payload, filename = slate_report_csv_bytes(slate_result)
        return download_response(payload, filename=filename, mimetype="text/csv")

    @app.post("/slate/save-report")
    def slate_save_report() -> str:
        context = base_context()
        try:
            slate_action, slate_form, preview_date, preview_exact = slate_context_from_post(context)
            slate_result = populate_slate_result(
                context,
                slate_action=slate_action,
                slate_form=slate_form,
                preview_date=preview_date,
                preview_exact=preview_exact,
            )
            saved_report = save_slate_report_bundle(slate_result, context["saved_spec_lookup"])
            context["slate_report_message"] = (
                f"Saved slate report {saved_report['report_id']} to {saved_report['directory']} "
                f"with JSON and CSV outputs."
            )
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_slate(context)

    @app.post("/backtests")
    def backtests() -> str:
        context = base_context()
        try:
            populate_backtest_result(context)
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_backtests(context)

    @app.post("/backtests/save-report")
    def backtests_save_report() -> str:
        context = base_context()
        try:
            backtest_result = populate_backtest_result(context)
            saved_report = save_backtest_report_bundle(backtest_result, context["saved_spec_lookup"])
            context["backtest_report_message"] = (
                f"Saved backtest report {saved_report['report_id']} to {saved_report['directory']} "
                f"with JSON and CSV outputs."
            )
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_backtests(context)

    @app.post("/archive")
    def archive_review() -> str:
        context = base_context()
        try:
            populate_archive_review(context)
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_archive(context)

    @app.post("/archive/save-report")
    def archive_save_report() -> str:
        context = base_context()
        try:
            review_result = populate_archive_review(context)
            saved_report = save_prediction_review_bundle(review_result)
            context["archive_report_message"] = (
                f"Saved archive review {saved_report['report_id']} to {saved_report['directory']} "
                f"with JSON and CSV outputs."
            )
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_archive(context)

    @app.post("/feature-tuner/train")
    @app.post("/model-tuner/train")
    def model_tuner_train() -> str:
        context = base_context()
        try:
            selected_features = normalize_feature_selection(request.form.getlist("features"))
            training_window = normalize_training_window(request.form.get("training_window"))
            model_type = normalize_model_type(request.form.get("model_type"))
            decay_constant_days = parse_decay_constant_from_request()
            notes, rationale, tags = parse_experiment_metadata_from_request()
            model_params = parse_model_params_from_request(model_type)
            named_spec = request.form.get("spec_name", "").strip()
            if named_spec.casefold() == "active":
                named_spec = ""
            overwrite_existing = request.form.get("overwrite_existing") == "on"
            if named_spec and spec_exists(named_spec) and not overwrite_existing:
                raise FileExistsError(
                    f"Feature spec '{named_spec}' already exists. Enable overwrite to replace it."
                )
            context["tuner_form"] = build_tuner_form(
                selected_features=selected_features,
                training_window=training_window,
                model_type=model_type,
                decay_constant_days=decay_constant_days,
                model_params=model_params,
                spec_name=named_spec,
                overwrite_existing=overwrite_existing,
                load_spec_name=request.form.get("load_spec_name", "active"),
                notes=notes,
                rationale=rationale,
                tags=tags,
            )
            trained_model, metrics = train_feature_model(
                starts=app_state.starts,
                selected_features=selected_features,
                training_cutoff=app_state.source_max_date,
                decay_constant_days=decay_constant_days,
                training_window=training_window,
                model_type=model_type,
                model_params=model_params,
                test_fraction=0.2,
            )
            model_path, metadata_path = spec_model_artifact_paths("active", model_type)
            save_trained_model(
                model=trained_model,
                selected_features=selected_features,
                training_window=training_window,
                model_type=model_type,
                spec_name="active",
                model_params=model_params,
                metrics=metrics,
                model_path=model_path,
                metadata_path=metadata_path,
            )
            save_active_spec(
                selected_features,
                training_window=training_window,
                model_type=model_type,
                model_params=model_params,
                decay_constant_days=decay_constant_days,
                metrics=metrics,
                notes=notes,
                rationale=rationale,
                tags=tags,
            )
            if named_spec:
                save_spec(
                    name=named_spec,
                    features=selected_features,
                    training_window=training_window,
                    model_type=model_type,
                    model_params=model_params,
                    decay_constant_days=decay_constant_days,
                    overwrite=overwrite_existing,
                    metrics=metrics,
                    notes=notes or "Saved from the model tuner.",
                    rationale=rationale,
                    tags=tags,
                )
                named_model_path, named_metadata_path = spec_model_artifact_paths(named_spec, model_type)
                save_trained_model(
                    model=trained_model,
                    selected_features=selected_features,
                    training_window=training_window,
                    model_type=model_type,
                    spec_name=named_spec,
                    model_params=model_params,
                    metrics=metrics,
                    model_path=named_model_path,
                    metadata_path=named_metadata_path,
                )
            app_state.active_model = trained_model
            app_state.active_metadata = {
                "model_name": model_path.stem,
                "spec_name": "active",
                "model_type": model_type,
                "model_params": model_params,
                "target": "strikeouts",
                "features": selected_features,
                "training_window": training_window,
                "metrics": metrics,
                "runtime_backend": model_runtime_backend(model_type),
                "artifact_strategy": model_artifact_strategy(model_type),
            }
            app_state.active_spec_name = "active"
            context["saved_specs"] = current_saved_specs()
            context["saved_spec_lookup"] = saved_spec_lookup(context["saved_specs"])
            context["tuner_form"] = build_tuner_form(
                selected_features=selected_features,
                training_window=training_window,
                model_type=model_type,
                decay_constant_days=decay_constant_days,
                model_params=model_params,
                spec_name="",
                overwrite_existing=False,
                load_spec_name=named_spec or "active",
                notes=notes,
                rationale=rationale,
                tags=tags,
            )
            context["tuner_result"] = {
                "features": selected_features,
                "training_window": training_window,
                "model_type": model_type,
                "model_params": model_params,
                "decay_constant_days": decay_constant_days,
                "notes": notes,
                "rationale": rationale,
                "tags": tags,
                "metrics": metrics,
            }
            context["tuner_message"] = (
                "Experiment trained with the selected feature set, decay schedule, and advanced settings, saved as the active spec, "
                + (
                    f"and persisted to '{named_spec}' as a retained experiment as well."
                    if named_spec
                    else "and ready for prediction."
                )
            )
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_tuner(context)

    @app.post("/feature-tuner/save")
    @app.post("/model-tuner/save")
    def model_tuner_save() -> str:
        context = base_context()
        try:
            selected_features = normalize_feature_selection(request.form.getlist("features"))
            training_window = normalize_training_window(request.form.get("training_window"))
            model_type = normalize_model_type(request.form.get("model_type"))
            decay_constant_days = parse_decay_constant_from_request()
            notes, rationale, tags = parse_experiment_metadata_from_request()
            model_params = parse_model_params_from_request(model_type)
            spec_name = request.form.get("spec_name", "").strip()
            if spec_name.casefold() == "active":
                raise ValueError("Use training without a version name to update the active spec.")
            overwrite_existing = request.form.get("overwrite_existing") == "on"
            context["tuner_form"] = build_tuner_form(
                selected_features=selected_features,
                training_window=training_window,
                model_type=model_type,
                decay_constant_days=decay_constant_days,
                model_params=model_params,
                spec_name=spec_name,
                overwrite_existing=overwrite_existing,
                load_spec_name=request.form.get("load_spec_name", "active"),
                notes=notes,
                rationale=rationale,
                tags=tags,
            )
            active_spec = load_spec()
            active_metrics = (
                active_spec.get("metrics")
                if active_spec.get("features") == selected_features
                and active_spec.get("training_window", "all_available") == training_window
                and active_spec.get("model_type", DEFAULT_MODEL_TYPE) == model_type
                and active_spec.get("model_params", default_model_params(model_type)) == model_params
                and float(active_spec.get("decay_constant_days", 90.0)) == decay_constant_days
                else None
            )
            saved_path = save_spec(
                name=spec_name,
                features=selected_features,
                training_window=training_window,
                model_type=model_type,
                model_params=model_params,
                decay_constant_days=decay_constant_days,
                overwrite=overwrite_existing,
                metrics=active_metrics,
                notes=notes or "Saved from the model tuner.",
                rationale=rationale,
                tags=tags,
            )
            copied_artifacts = False
            if active_metrics is not None:
                copied_artifacts = copy_spec_artifacts("active", saved_path.stem, model_type)
            context["saved_specs"] = current_saved_specs()
            context["saved_spec_lookup"] = saved_spec_lookup(context["saved_specs"])
            context["tuner_form"] = build_tuner_form(
                selected_features=selected_features,
                training_window=training_window,
                model_type=model_type,
                decay_constant_days=decay_constant_days,
                model_params=model_params,
                spec_name="",
                overwrite_existing=False,
                load_spec_name=saved_path.stem,
                notes=notes,
                rationale=rationale,
                tags=tags,
            )
            context["tuner_message"] = (
                f"Saved experiment spec to {saved_path.name}. "
                + (
                    "A matching trained artifact was copied from the active spec, so it is immediately usable in predictions."
                    if copied_artifacts
                    else "It will be trained automatically the first time you run predictions with that spec if no current artifact exists yet."
                )
            )
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_tuner(context)

    @app.post("/feature-tuner/load")
    @app.post("/model-tuner/load")
    def model_tuner_load() -> str:
        context = base_context()
        try:
            spec_name = request.form.get("load_spec_name", "active").strip()
            loaded_spec = load_spec(spec_name)
            context["saved_specs"] = current_saved_specs()
            loaded_model_type = loaded_spec.get("model_type", DEFAULT_MODEL_TYPE)
            context["tuner_form"] = build_tuner_form(
                selected_features=loaded_spec.get("features", []),
                training_window=loaded_spec.get("training_window", "all_available"),
                model_type=loaded_model_type,
                decay_constant_days=float(loaded_spec.get("decay_constant_days", 90.0)),
                model_params=loaded_spec.get("model_params", default_model_params(loaded_model_type)),
                spec_name=spec_name if spec_name != "active" else "",
                overwrite_existing=False,
                load_spec_name=loaded_spec.get("name", spec_name),
                notes=loaded_spec.get("notes"),
                rationale=loaded_spec.get("rationale"),
                tags=loaded_spec.get("tags", []),
            )
            context["spec_manager_form"] = {
                "rename_from": loaded_spec.get("name", spec_name),
                "rename_to": "",
            }
            context["spec_compare_form"] = {
                "left_spec_name": loaded_spec.get("name", spec_name),
                "right_spec_name": "",
            }
            context["tuner_message"] = f"Loaded model spec '{loaded_spec.get('name', spec_name)}'."
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_tuner(context)

    @app.post("/model-tuner/import")
    def model_tuner_import() -> str:
        context = base_context()
        try:
            spec_file = request.files.get("spec_file")
            if spec_file is None or not spec_file.filename:
                raise ValueError("Choose a JSON spec file to import.")
            raw_payload = json.loads(spec_file.read().decode("utf-8"))
            if not isinstance(raw_payload, dict):
                raise ValueError("Imported spec must be a JSON object.")
            payload = dict(raw_payload)
            imported_name = request.form.get("import_name", "").strip() or str(payload.get("name", "")).strip()
            overwrite_existing = request.form.get("import_overwrite_existing") == "on"
            extra_fields = {
                key: value
                for key, value in payload.items()
                if key
                not in {
                    "name",
                    "features",
                    "training_window",
                    "model_type",
                    "model_params",
                    "decay_constant_days",
                    "metrics",
                    "notes",
                    "rationale",
                    "tags",
                    "runtime_backend",
                    "artifact_strategy",
                    "promoted_from",
                    "promoted_at",
                    "saved_at",
                }
            }
            saved_path = save_spec(
                name=imported_name,
                features=list(payload.get("features", [])),
                training_window=payload.get("training_window", "all_available"),
                model_type=payload.get("model_type", DEFAULT_MODEL_TYPE),
                model_params=payload.get("model_params", {}),
                decay_constant_days=float(payload.get("decay_constant_days", 90.0)),
                overwrite=overwrite_existing,
                metrics=payload.get("metrics"),
                notes=payload.get("notes"),
                rationale=payload.get("rationale"),
                tags=payload.get("tags"),
                runtime_backend=payload.get("runtime_backend"),
                artifact_strategy=payload.get("artifact_strategy"),
                promoted_from=payload.get("promoted_from"),
                promoted_at=payload.get("promoted_at"),
                extra_fields=extra_fields,
            )
            imported_spec = load_spec(saved_path.stem)
            imported_model_type = imported_spec.get("model_type", DEFAULT_MODEL_TYPE)
            context["saved_specs"] = current_saved_specs()
            context["saved_spec_lookup"] = saved_spec_lookup(context["saved_specs"])
            context["tuner_form"] = build_tuner_form(
                selected_features=imported_spec.get("features", []),
                training_window=imported_spec.get("training_window", "all_available"),
                model_type=imported_model_type,
                decay_constant_days=float(imported_spec.get("decay_constant_days", 90.0)),
                model_params=imported_spec.get("model_params", default_model_params(imported_model_type)),
                spec_name=saved_path.stem if saved_path.stem != "active" else "",
                overwrite_existing=False,
                load_spec_name=imported_spec.get("name", saved_path.stem),
                notes=imported_spec.get("notes"),
                rationale=imported_spec.get("rationale"),
                tags=imported_spec.get("tags", []),
            )
            context["tuner_message"] = (
                f"Imported spec '{saved_path.stem}' into your local app storage. "
                "If no trained artifact exists yet, it will train on first use."
            )
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_tuner(context)

    @app.post("/model-tuner/rename")
    def model_tuner_rename() -> str:
        context = base_context()
        try:
            current_name = request.form.get("rename_from", "").strip()
            new_name = request.form.get("rename_to", "").strip()
            overwrite_existing = request.form.get("rename_overwrite_existing") == "on"
            renamed_path = rename_spec(current_name, new_name, overwrite=overwrite_existing)
            context["saved_specs"] = current_saved_specs()
            context["saved_spec_lookup"] = saved_spec_lookup(context["saved_specs"])
            renamed_spec = load_spec(renamed_path.stem)
            renamed_model_type = renamed_spec.get("model_type", DEFAULT_MODEL_TYPE)
            context["tuner_form"] = build_tuner_form(
                selected_features=renamed_spec.get("features", []),
                training_window=renamed_spec.get("training_window", "all_available"),
                model_type=renamed_model_type,
                decay_constant_days=float(renamed_spec.get("decay_constant_days", 90.0)),
                model_params=renamed_spec.get("model_params", default_model_params(renamed_model_type)),
                spec_name=renamed_path.stem,
                overwrite_existing=False,
                load_spec_name=renamed_path.stem,
                notes=renamed_spec.get("notes"),
                rationale=renamed_spec.get("rationale"),
                tags=renamed_spec.get("tags", []),
            )
            context["spec_manager_form"] = {
                "rename_from": renamed_path.stem,
                "rename_to": "",
            }
            context["spec_compare_form"] = {
                "left_spec_name": renamed_path.stem,
                "right_spec_name": "",
            }
            context["tuner_message"] = f"Renamed spec '{current_name}' to '{renamed_path.stem}'."
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_tuner(context)

    @app.post("/model-tuner/delete")
    def model_tuner_delete() -> str:
        context = base_context()
        try:
            spec_name = request.form.get("delete_spec_name", "").strip()
            delete_spec(spec_name)
            context["saved_specs"] = current_saved_specs()
            context["saved_spec_lookup"] = saved_spec_lookup(context["saved_specs"])
            context["tuner_message"] = f"Deleted spec '{spec_name}'."
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_tuner(context)

    @app.post("/model-tuner/compare")
    def model_tuner_compare() -> str:
        context = base_context()
        try:
            left_spec_name = request.form.get("left_spec_name", "").strip()
            right_spec_name = request.form.get("right_spec_name", "").strip()
            if not left_spec_name or not right_spec_name:
                raise ValueError("Choose two saved specs to compare.")
            if left_spec_name == right_spec_name:
                raise ValueError("Choose two different saved specs to compare.")
            context["spec_compare_form"] = {
                "left_spec_name": left_spec_name,
                "right_spec_name": right_spec_name,
            }
            context["spec_comparison"] = compare_specs(left_spec_name, right_spec_name)
            context["tuner_message"] = f"Comparing '{left_spec_name}' against '{right_spec_name}'."
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_tuner(context)

    @app.post("/model-tuner/promote")
    def model_tuner_promote() -> str:
        context = base_context()
        try:
            spec_name = request.form.get("promote_spec_name", "").strip()
            promotion = promote_spec(spec_name)
            active_spec = load_spec()
            active_model_type = active_spec.get("model_type", DEFAULT_MODEL_TYPE)
            active_model_path, active_metadata_path = spec_model_artifact_paths("active", active_model_type)
            app_state.active_model, app_state.active_metadata = load_model_bundle(active_model_path, active_metadata_path)
            app_state.active_spec_name = "active"
            context["saved_specs"] = current_saved_specs()
            context["saved_spec_lookup"] = saved_spec_lookup(context["saved_specs"])
            context["tuner_form"] = build_tuner_form(
                selected_features=active_spec.get("features", []),
                training_window=active_spec.get("training_window", "all_available"),
                model_type=active_model_type,
                decay_constant_days=float(active_spec.get("decay_constant_days", 90.0)),
                model_params=active_spec.get("model_params", default_model_params(active_model_type)),
                spec_name="",
                overwrite_existing=False,
                load_spec_name=spec_name,
                notes=active_spec.get("notes"),
                rationale=active_spec.get("rationale"),
                tags=active_spec.get("tags", []),
            )
            context["tuner_message"] = (
                f"Promoted '{promotion['name']}' to the active spec without retraining."
            )
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_tuner(context)

    @app.post("/model-tuner/refresh-feature-impact")
    def model_tuner_refresh_feature_impact() -> str:
        context = base_context()
        try:
            snapshot = refresh_feature_impact_report()
            context["feature_impact_snapshot"] = snapshot
            context["tuner_message"] = (
                f"Refreshed the active-spec feature-impact report from '{snapshot['spec_name']}'."
            )
        except Exception as exc:  # noqa: BLE001
            context["error"] = str(exc)
        return render_tuner(context)

    @app.post("/settings/save-api-key")
    def save_api_key_route() -> Response:
        return_to = request.form.get("return_to")
        try:
            set_odds_api_key(request.form.get("odds_api_key", ""))
            return redirect_with_notice(
                return_to=return_to,
                settings_message="Odds API key saved to local app settings.",
            )
        except Exception as exc:  # noqa: BLE001
            return redirect_with_notice(
                return_to=return_to,
                settings_error=str(exc),
            )

    @app.post("/settings/clear-api-key")
    def clear_api_key_route() -> Response:
        return_to = request.form.get("return_to")
        try:
            clear_odds_api_key()
            return redirect_with_notice(
                return_to=return_to,
                settings_message="Stored Odds API key cleared from local app settings.",
            )
        except Exception as exc:  # noqa: BLE001
            return redirect_with_notice(
                return_to=return_to,
                settings_error=str(exc),
            )

    @app.post("/automation/configure")
    def configure_automation_route() -> str:
        context = base_context()
        try:
            enabled = request.form.get("automation_enabled") == "on"
            hour = int(request.form.get("automation_hour", context["automation_settings"].get("hour", 9)))
            minute = int(request.form.get("automation_minute", context["automation_settings"].get("minute", 0)))
            if hour < 0 or hour > 23:
                raise ValueError("Automation hour must be between 0 and 23.")
            if minute < 0 or minute > 59:
                raise ValueError("Automation minute must be between 0 and 59.")
            if enabled:
                install_launch_agent(hour=hour, minute=minute)
                context["automation_message"] = (
                    f"Daily line pulls are enabled for {hour:02d}:{minute:02d} local time."
                )
            else:
                remove_launch_agent()
                context["automation_message"] = "Daily line pulls are disabled."
            context["automation_settings"] = load_line_pull_automation_settings()
            context["automation_launch_agent_installed"] = launch_agent_installed()
            context["automation_next_run_at"] = next_automation_run_display(
                context["automation_settings"],
                installed=context["automation_launch_agent_installed"],
            )
        except Exception as exc:  # noqa: BLE001
            context["automation_error"] = str(exc)
        return render_automation(context)

    @app.post("/automation/run-now")
    def automation_run_now_route() -> str:
        context = base_context()
        try:
            requested_date = request.form.get("game_date", context["today"]).strip()
            result = run_daily_line_pull(game_date=pd.to_datetime(requested_date), force_refresh=True)
            context["automation_settings"] = load_line_pull_automation_settings()
            context["automation_run_log"] = load_automation_run_log()
            context["automation_launch_agent_installed"] = launch_agent_installed()
            context["automation_next_run_at"] = next_automation_run_display(
                context["automation_settings"],
                installed=context["automation_launch_agent_installed"],
            )
            if result.success:
                context["automation_message"] = result.message
            else:
                context["automation_error"] = result.message
        except Exception as exc:  # noqa: BLE001
            context["automation_error"] = str(exc)
        return render_automation(context)

    return app
