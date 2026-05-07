# AGENTS.md

## Purpose

This file is the repository context map for future agents. It explains what the repository does, why each subsystem exists, how the pieces connect, where state is stored, which scripts and routes are the operational entry points, and which implementation details matter enough that you should know them before changing code.

Read this before doing broad investigation. It is meant to reduce repeated codebase archaeology.

## Repository-Level Agent Rules

- Keep `README.md` updated whenever you change the codebase.
- Use the Playwright CLI skill for any webpage testing.
- If a user asks for a plan, write it to a markdown file in the active directory, named after the plan title.

## What This Repository Is

`k-machine` is a local MLB starting-pitcher strikeout prediction system.

The core product is:

- a cached multi-season Statcast corpus
- a starter-level feature table derived from pitch-level data
- a saved-spec model system with multiple model families
- a prediction runtime for single matchups and full daily slates
- lineup-aware prediction logic for confirmed, projected, and historical lineups
- a local odds database with live and historical strikeout prop support
- backtest, archive, and ATS leaderboard workflows
- a Flask UI and a packaged macOS app path
- a local macOS `launchd` automation path for daily line pulls

The design goal is not just "train a model once." The codebase is built to support an operational local forecasting workflow:

1. keep the corpus current
2. keep model artifacts current
3. run live-like predictions
4. compare to betting lines
5. archive every prediction
6. settle results later
7. evaluate specs by historical error and ATS behavior

## Current Checked-In Operational State

These values come from the checked-in artifacts, not from memory:

- `outputs/corpus_metadata.json` says the local corpus request span is `2023-01-01` through `2026-04-07`, with `2,388,675` raw pitch rows, `14,882` starter rows, and starter dates through `2026-04-06`.
- `feature_specs/active.json` defines the active spec as a `70`-feature `hist_gradient_boosting_poisson` spec with `all_available` training window and params `learning_rate=0.03`, `max_depth=3`, `max_iter=250`, `min_samples_leaf=10`, `l2_regularization=0.0`.
- `models/baseline_hgb.metadata.json` shows the currently saved active artifact has already been retrained through `2026-04-06`.
- `feature_specs/opening-day-hgb-tuned.json` is the main retained handedness-focused challenger.
- `feature_specs/h2o-automl-initial.json` is the retained H2O AutoML experiment.
- `feature_specs/weather-active-hgb.json` is the weather-enabled HistGB challenger that keeps the active hyperparameters fixed and adds scheduled game-time weather features.

Important nuance:

- `feature_specs/*.json` files describe spec definitions and may contain stale training metrics.
- `models/*.metadata.json` and `models/specs/*.metadata.json` describe the currently saved trained artifacts.
- `ensure_runtime_current(...)` can retrain artifacts without rewriting the spec JSON metrics.
- Do not assume the metrics in `feature_specs/active.json` are the exact metrics of the currently deployed active artifact. Check the model metadata file too.

## Top-Level Layout

| Path | What it is for |
| --- | --- |
| `src/k_machine/` | Main application package. Almost all business logic lives here. |
| `scripts/` | CLI/operator entry points for corpus builds, training, prediction, line pulls, imports, backtests, archive review, packaging, and research workflows. |
| `feature_specs/` | Saved spec definitions. `active.json` is the promoted runtime spec. |
| `models/` | Active trained artifacts. Named spec artifacts live under `models/specs/`. |
| `data/` | Local mutable data stores: raw Statcast cache, odds cache/history, lineups, prediction archive, and weather caches. |
| `outputs/` | Derived reports and build artifacts: starter table, corpus metadata, feature impact, validation reports, backtest/archive reports. |
| `docs/` | Historical plans, progress reports, and implementation checklists that explain why the repository evolved the way it did. |
| `tests/` | Unit tests around runtime sync, odds logic, leaderboard behavior, lineup projection, UI behavior, and schedule/team resolution. |

## High-Level Architecture

The main runtime chain looks like this:

1. `runtime/sync.py`
   - Ensures the starter corpus is current.
   - Retrains requested spec artifacts if they lag the latest starter table.
   - Returns loaded model bundles.
2. `predict/service.py`
   - Builds a single prediction through the shared feature path.
   - Resolves lineup context when required by the selected features.
   - Resolves weather context when required by the selected features.
   - Returns prediction output plus feature snapshot, lineup metadata, and weather metadata.
3. `odds/service.py`
   - Resolves saved or live line context.
   - Converts point forecasts into over/under probabilities, fair prices, EV, and ATS outcomes.
4. `archive/service.py`
   - Persists prediction rows for single-matchup and slate requests.
   - Settles archived rows later against actual results and saved selected lines.
5. `odds/leaderboard.py` and `backtest/service.py`
   - Grade specs historically and by market context.
6. `ui/app.py`
   - Orchestrates all of the above for the Flask UI.

The core principle is shared execution paths:

- Live UI predictions, CLI predictions, historical backtests, and archive settlement all try to reuse the same prediction and line-comparison primitives.
- Feature engineering is centralized so there is one baseline frame and one prediction-row builder, not multiple divergent versions.
- Saved specs are the unit of comparison. The repo compares named specs, not ad hoc parameter blobs.

## Module-By-Module Map

### `src/k_machine/app_paths.py`

Why it exists:

- The repository supports both developer execution from the repo root and packaged execution from a macOS app bundle.
- This module is the path boundary that prevents the rest of the codebase from hardcoding repo-relative writes.

Key responsibilities:

- Detect packaged runtime via `K_MACHINE_PACKAGED` or frozen executable state.
- Resolve the read-only bundle root vs writable user root.
- Bootstrap user-writable directories for packaged installs.
- Copy default bundled assets into user storage on first packaged launch.

Important paths:

- Dev runtime writes into the repo root.
- Packaged runtime writes into `~/Library/Application Support/K-Machine/` unless `K_MACHINE_HOME` overrides it.

### `src/k_machine/config.py`

Why it exists:

- Centralizes all important filesystem paths, feature lists, model catalogs, artifact conventions, team aliases, and UI-visible catalogs.

Important contents:

- filesystem paths like `STARTER_TABLE_PATH`, `CORPUS_METADATA_PATH`, `ODDS_*`, `LINEUP_CACHE_PATH`, `PREDICTION_ARCHIVE_PATH`
- canonical feature groups:
  - baseline features
  - weather features
  - lineup matchup features
  - pitcher-vs-opponent features
  - handedness track features
  - workload/leash features
- training window presets
- model catalog and hyperparameter catalog
- artifact mapping helpers:
  - `model_artifact_extension(...)`
  - `model_runtime_backend(...)`
  - `model_artifact_strategy(...)`
  - `model_artifact_paths(...)`

Why it matters:

- If you add a model family, feature group, or persistent file, this is one of the first places that likely needs an update.

### `src/k_machine/settings.py`

Why it exists:

- Stores mutable app settings outside source control, especially for the packaged app path.

What it stores:

- Odds API key
- line-pull automation settings
- automation run history

Key files:

- `settings/app_settings.json`
- `settings/automation_runs.json`

Important behavior:

- Environment variable fallback still exists for `ODDS_API_KEY`.
- Stored settings take precedence for local app usage.

### `src/k_machine/data/corpus.py`

Why it exists:

- This is the raw-data ingestion and starter-table builder.
- It turns pitch-level Statcast data into a reusable starter-level training table.

What it does:

- Pulls Statcast in month chunks via `pybaseball.statcast(...)`.
- Caches each month under `data/raw/statcast_monthly/`.
- Refreshes current-month and "contains yesterday" chunks so the corpus does not lag near month boundaries.
- Builds starter rows only for regular-season games.
- Aggregates pitch-level metrics, pitch mix, plate appearance summaries, recent form, workload stats, and inferred historical lineup matchup features.

Important implementation details:

- Current-month caching is intentionally partial-month aware. You will see files like `statcast_2026-04-01_2026-04-07.parquet`.
- There is also a legacy pilot raw file at `data/raw/statcast_2024-03-28_2024-09-30.parquet`; the canonical corpus now lives in `data/raw/statcast_monthly/`.
- Historical lineup-aware features are built directly from the Statcast corpus by inferring that day’s starting nine from plate appearances.

Main outputs:

- `outputs/starter_game_table.parquet`
- `outputs/corpus_metadata.json`

### `src/k_machine/data/io.py`

Why it exists:

- Small I/O helpers for loading starter tables and handling noisy parquet reads.

Important behavior:

- `read_parquet_quietly(...)` suppresses low-signal PyArrow stderr noise.
- `load_starter_table(...)` sorts and normalizes dates and is the standard way to load the starter corpus.

### `src/k_machine/features/baseline.py`

Why it exists:

- This is the canonical feature-engineering layer for model training and live prediction.

What it does:

- Builds the baseline training frame from starter rows.
- Computes recency-based sample weights.
- Resolves pitcher names against historical data.
- Applies pitcher/opponent/head-to-head/lineup/workload feature logic.
- Builds a single prediction feature row for live scoring.

Why it matters:

- If you add, remove, or reinterpret a feature, this is the core place to inspect.
- `predict/service.py` depends on this module to keep training and live prediction aligned.

### `src/k_machine/features/opponent.py`

Why it exists:

- Opponent feature generation became large enough to isolate from the rest of baseline features.

What it covers:

- opponent recent K metrics
- handedness splits
- home/away splits
- opponent whiff, CSW, first-pitch strike, and plate appearance windows

### `src/k_machine/models/training.py`

Why it exists:

- Owns model construction, weighted fitting, evaluation, walk-forward validation, and artifact metadata writing.

Supported model types:

- `hist_gradient_boosting_poisson`
- `extra_trees`
- `random_forest`
- `poisson_glm`
- `h2o_automl`

Important behavior:

- Time-based train/test split, not random split.
- Walk-forward validation uses `TimeSeriesSplit`.
- Recency weighting is applied to fitting.
- H2O models are treated as a backend-specific path but still fit into the same spec and artifact system.
- Training metrics include ATS metrics if historical lines are available for the holdout set.

Why it matters:

- This is the training/evaluation truth source for model metrics written into metadata.

### `src/k_machine/models/h2o_backend.py`

Why it exists:

- Encapsulates the H2O runtime so the rest of the app can treat H2O as "just another saved spec backend."

Important details:

- Uses MOJO artifacts, not joblib.
- Starts a local H2O cluster on demand.
- Uses leaderboard frames with `nfolds = 0` for time-safe evaluation.
- Intentionally excludes `XGBoost` and `DeepLearning`.
- Defaults to `GLM` and `GBM` unless overridden.
- Assumes local Java availability. Current hardcoded path targets Homebrew OpenJDK 17.

Risk area:

- Packaging and runtime portability around Java/H2O are more fragile than the scikit-learn path.

### `src/k_machine/models/optimization.py`

Why it exists:

- Houses broader search and feature-impact utilities that sit above baseline training.

Why it matters:

- `analysis/feature_impact.py` depends on this for the model-tuner feature impact report.
- Several research scripts use this layer indirectly.

### `src/k_machine/tuning/specs.py`

Why it exists:

- Saved specs are first-class objects in this repo. This module is the registry and lifecycle manager for them.

What it handles:

- default spec bootstrapping
- spec normalization and validation
- list/load/save/delete/rename/promote
- mapping spec names to artifact paths

Important conventions:

- `active` is special.
- The active spec’s artifact lives in top-level `models/`.
- Named spec artifacts live in `models/specs/`.
- Promotion copies the named spec artifact into the active artifact slot and rewrites the active spec definition.

Important nuance:

- Runtime retraining updates artifacts and artifact metadata.
- Spec JSON metrics are not guaranteed to be refreshed unless a save/promotion path rewrites the spec file.

### `src/k_machine/predict/service.py`

Why it exists:

- This is the single-matchup prediction runtime.

What it does:

- Loads trained model bundles from metadata-aware artifacts.
- Decides whether lineup context is required based on selected features.
- Decides whether weather context is required based on selected features.
- Resolves or builds lineup context.
- Resolves scheduled-game weather context for historical or future matchups.
- Builds the single prediction row through `build_prediction_feature_row(...)`.
- Scores with the selected backend.
- Attaches common-line probability summaries plus lineup/weather audit metadata.

Why it matters:

- If you want the prediction behavior that UI, CLI, backtest, and leaderboard expect, go through `predict_matchup(...)`.

### `src/k_machine/weather/service.py`

Why it exists:

- Weather is now a first-class optional feature group. This module owns schedule lookup, venue resolution, hourly weather fetches, and weather cache reuse.

What it does:

- Resolves MLB schedule rows by date range and matches them back to `game_pk`, teams, and scheduled UTC first pitch.
- Resolves venue coordinates, roof type, and timezone fallback from venue city/state/country metadata.
- Fetches hourly weather from Open-Meteo for historical games and future forecasts.
- Falls back to recent same-date climatology for future matchups when forecast hours are unavailable.
- Augments historical starter rows with weather feature columns for training/evaluation.
- Builds matchup-level `WeatherContext` payloads for live prediction responses.

Key stores:

- `data/weather/schedule_cache.json`
- `data/weather/venue_cache.json`
- `data/weather/hourly_weather_cache.json`

Why it matters:

- Any future work on park effects, weather ablations, or venue-aware prediction behavior should start here instead of bolting ad hoc weather requests onto `predict/service.py`.

### `src/k_machine/lineups/cache.py`

Why it exists:

- Stores matchup-level lineup snapshots in a local JSON cache that can be reused across flows.

Canonical store:

- `data/lineups/saved_lineups.json`

### `src/k_machine/lineups/service.py`

Why it exists:

- Lineup-aware prediction is a major feature of this repository. This module owns lineup resolution and pregame lineup-feature overrides.

What it can do:

- Use historical actual lineups for past games from cached Statcast.
- Attempt confirmed lineups for future games from MLB Stats API boxscores.
- Reuse cached projected/confirmed lineups.
- Build projected lineups from the most recent same-season game against the same pitcher handedness.
- Replace inactive hitters using current active-roster position matching.
- Recheck MLB Stats API one final time before projected-lineup prediction.

Key output:

- `LineupContext`, which is returned to prediction, slate, backtest, and archive flows.

Important implementation details:

- Switch hitters are normalized against the pitcher’s handedness.
- Official-vs-projected state is recorded explicitly.
- Replacement details are preserved for auditability.
- The code retries MLB Stats API lookups for schedule/boxscore/team/roster/player lookups.

Why it matters:

- This module is one of the biggest sources of operational complexity and one of the most important differentiators of the repo.

### `src/k_machine/odds/cache.py`

Why it exists:

- Persists local line data in three related stores.

Stores:

- `data/odds/pitcher_strikeout_lines.json`
  - mutable quote cache
- `data/odds/pitcher_strikeout_line_history.json`
  - permanent quote history
- `data/odds/selected_strikeout_lines.json`
  - permanent matchup-level selected lines used for grading

Important behavior:

- Historical and live quotes are normalized into a common shape.
- Selected lines are derived and stored so the system does not need to hit the provider again for the same matchup.
- Each selected-line row keeps the underlying saved bookmaker quotes, so shared grading/presentation code can switch between the all-book consensus line and one saved sportsbook line.

### `src/k_machine/odds/service.py`

Why it exists:

- Owns line lookup, provider fetch logic, normalization, live refresh, historical backfill, line comparison, and ATS metric helpers.

External dependency:

- The Odds API for live futures/current-day prop markets.

Important behavior:

- Pitcher names are normalized aggressively, including accented/unaccented variants and last-first reordering.
- Team names are normalized via aliases.
- Rate-limit handling includes bounded backoff.
- Matchups already represented in the selected-line store are skipped rather than re-queried.

Why it matters:

- This is the boundary between forecasting and market evaluation.

### `src/k_machine/odds/market.py`

Why it exists:

- Converts point forecasts into market-style probability outputs.

What it computes:

- Poisson over/under/push probabilities
- fair American prices
- expected value per unit
- market summary/calibration metrics

### `src/k_machine/odds/leaderboard.py`

Why it exists:

- Grades saved specs using the permanent line database and archived predictions.
- Also powers the `/model-details` single-target drilldown for saved specs and saved consensus groups.

Important behavior:

- Prefers archived predictions when they already exist.
- Leaderboard page loads backfill any settled saved-line gaps that are still missing an archived prediction, then persist those synthetic historical rows so later loads can reuse them.
- Leaderboard sync reuses the same historical backfill path, then continues with the explicit unsettled-result refresh flow.
- Historical leaderboard backfills must use the information available before first pitch, which means `cutoff_date = game_date - 1 day` and `matchup_date = game_date`.
- Reusable leaderboard archive rows include `projected`, `confirmed`, and `historical_actual` lineup statuses, plus `fallback` only when the saved row did not use lineup features.
- `h2o_automl` saved specs are intentionally excluded from the leaderboard grading stack because H2O runtime startup is too expensive for normal page loads.
- The UI auto-grades every trained saved spec on `/leaderboard` again. The page is kept manageable with collapsible line-database, consensus, and per-window result sections instead of hiding models from the default leaderboard.
- Normal leaderboard page loads use raw archive rows only as cached prediction inputs and do not resettle the archive; archive settlement remains part of the archive review and explicit leaderboard sync flows.
- Leaderboard grading can be filtered to `all books` or to one saved sportsbook at a time; when a single book is selected, settled matchup counts and ATS records are recomputed only from saved matchups that include that book.
- Supports saved consensus groups and selected consensus sets.
- Exposes the richer raw ATS record path used by the model-details page for pitcher-level ATS and strikeout-proximity rankings.
- Produces all-time, 30-day, 7-day, and 1-day style windows in the UI.

### `src/k_machine/odds/consensus_groups.py`

Why it exists:

- Stores user-defined groups of specs that can be treated as consensus portfolios in the leaderboard UI.

Store:

- `data/odds/saved_consensus_groups.json`

### `src/k_machine/slate/service.py`

Why it exists:

- The daily slate workflow is more than a loop over single predictions. This module owns schedule discovery, date fallback, probable starters, pitcher profile enrichment, warnings, and row assembly.

What it does:

- fetches slate games from MLB Stats API
- falls back to the next available slate up to a configurable search window
- resolves team codes even when the schedule feed omits abbreviations
- downloads Chadwick register data to map MLBAM IDs to Baseball Reference IDs
- scrapes Baseball Reference headshots
- fetches simple pitcher season stats from MLB Stats API
- serializes slate preview cards and projection rows
- optionally attaches line context for each starter

Important side effect:

- Caches Chadwick register under the pybaseball cache directory.

### `src/k_machine/backtest/service.py`

Why it exists:

- Replays historical starts through the shared live prediction path.

What it does:

- selects historical candidate starts
- runs `predict_matchup(...)` using `cutoff_date = game_date - 1 day`
- optionally attaches line context
- records per-row error, lineup metadata, bucket accuracy, EV context, and ATS fields
- builds grouped summaries by spec, pitcher, opponent, and date

Why it matters:

- Backtests are intended to be live-like replays, not separate evaluation code.

### `src/k_machine/archive/service.py`

Why it exists:

- Persists real prediction requests and later settles them against actual results and saved lines.

What it stores per row:

- request metadata
- matchup inputs
- selected spec/model
- predicted strikeouts
- feature snapshot
- lineup context summary
- line context summary
- settlement state
- realized error
- ATS and recommended-bet outcomes

Why it matters:

- This is the repo’s long-lived operational memory.
- The archive is the basis for archive review and leaderboard behavior.

Canonical store:

- `data/predictions/prediction_archive.json`

### `src/k_machine/archive/reporting.py`, `src/k_machine/backtest/reporting.py`, `src/k_machine/slate/reporting.py`

Why they exist:

- They create saved JSON/CSV report bundles from UI and CLI workflows.

### `src/k_machine/analysis/feature_impact.py`

Why it exists:

- Powers the "feature impact" refresh action in the Model Tuner.

Outputs:

- `outputs/extensive_feature_impact_report.json`
- `outputs/extensive_feature_impact_report.csv`

### `src/k_machine/automation/line_pull.py`

Why it exists:

- Implements the daily automated line pull task as a normal Python service, not as UI-only behavior.

What it does:

- defaults to today’s slate
- checks whether live line pulling is possible
- refreshes line data for today’s matchups
- records automation outcomes in settings storage

### `src/k_machine/automation/scheduler.py`

Why it exists:

- Installs/removes a local macOS `launchd` job for daily line pulls.

Important behavior:

- Uses `launchctl bootstrap/bootout`.
- In packaged mode, invokes the frozen executable directly.
- In dev mode, invokes `scripts/run_packaged_task.py --automation-run-lines`.

### `src/k_machine/ui/app.py`

Why it exists:

- This is the Flask orchestration layer and by far the largest single file in the repo.

Why it is large:

- It handles page rendering, form parsing, flash state, settings state, saved-spec operations, export actions, archive persistence, leaderboard session state, and automation configuration.
- Leaderboard and Today bookmaker-filter session state also live here, while the actual line filtering stays down in `odds/service.py`.
- It also owns the Today-page runner and the model-details dropdown drilldown route.

Important design note:

- It is not where the core modeling logic lives.
- Most heavy lifting is delegated to services in `predict`, `slate`, `odds`, `archive`, `backtest`, `automation`, and `tuning`.

What it owns directly:

- app boot and `AppState`
- route handlers
- template context assembly
- spec-manager form handling
- settings and automation form handling

### `src/k_machine/ui/templates/`

Pages implemented:

- `index.html`
  - Workbench for single-matchup predictions.
- `slate.html`
  - Daily slate preview and full-slate projection workflow.
- `today.html`
  - Current-day exact slate board with cached strikeout-line cards plus a bookmaker selector and a runner for one trained spec or one saved consensus group that allows partial line coverage and only retries a live pull when the day has zero saved lines.
- `model_details.html`
  - Single-target saved-model or saved-consensus drilldown page that reuses leaderboard-style windows and adds pitcher-level ATS and strikeout-proximity rankings.
- `tuner.html`
  - Model tuner and saved-spec manager.
- `automation.html`
  - Odds API key management and local daily line-pull automation controls.
- `leaderboard.html`
  - ATS leaderboard and consensus groups, including the saved-bookmaker selector that can switch grading from the all-book consensus line to one sportsbook line.
- `backtests.html`
  - Historical replay workflow.
- `archive.html`
  - Prediction archive review.
- `base.html`
  - App shell and shared settings modal.

### `src/k_machine/ui/static/`

Why it exists:

- Contains the JS and CSS for the Flask frontend.

Notable files:

- `styles.css`
  - Global app styling.
- `nav.js`
  - Navigation behavior.
- `scroll-restore.js`
  - Preserve scroll position across form-driven page reloads.
- `slate.js`
  - Slate page behavior.
- `model-tuner.js`
  - Model Tuner interactions.
- `sync-banner.js`
  - Runtime sync/UI status behavior.

### `src/k_machine/app_entry.py`

Why it exists:

- This is the packaged-app entry point.

What it does:

- prepares writable storage
- optionally runs the automation line-pull task without opening the UI
- starts the Flask app
- optionally opens the browser automatically

## Persistent State Map

These locations are the durable local state of the app:

### Corpus and feature data

- `data/raw/statcast_monthly/*.parquet`
  - monthly or partial-month Statcast cache
- `outputs/starter_game_table.parquet`
  - starter-level training table
- `outputs/corpus_metadata.json`
  - summary metadata about the latest saved corpus

### Model/spec registry

- `feature_specs/active.json`
  - promoted runtime spec definition
- `feature_specs/*.json`
  - saved challenger or experiment specs
  - includes `weather-active-hgb.json` for the first weather-enabled HistGB experiment
- `models/*.joblib` and `models/*.metadata.json`
  - active artifacts
- `models/specs/*`
  - named saved-spec artifacts

### Odds data

- `data/odds/pitcher_strikeout_lines.json`
  - mutable quote cache
- `data/odds/pitcher_strikeout_line_history.json`
  - permanent quote history
- `data/odds/selected_strikeout_lines.json`
  - canonical saved matchup-level selected lines
- `data/odds/saved_consensus_groups.json`
  - saved consensus portfolios

### Lineup data

- `data/lineups/saved_lineups.json`
  - matchup-level saved lineups, including projected and confirmed snapshots

### Prediction archive

- `data/predictions/prediction_archive.json`
  - archived prediction rows, settlement state, and line context snapshots

### Weather caches

- `data/weather/schedule_cache.json`
  - date-keyed cached MLB schedule payloads for weather matching
- `data/weather/venue_cache.json`
  - cached venue coordinates, inferred timezone, and roof metadata
- `data/weather/hourly_weather_cache.json`
  - venue-hour keyed Open-Meteo weather payload cache

### Settings and automation state

- `settings/app_settings.json`
  - Odds API key and automation settings
- `settings/automation_runs.json`
  - recent automation run log

### Reports

- `outputs/*.json`, `outputs/*.csv`
  - experiment outputs, feature impact outputs, validation reports
- `outputs/backtests/`
  - backtest report bundles when generated
- `outputs/prediction_reviews/`
  - archive review report bundles when generated
- `outputs/slate_reports/`
  - saved slate report bundles when generated

## Current UI Routes

Primary GET pages:

- `/`
- `/today`
- `/model-details`
- `/slate`
- `/model-tuner`
- `/automation`
- `/leaderboard`
- `/backtests`
- `/archive`

Primary POST actions:

- `/predict`
- `/today`
- `/slate`
- `/slate/export/json`
- `/slate/export/csv`
- `/slate/save-report`
- `/backtests`
- `/backtests/save-report`
- `/archive`
- `/archive/save-report`
- `/model-tuner/train`
- `/model-tuner/save`
- `/model-tuner/load`
- `/model-tuner/import`
- `/model-tuner/rename`
- `/model-tuner/delete`
- `/model-tuner/compare`
- `/model-tuner/promote`
- `/model-tuner/refresh-feature-impact`
- `/leaderboard/consensus/select`
- `/leaderboard/consensus/save`
- `/leaderboard/consensus/delete`
- `/leaderboard/sync`
- `/settings/save-api-key`
- `/settings/clear-api-key`
- `/automation/configure`
- `/automation/run-now`

## Script Reference

### Core operator scripts

- `scripts/build_training_corpus.py`
  - rebuild the cached starter corpus from Statcast
- `scripts/train_model.py`
  - train the baseline artifact directly from the starter table
- `scripts/predict_start.py`
  - CLI for single-matchup or slate prediction
- `scripts/run_ui.py`
  - run the Flask app locally
- `scripts/pull_strikeout_lines.py`
  - live or historical line ingestion
- `scripts/import_lineups.py`
  - import projected/confirmed lineups into local cache
- `scripts/import_historical_lines.py`
  - import historical lines into the permanent line database
- `scripts/run_backtest.py`
  - run live-like historical replays
- `scripts/review_prediction_archive.py`
  - settle and review archived predictions

### Research and evaluation scripts

- `scripts/compare_models.py`
  - compare saved specs/models
- `scripts/evaluate_recency_decay_models.py`
  - clone the active-spec configuration into decay-only challengers, train them locally, and grade them with leaderboard-style ATS logic on a season-filtered selected-line set
- `scripts/tune_strikeout_models.py`
  - broader model search workflow
- `scripts/evaluate_lineup_modes.py`
  - compare lineup-backed vs fallback prediction behavior
- `scripts/search_opponent_feature_candidates.py`
  - search candidate opponent feature packages
- `scripts/validate_opponent_features.py`
  - validate opponent feature track
- `scripts/validate_pitcher_vs_opponent_features.py`
  - validate pitcher-vs-opponent feature package
- `scripts/validate_handedness_feature_track.py`
  - validate handedness-focused feature package
- `scripts/validate_workload_leash_features.py`
  - validate workload/leash feature package
- `scripts/strikeout_feature_analysis.py`
  - earlier exploratory feature analysis script

### Packaging scripts

- `scripts/run_packaged_app.py`
  - packaged app bootstrap wrapper into `app_entry.py`
- `scripts/run_packaged_task.py`
  - packaged task bootstrap wrapper into `app_entry.py`
- `scripts/build_macos_release.py`
  - build PyInstaller app bundle and optional DMG

## Packaged-App Design

Why it exists:

- The repo is not only a developer Flask app. It also supports a local macOS app distribution path.

How it works:

- `app_entry.py` is the real runtime entry point.
- `app_paths.py` decides whether to use repo-root writes or Application Support writes.
- `build_macos_release.py` bundles:
  - templates
  - static assets
  - feature specs
  - model artifacts
  - raw data
  - starter table
  - corpus metadata
  - feature-impact reports
- The packaged app can also run the automation task via `--automation-run-lines`.

Important constraint:

- Secrets must not be baked into the bundle.
- The Odds API key is expected to live in app-managed settings, with env var fallback in dev.

## Tests

The test suite is narrow but targeted. Current test files cover:

- `tests/test_ui_app.py`
  - leaderboard/UI runtime-refresh behavior, session-driven consensus handling, the Today-page lined-slate execution flow, and the model-details target-selection route
- `tests/test_automation_line_pull.py`
  - daily line pull default behavior
- `tests/test_consensus_groups.py`
  - save/delete/duplicate-name handling for consensus groups
- `tests/test_leaderboard.py`
  - archived-vs-recomputed leaderboard grading behavior plus single-target model-detail and consensus-detail drilldowns
- `tests/test_lineup_service.py`
  - projected lineup generation, partial-month cache resolution, same-hand game logic, replacement logic
- `tests/test_odds_service.py`
  - name normalization, accented-name matching, future-date line refresh behavior, optional cached-only slate line lookup, and line comparison semantics
- `tests/test_runtime_sync.py`
  - current-month corpus refresh logic and artifact fallback behavior
- `tests/test_schedule_team_resolution.py`
  - schedule/team-code fallback using team IDs and full names

Testing style:

- `unittest` with patch-heavy service isolation
- focused regression tests around subtle workflow behavior

## Historical Docs And Why They Matter

- `docs/mlb_pitcher_strikeout_model_plan.md`
  - original architecture and modeling plan
- `docs/implementation_progress.md`
  - narrative of what was completed over time
- `docs/ordered_implementation_checklist.md`
  - prioritized backlog and many implemented follow-ups with rationale
- `docs/first_release_dmg_plan.md`
  - explains why packaged-runtime path abstraction, settings persistence, and launch-agent automation exist

These docs are not dead weight. They explain several current design choices that otherwise look arbitrary.

## Practical Work Rules For Future Agents

### 1. Prefer shared service paths over ad hoc logic

- For corpus freshness, use `ensure_runtime_current(...)`.
- For prediction, use `predict_matchup(...)`.
- For lineup-aware predictions, use `build_matchup_lineup_context(...)`.
- For line comparison, use `build_matchup_line_context(...)` or slate equivalents.
- For archive persistence, use `build_*_prediction_archive_rows(...)` plus `persist_prediction_archive_rows(...)`.

Do not build parallel logic unless you are intentionally replacing the shared path.

### 2. Respect the spec/artifact split

- `feature_specs/*.json` are not the whole truth of runtime state.
- Artifact metadata may be newer than spec metrics.
- Promotion and training flows use different persistence paths.
- `decay_constant_days` is part of the artifact identity for runtime refresh purposes. If two specs differ only by decay, they still need separate trained artifacts.
- `prior_season_discount` is also part of the artifact identity. Early-season experiments can keep the same
  decay schedule while penalizing previous-season rows more heavily.

### 3. Respect the permanent selected-line policy

- `selected_strikeout_lines.json` is meant to stop repeat provider pulls for the same matchup.
- The Today and Leaderboard bookmaker selector must reuse the saved per-book quotes inside those selected-line rows rather than triggering new provider pulls just to change books.
- Do not add code that casually bypasses this and re-hits the provider for already-saved matchups.

### 4. Respect packaged-mode path boundaries

- Never hardcode repo-relative writes for logic that should also work from the packaged app.
- Check `app_paths.py` before introducing new persistent files.

### 5. Keep settings and secrets out of source-controlled artifacts

- Odds API key belongs in app settings or environment variables, not in specs, docs, or committed files.

### 6. Be careful when interpreting "latest model"

- The active spec definition and active artifact can drift.
- Check both:
  - `feature_specs/active.json`
  - `models/baseline_hgb.metadata.json`

### 7. Network dependencies are real runtime dependencies

- MLB Stats API is used for schedules, boxscores, rosters, player handedness, and season stats.
- The Odds API is used for live lines.
- Baseball Reference is scraped for headshots.
- Chadwick register is pulled from GitHub for MLBAM-to-BRef mapping.

If a feature depends on network data, document fallback behavior and failure handling.

## Common Task Entry Points

Typical commands:

- rebuild corpus:
  - `python scripts/build_training_corpus.py --start-date 2023-01-01 --end-date 2026-04-07`
- run local UI:
  - `python scripts/run_ui.py --port 5001`
- train baseline artifact:
  - `python scripts/train_model.py --model-type hist_gradient_boosting_poisson`
- run a decay-only ATS sweep from the active spec:
  - `python scripts/evaluate_recency_decay_models.py --overwrite-specs`
- run a cross-season weighting sweep from the active spec:
  - `python scripts/evaluate_recency_decay_models.py --fit-only --name-prefix active-cross-season --decay-days 105 --decay-days 120 --prior-season-discount 0.05 --prior-season-discount 0.1 --prior-season-discount 0.25 --prior-season-discount 0.5 --overwrite-specs`
- run single matchup prediction:
  - `python scripts/predict_start.py --pitcher "Max Fried" --team SF --cutoff-date 2026-04-07`
- run slate prediction:
  - `python scripts/predict_start.py --today`
- pull lines:
  - `python scripts/pull_strikeout_lines.py --date 2026-04-07`
- backtest:
  - `python scripts/run_backtest.py --date-from 2025-09-01 --date-to 2025-09-28 --spec active`
- review archive:
  - `python scripts/review_prediction_archive.py`

## Bottom Line

This repository is a local forecasting workbench with a deliberately shared runtime across:

- corpus refresh
- trained artifact refresh
- live prediction
- slate projection
- odds comparison
- archive capture
- archive settlement
- ATS leaderboard grading
- historical backtesting
- packaged macOS app execution
- local scheduled automation

If you need to change behavior, first identify which shared path owns that behavior. Most bugs in this repository will come from bypassing an existing shared path, misunderstanding where persistent state actually lives, or assuming a spec file and a trained artifact mean the same thing.
