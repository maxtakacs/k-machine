# K-Machine

Local MLB starting pitcher strikeout prediction system built around `pybaseball`, local tabular ML models, and a Flask UI.

Repository-wide architecture and workflow context for future agents now lives in [AGENTS.md](/Users/maxxe/VSCode/Projects/k-machine/AGENTS.md).

The current UI uses a darker graphite, futuristic-minimal frontend with a full app-wide redesign across
the workbench, slate board, model tuner, archive, backtests, and ATS leaderboard.

Local runtime data, generated screenshots, Playwright session files, and most model-output artifacts are
kept out of Git through the repository ignore rules so the workspace stays pushable without deleting local caches.

## What The Project Does

This codebase builds a local machine learning workflow for predicting how many strikeouts an MLB starting pitcher will record against a selected opponent.

It currently supports:

- building and caching a multi-season Statcast corpus locally
- deriving a starter-level training table from pitch-level data
- training multiple scikit-learn regression models for strikeout prediction
- running optional H2O AutoML experiments against the same engineered feature table with retained saved specs
- attaching game-time weather context from MLB schedule/venue metadata plus Open-Meteo historical and forecast data
- predicting single matchups from the CLI and from a local web UI
- projecting an entire MLB daily slate from probable starters
- auto-resolving today's slate or the next eligible regular-season/postseason slate up to 30 days ahead
- comparing multiple saved specs side by side
- tuning saved model specs, feature sets, and hyperparameters from the UI
- replaying saved specs over arbitrary historical windows through a dedicated backtest workflow
- archiving live prediction rows and reviewing settled accuracy over time
- running broader feature-subset and hyperparameter searches from the CLI
- using confirmed or saved lineups automatically for any spec when lineup data exists
- distinguishing official lineups from projected lineups in prediction output and saved results
- rechecking MLB Stats API one final time for an official lineup before any projected-lineup prediction runs
- retrying mandatory MLB Stats API lineup lookups before treating a schedule, boxscore, roster, or team lookup as unavailable
- generating projected lineups from the most recent same-season regular-season game against the same pitcher handedness when no official lineup is posted yet
- replacing inactive hitters in generated projected lineups from the current active roster using the same position first, then similar positions, before falling back to no lineup projection
- comparing projections to strikeout betting lines
- showing the displayed line-clear percentage in the direction of the model call rather than always as over probability
- attempting live line pulls for any future slate date when compare-to-line is enabled, not just the next day
- retrying The Odds API requests with bounded backoff when HTTP 429 rate limits occur so missed lines can still be fetched
- refreshing the current-month Statcast cache instead of treating it as immutable, so newly finished games can settle without waiting for the next month
- automatically refreshing the chunk that contains yesterday during corpus rebuilds, including month rollovers, so end-of-month games do not stay stuck behind a stale partial cache
- converting point forecasts into Poisson-based line-clear probabilities, fair prices, and EV summaries
- caching live betting lines locally for reuse
- skipping repeat provider pulls for exact matchup keys when local quotes already exist (including accented/unaccented pitcher-name variants)
- normalizing sportsbook pitcher-name formats against local starter-table names so live line matches work on future slates
- stripping diacritics during pitcher-name normalization (for example `Sánchez` vs `Sanchez`) so line pulls and saves do not miss accented names
- using the same normalized matching for cached selected-line lookups so accented names still resolve to displayed slate lines
- defaulting automated daily line pulls to today's slate, while keeping explicit future-date line requests available
- computing ATS-style model evaluation metrics when historical lines exist in the local cache

## Current Implemented Feature Set

### Data and corpus pipeline

- Monthly Statcast pulls are cached under `data/raw/statcast_monthly/`.
- Current-month Statcast cache lookups now accept rolling partial-month files such as `statcast_2026-03-01_2026-03-30.parquet`, so projected and historical lineup lookups keep working before the calendar month closes.
- The training corpus currently starts at `2023-01-01`.
- Training is filtered to regular-season games only.
- The current saved corpus metadata is in [outputs/corpus_metadata.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/corpus_metadata.json).

Current saved corpus state:

- raw pitch rows: `2,388,675`
- starter rows: `14,882`
- starter date range: `2023-03-30` through `2026-04-06`

### Feature engineering

The baseline feature pipeline currently includes:

- game context
  - home/away
  - month
  - game-time weather: temperature, apparent temperature, humidity, precipitation probability, wind speed, wind gusts, and roof/dome flag
  - days rest
  - pitcher start number
  - previous start strikeouts
- pitcher recent form
  - strikeouts over last 3 and last 5 starts
  - planned additions: strikeouts per inning and innings pitched per start
  - strikeout rate
  - K-BB rate
  - pitches
  - plate appearances
- pitcher skill and pitch-quality signals
  - whiff rate
  - CSW
  - zone rate
  - first-pitch strike rate
  - average velocity
  - average spin rate
  - pitch mix
  - current lineup-context proxy: recent lefty batter share faced
- opponent recent strikeout tendencies
  - overall recent K totals and K rate
  - handedness-specific recent K totals and K rate
  - planned expansion: home/away split K-rate views
  - recent whiff, CSW, first-pitch strike rate, and plate appearances
- handedness-focused matchup expansion on the roadmap
  - pitcher vs RHH/LHH strikeout splits
  - lineup handedness percentages and handedness-specific lineup K tendency
  - joint validation of opponent home/away splits, opponent RHP/LHP splits, and lineup composition
- pitcher vs opponent history
  - starts against that team over the last 365 and 730 days
  - average Ks and K rate against that team
  - most recent strikeout total vs that team
  - days since last facing that team
- lineup-aware batter vs pitcher history for historical training rows
  - count of hitters in that day's starting lineup with prior history vs the pitcher
  - total prior plate appearances and strikeouts vs that lineup over the last 365 and 730 days
  - aggregate and hitter-level average lineup K rates vs that pitcher over the last 365 and 730 days

Important note:

- lineup-aware features are available in the historical corpus and feature catalog now
- pregame predictions can now use official or projected lineups, and historical predictions can infer actual lineups from cached Statcast
- all saved specs now use lineup context automatically when it exists
- lineup resolution now retries mandatory MLB Stats API schedule, boxscore, team, roster, and player-side lookups before treating a request as failed
- when no official lineup is available, the system can build a projected lineup from the most recent completed regular-season game in the same season against the same pitcher handedness
- generated projected lineups replace inactive hitters from the current active roster by exact position first, then by similar positions such as corner-to-center outfield or second-base-to-shortstop

### Weather context

- historical training rows and historical matchup evaluation now attach scheduled first-pitch weather by joining MLB schedule/venue metadata to Open-Meteo hourly history
- future matchup predictions can request forecast weather for the scheduled first-pitch hour
- if a future forecast hour is unavailable, prediction falls back to a same-date recent climatology proxy rather than dropping the weather fields entirely
- weather caches live under `data/weather/`:
  - `schedule_cache.json`
  - `venue_cache.json`
  - `hourly_weather_cache.json`
- the first saved weather challenger is [feature_specs/weather-active-hgb.json](/Users/maxxe/VSCode/Projects/k-machine/feature_specs/weather-active-hgb.json), which keeps the active HistGB hyperparameters fixed and adds the weather feature group for side-by-side evaluation
- prediction falls back to the missing-safe non-lineup path automatically when no prior same-hand game exists or the required lineup lookups still fail after retries
- projected lineups always trigger one last official MLB Stats API confirmation attempt before the prediction is scored
- manual lineup imports are supported through `scripts/import_lineups.py`, and confirmed upcoming lineups can be harvested from MLB Stats API boxscores when available
- live schedule parsing now falls back to MLB team IDs and full team names when the schedule feed omits team abbreviations, so slate loading and official-lineup lookups still resolve the correct clubs

The current active model spec is in [feature_specs/active.json](/Users/maxxe/VSCode/Projects/k-machine/feature_specs/active.json).

### Models

The project currently supports these model families inside saved specs:

- `hist_gradient_boosting_poisson`
- `extra_trees`
- `random_forest`
- `poisson_glm`
- `h2o_automl`

Optional H2O experiment track:

- `H2O AutoML` now exists as an optional local experiment backend alongside the scikit-learn families
- the H2O path reuses the existing engineered starter table and saved-spec registry instead of duplicating feature logic
- local H2O runs use time-safe external leaderboard frames with `nfolds = 0` plus the existing experiment-system holdout and walk-forward reporting
- recency weights are passed through an H2O observation-weight column after normalization so the relative weighting matches the current training philosophy without collapsing the effective row count
- the current stable phase-1 default algorithm set is `GLM, GBM`; `XGBoost` and `DeepLearning` remain disabled
- H2O artifacts are persisted as MOJO files and reloaded through the normal `load_model_bundle(...)` and `predict_matchup(...)` path, so CLI/UI scoring works for retained H2O specs
- local H2O runs require the `h2o` Python package plus a local Java runtime; this repo currently uses `openjdk@17`
- promotion remains stricter than retention: an H2O spec can be kept as a saved experiment even when it trails MAE, but it should not replace the active HistGB default until it clears walk-forward, backtest, and ATS review

The active spec writes to the top-level `models/` directory, and named saved spec artifacts live in `models/specs/`.

Saved spec definitions also now carry generic `runtime_backend` and `artifact_strategy` fields so future
non-sklearn experiment tracks can plug into the same leaderboard and promotion flow without rewriting the
spec format first.

Saved-spec artifact freshness now treats `decay_constant_days` as part of the training identity. A decay-only
challenger must retrain and persist its own artifact instead of reusing another spec's identical
feature/hyperparameter bundle.

Saved specs can also carry `prior_season_discount`, which multiplies training weights for rows from earlier
seasons. This is intended for early-season experiments where the previous year's starts may still fall inside
the recency windows but should count less than same-season starts.

Current retained H2O experiment:

- saved spec: [feature_specs/h2o-automl-initial.json](/Users/maxxe/VSCode/Projects/k-machine/feature_specs/h2o-automl-initial.json)
- artifact: [models/specs/h2o-automl-initial.mojo.zip](/Users/maxxe/VSCode/Projects/k-machine/models/specs/h2o-automl-initial.mojo.zip)
- report: [outputs/h2o_automl_step6a.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/h2o_automl_step6a.json)
- configuration: `last_2_months`, `78` features at training time, `max_models = 1`, `max_runtime_secs = 120`, `include_algos = GBM`
- current metrics: holdout `MAE 1.9588 / RMSE 2.4347 / R² 0.0923`, walk-forward `MAE 1.8661 / RMSE 2.3437 / R² 0.0974`
- status: retained for future ATS review, not promoted over the active HistGB default

The current default saved model is [baseline_hgb.metadata.json](/Users/maxxe/VSCode/Projects/k-machine/models/baseline_hgb.metadata.json), which is a tuned `HistGradientBoostingRegressor` with Poisson loss.

Phase 2 step 8 demoted the pitcher-vs-opponent package from the active default after the larger-corpus ablation showed that the model scores better without those matchup-history features.

Phase 2 step 8A added a separate handedness-focused validation track. The best overall candidate in that sweep is the saved
86-feature HistGB spec [feature_specs/opening-day-hgb-tuned.json](/Users/maxxe/VSCode/Projects/k-machine/feature_specs/opening-day-hgb-tuned.json),
which improved the main holdout to `MAE 1.7920 / RMSE 2.2659 / R² 0.1631` and the walk-forward summary to
`MAE 1.8108 / RMSE 2.2646 / R² 0.1712`, but it was not promoted because a live-like
`2025-09-01` through `2025-09-28` backtest regressed materially against the active spec (`MAE 2.0023` vs `1.7478`).

Phase 2 step 13 now also has an explicit workload/leash feature track. The 79-feature full package and both narrower
variants all regressed against the active 70-feature default on the main holdout, so those features remain available
in the catalog and prediction path but are not part of the promoted default. The saved validation report shows only
tiny positive permutation importance for the best workload signals (`pitcher_innings_pitched_last_5`,
`pitcher_pitches_per_batter_last_5`, and `pitcher_expected_outs_last_5`) and no overall MAE gain.

Current saved default metrics:

- Holdout MAE: `1.8076`
- Holdout RMSE: `2.2842`
- Holdout R²: `0.1495`
- Walk-forward MAE: `1.8203`
- Walk-forward RMSE: `2.2790`
- Walk-forward R²: `0.1606`
- Walk-forward splits: `4`
- train rows: `11,644`
- test rows: `2,934`

The saved active/default artifact is now evaluated on the holdout slice for reporting, then refit on all
eligible rows through the cutoff date before being written to disk for live prediction.

Current default hyperparameters:

- learning_rate: `0.03`
- max_depth: `3`
- max_iter: `250`
- min_samples_leaf: `10`
- l2_regularization: `0.0`

### Recency-decay ATS sweeps

The repo now includes [scripts/evaluate_recency_decay_models.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/evaluate_recency_decay_models.py)
for "same model, different recency weighting" experiments.

- it clones a base spec, by default [feature_specs/active.json](/Users/maxxe/VSCode/Projects/k-machine/feature_specs/active.json),
  into decay-only saved-spec challengers such as `active-recency-60d`
- it keeps features, model family, hyperparameters, and training window fixed while changing only
  `decay_constant_days`
- it can also sweep `prior_season_discount` to penalize earlier-season rows more aggressively than the default
  `1.0` multiplier
- it trains and saves those challenger artifacts locally, then grades them with the same leaderboard ATS path
  against a season-filtered slice of the selected-line database
- it writes a JSON report under `outputs/recency_decay_reports/`
- by default it tests `60d`, `75d`, `105d`, and `120d` against the current local active baseline
- the script defaults `walk_forward_splits` to `0` so the sweep stays focused on artifact creation plus
  leaderboard-style ATS comparison instead of expensive cross-validation
- the script also supports `--fit-only` so larger ATS-only sweeps can skip holdout/walk-forward evaluation and
  fit the final weighted artifact directly on the full local starter table

### UI

The local Flask app currently includes:

- a workbench page for single-matchup prediction
- a dedicated `Today` page that locks onto the current day's exact slate, shows each probable starter's saved strikeout line inside the matchup card, prefers already-pulled saved lines, and only retries a live pull when the entire day still has zero saved lines
- a dedicated daily slate page separate from the workbench
- automatic slate preview loading when the slate page opens, so probable pitching matchups appear before projections run
- day-by-day slate browsing with previous/next arrows that can stay on an exact no-games date
- a slate layout that shows today's matchup browser first and keeps it separate from the custom prediction controls
- a top-level matchup action that runs the active spec on the currently viewed matchup slate
- a custom slate prediction section with a styled calendar date picker, saved-spec selection, and optional line comparison
- per-book strikeout-line breakdowns in the single-matchup and slate prediction UI so consensus numbers can be traced back to individual books
- warning badges for TBD starters, doubleheaders, source notes, and unstable schedule states on both slate preview cards and projection rows
- lineup status messaging that clearly shows whether each prediction used an official, projected, historical, or fallback lineup context
- slate projection rows now show only the concise lineup status label in the UI, for example `Lineup confirmed`
- click-to-sort model columns in the slate projection table by absolute projection-vs-line discrepancy (largest edge first, regardless of over/under sign)
- slate compare-to-line rows now surface the explicit unavailable-market message when the live feed has no prop for a pitcher, instead of only showing a bare `No line`
- slate export controls for CSV and JSON plus one-click local report saves
- source freshness metadata showing when the schedule/probable-starter feed was last refreshed
- timed status popups that begin fading after 10 seconds and auto-dismiss after 15 seconds across the UI
- Baseball Reference pitcher headshots plus ERA, K/9, and WHIP in the slate matchup preview
- team abbreviations rendered in their primary team colors across the slate preview and projection table
- automatic fallback from the requested slate date to the next eligible regular-season or postseason slate
- a clear "No upcoming games" state when nothing eligible exists within the next 30 days
- a dedicated model tuner page
- a dedicated model-details page that lets one saved model or saved consensus be inspected at a time through leaderboard-style windows plus pitcher-level ATS and strikeout-proximity rankings
- a dedicated archive page for filtered prediction review and saved review bundles
- a dedicated backtests page for historical replay, grouped summaries, and local report saves
- spec-based prediction selection on workbench and slate pages
- Today-page execution can target one trained saved spec or one saved consensus group, allows partial line coverage, and leaves unmatched pitchers annotated instead of retrying once the day already has some saved lines
- Today and leaderboard line comparisons can be switched between the saved all-book consensus line and one saved sportsbook at a time
- optional betting-line comparison on single-matchup and slate predictions
- a dedicated ATS leaderboard page for saved specs with a responsive card layout
- a dedicated model-details page with a single-target dropdown for saved models and saved consensus groups
  - it reuses the leaderboard-style window summaries for the selected target instead of forcing cross-page filtering
  - saved models keep their per-book ATS breakdowns inside the detail view
  - saved consensus detail windows show both threshold summaries and edge-range buckets, with consensus edge ranges driven by the average line difference across the selected models
  - pitcher drilldowns include most-accurate and least-accurate ATS leaderboards plus separate most-accurate and least-accurate strikeout-proximity leaderboards
- per-model leaderboard card expansions showing ATS performance against each stored bookmaker quote directly
  - a custom consensus pane that updates immediately when saved-spec selections change and shows ATS results only for matchups where every selected model agreed on the same non-push side of the saved line
  - named saved consensus groupings with a saved-consensuses menu that ranks every grouping in leaderboard-style windows and supports one-click deletion
  - saved consensus cards now include threshold records for shared edges of `0.1+`, `0.5+`, `1+`, `2+`, and `4+`
  - leaderboard consensus selections now persist in session-backed page state instead of appearing in the URL as query parameters
  - leaderboard navigation now grades only already-trained spec artifacts instead of trying to retrain every saved spec during page load
  - leaderboard page loads now auto-grade every trained saved spec artifact again, while still avoiding archive resettlement on normal renders
  - the line database, consensus pane, and saved-spec result windows are collapsible so the page stays navigable as the saved-model list grows
  - leaderboard page loads no longer resettle the full prediction archive before grading; archive rows are now used only as cached prediction inputs, while result settlement remains an explicit archive and sync workflow
  - leaderboard loads now prefer settled archive predictions for grading only when that archived prediction used a projected or confirmed lineup
  - leaderboard renders now backfill any settled saved-line gaps that are still missing an archived prediction, then persist those historical projections so future loads can reuse them
  - those historical leaderboard backfills use `cutoff_date = game_date - 1 day` plus the actual lineup faced on the game date, so the synthetic projection matches what the model hypothetically would have known before first pitch
  - leaderboard/archive reuse now treats `historical_actual` lineup rows as valid cached backfills, so those projections are not regenerated on every page load
  - the retained H2O AutoML experiment is no longer part of the leaderboard grading stack because loading it requires a full H2O runtime spin-up and materially slows page opens for little day-to-day value
  - leaderboard page opens now use the current in-memory runtime snapshot instead of forcing a full runtime refresh on every visit
  - the leaderboard line-database panel now includes a `Sync Unsettled Results` action that reruns settlement checks for every pending saved matchup and reports how many new results were found
  - leaderboard sync still reuses the same historical backfill path while also checking unsettled results
  - leaderboard sync now forces a fresh corpus rebuild when needed, so March 26, 2026-style “yesterday is final but still unsettled” gaps do not stay stuck behind stale current-month Statcast cache metadata
  - ATS settlement resolves pitcher-name format differences between saved line feeds and starter-table rows, including API-style `Last, First` storage
- custom slate requests now fall back to an existing saved artifact when a selected spec cannot be refreshed for the current training window, instead of failing the whole run
- a dismissible auto-refresh status banner
- scroll-position restore after form-driven reloads and selection updates
- shared styling for tuner controls, saved-spec actions, and select menus
- a bundled local favicon so browser sessions do not throw missing-icon errors
- a top navigation bar shared across pages
- a dedicated Automation page for saving the Odds API key, managing the daily local line-pull schedule, and reviewing recent automation runs
- a fully redesigned darker graphite frontend system with rounded glass-like surfaces,
  restrained highlights, modern sans typography, mono telemetry labels, and a unified visual language across every page

### Historical backtests

The project now includes a reusable historical backtesting workflow that:

- replays historical starts with `cutoff_date = game_date - 1 day`
- runs the same saved-spec prediction path used by live forecasts
- covers first-career starts by falling back to a cold-start pitcher snapshot instead of failing the replay
- supports date-range batches plus pitcher/team filtered slices
- stores per-row outputs with predictions, actual strikeouts, feature snapshot metadata, lineup metadata, and saved line-comparison context
- writes reusable JSON and CSV report bundles under `outputs/backtests/`
- reports grouped MAE, RMSE, R², bucket accuracy, line coverage, and ATS performance by spec, team, pitcher, and date

### Prediction archive

The project now also includes a durable prediction archive that:

- writes UI and CLI single-matchup and slate prediction rows automatically into `data/predictions/prediction_archive.json`
- stores request timestamps, matchup inputs, saved-spec metadata, feature snapshots, lineup context, and saved line context
- revisits archived rows against the local starter table and selected-line store to attach actual strikeouts, prediction error, ATS outcome, and realized edge
- tracks line-clear probabilities, fair prices, expected value, positive-EV recommendation state, and recommendation ROI when saved line context exists
- exposes a dedicated Archive page for filtering by date, pitcher, team, or spec
- supports saved JSON and CSV review bundles under `outputs/prediction_reviews/`

### Model tuner

The model tuner currently supports:

- grouped feature selection
- model-type selection
- optional H2O AutoML experiment selection with backend-aware artifact metadata
- advanced per-model hyperparameter controls
- training-window selection
- decay-constant controls in the UI plus multi-decay search support in the CLI workflow
- holdout plus walk-forward time-based evaluation
- saving the active spec automatically
- saving named specs as standalone experiment specs that include model, features, hyperparameters, decay settings, and experiment metadata together
- loading previous specs into the editor
- a saved-spec experiment leaderboard with run date, ranking metrics, config summaries, and promotion status
- side-by-side spec comparison with metric deltas, parameter diffs, and feature diffs
- one-click promotion of a trained saved spec back to active without retraining
- keeping non-promoted saved experiments on the leaderboard when they are still worth tracking for future ATS review
- notes, rationale, and tag metadata on saved experiments
- a compact feature-impact summary card near the top of the page, powered by the saved active-spec ranking report
- a one-click refresh action that reruns `scripts/strikeout_feature_analysis.py` for the active spec and refreshes that summary
- managing all saved specs from the bottom of the page
- renaming and deleting saved specs
- importing saved JSON specs into the user-writable spec registry so packaged-app upgrades do not wipe user-created experiments

### Packaged macOS release

The project now has a first standalone macOS release path:

- packaged app entry point: [src/k_machine/app_entry.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/app_entry.py)
- packaged runner script: [scripts/run_packaged_app.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/run_packaged_app.py)
- release builder: [scripts/build_macos_release.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/build_macos_release.py)
- first built DMG: [dist/releases/k-machine-0.1.0.dmg](/Users/maxxe/VSCode/Projects/k-machine/dist/releases/k-machine-0.1.0.dmg)

Packaged-app behavior:

- mutable app state lives outside the bundle and is bootstrapped into `~/Library/Application Support/K-Machine/` on first launch
- shipped defaults for `feature_specs/`, `models/`, `data/raw/`, and required `outputs/` artifacts are copied into user storage only when missing
- saved user specs and model artifacts persist across app updates because the installed app writes to the user data directory instead of the bundle
- the app never ships with an Odds API key; users are prompted for one at launch when none is stored and again when they request a live line pull without one
- the Automation page manages a per-user local `launchd` agent so daily line pulls can run from the installed app itself without Codex automations

Current build notes:

- the DMG/app are currently unsigned and not notarized
- `scripts/build_macos_release.py` uses `PyInstaller` plus macOS `hdiutil`
- in restricted environments, the `hdiutil create` step may need to be run outside the sandbox
- H2O-backed saved specs still rely on a local Java runtime for full scoring/training behavior inside the packaged app

### Odds and ATS support

The betting-line workflow currently supports:

- live/current and future pitcher strikeout lines through The Odds API
- local line caching in `data/odds/pitcher_strikeout_lines.json`
- permanent raw quote history in `data/odds/pitcher_strikeout_line_history.json`
- permanent matchup-level selected lines in `data/odds/selected_strikeout_lines.json`
- each selected-line row preserves the saved per-book quote list, which is what powers single-book filtering on Today and Leaderboard
- saved named consensus model groups in `data/odds/saved_consensus_groups.json`
- one-time matchup selection, so once a pitcher-game line is saved locally it is not re-requested from the provider
- cache-first line reuse so the app does not re-request unsaved lines unnecessarily
- historical line import through `scripts/import_historical_lines.py`
- paid historical backfill wiring for The Odds API through `scripts/pull_strikeout_lines.py`
- ATS-style grading against the saved selected-line store, with wins credited only when the prediction and the actual result finish strictly on the same side of the betting line
- Poisson-based over/under probabilities for common strikeout lines and saved matchup lines
- fair over/under American odds and expected-value calculations against saved bookmaker prices
- calibration summaries with Brier score, log loss, over-rate buckets, and positive-EV recommendation tracking in archive/backtest summaries
- an ATS leaderboard page with all-time, 30-day, 7-day, and Yesterday's Results windows for every saved spec

Important limitation:

- The system still does not ship with a historical strikeout-line archive.
- ATS coverage for older games still depends on imported or previously saved historical lines.
- calibration, EV, and ATS summaries are only as complete as the locally saved selected-line store.

## Codebase Layout

### Core packages

- `src/k_machine/data/`
  - corpus building and starter-table IO
- `src/k_machine/features/`
  - baseline feature engineering and prediction feature row construction
- `src/k_machine/models/`
  - model training and metric generation
- `src/k_machine/predict/`
  - model loading and matchup prediction
- `src/k_machine/weather/`
  - schedule, venue, and hourly weather resolution plus local weather caching
- `src/k_machine/backtest/`
  - historical replay services and report bundle generation
- `src/k_machine/archive/`
  - durable prediction archive storage, settlement, and review reporting
- `src/k_machine/slate/`
  - daily slate fetching and slate projection
- `src/k_machine/odds/`
  - line cache, live line pulls, historical backfill hooks, ATS grading
- `src/k_machine/runtime/`
  - startup auto-sync of corpus and saved model artifacts
- `src/k_machine/tuning/`
  - feature spec save/load/normalize logic
- `src/k_machine/ui/`
  - Flask app, templates, and static assets

### Important scripts

- `scripts/build_training_corpus.py`
  - rebuilds the starter corpus from cached/raw Statcast data
- `scripts/train_model.py`
  - trains one selected model type
- `scripts/compare_models.py`
  - benchmarks the supported models on the current starter table
- `scripts/strikeout_feature_analysis.py`
  - writes a per-feature and per-group impact ranking report for the current saved spec
- `scripts/tune_strikeout_models.py`
  - runs a broader search across ranked feature subsets and model-specific hyperparameter grids
- `scripts/predict_start.py`
  - CLI prediction entry point
- `scripts/run_backtest.py`
  - CLI historical backtest entry point
- `scripts/review_prediction_archive.py`
  - CLI archive settlement and review entry point
- `scripts/import_lineups.py`
  - imports projected or confirmed lineups into the local lineup cache
- `scripts/evaluate_lineup_modes.py`
  - compares the same saved spec family with lineup-backed features available versus missing-safe fallback behavior
- `scripts/run_ui.py`
  - launches the local Flask UI
- `scripts/pull_strikeout_lines.py`
  - pulls live daily strikeout lines or future paid historical backfills
- `scripts/import_historical_lines.py`
  - imports historical line files into the local line cache

## How The System Works

### Training flow

1. Pull or load cached Statcast pitch data.
2. Convert pitch-level data into one starter-level row per appearance.
3. Compute rolling pregame-safe features.
4. Filter rows to the requested training horizon.
5. Optionally attach lineup-aware historical batter-vs-pitcher aggregates to each starter row.
6. Apply recency weighting during training.
7. Train the selected model type.
8. Evaluate it on a time-ordered holdout split.
9. Save the model artifact and metadata locally.

### Prediction flow

1. Load the local starter table and the selected saved spec or specs.
2. Auto-refresh the corpus/model if the local cache is stale.
3. Build a prediction feature row using only data before the cutoff date.
4. Run one or more trained spec artifacts.
5. If line comparison is enabled:
   - use the saved selected-line store for any matchup already pulled before
   - use cached historical lines for past dates when they exist locally
   - use cached live lines if already harvested for current/future dates
   - otherwise request live lines from The Odds API if `ODDS_API_KEY` is available and no saved selected line exists yet
6. Render the prediction and, if available, line-side/edge information.

### Daily slate flow

1. Open the dedicated slate page, or start from the requested slate date in automatic slate mode.
2. Pull the MLB schedule and probable starters, excluding spring training games.
3. If there are no eligible games on the requested day, search forward up to 30 days for the next regular-season or postseason slate.
4. Show the resolved day's pitching matchups immediately, before any projections run.
5. When projections are requested, set `cutoff_date = resolved_game_date - 1 day`.
6. Flag unstable slate conditions such as TBD starters, doubleheaders, schedule-source notes, or disruptive game states.
7. Build feature rows for each listed starter.
8. Run one or more saved specs across the slate.
9. Optionally compare each projection to cached/live strikeout lines.
10. Allow the projected slate to be downloaded as CSV/JSON or saved to the local report archive with stable row IDs and save timestamps.
11. Return the actual slate date used, or report "No upcoming games" if nothing eligible is found.

## Local Run Instructions

### 1. Activate the virtual environment

```bash
source .venv/bin/activate
```

This project is currently set up so the venv activation script is also where `ODDS_API_KEY` can be exported.

If you already edited the activation file, that key will load automatically whenever you activate the venv.

### 2. Run the local UI

```bash
python scripts/run_ui.py
```

Then open:

```text
http://127.0.0.1:5001
```

The dedicated slate page is available at:

```text
http://127.0.0.1:5001/slate
```

### 3. Run a CLI prediction

Example:

```bash
python scripts/predict_start.py \
  --pitcher "Chris Sale" \
  --team NYM \
  --cutoff-date 2025-09-15 \
  --home-start away \
  --spec active \
  --spec opening-day-hgb-tuned
```

With line comparison:

```bash
python scripts/predict_start.py \
  --pitcher "Chris Sale" \
  --team NYM \
  --cutoff-date 2025-09-15 \
  --home-start away \
  --compare-lines
```

Project today's slate, or the next eligible slate if today has no regular-season/postseason games:

```bash
python scripts/predict_start.py --today
```

Start the search from a specific date. For example, to search from `2026-03-25` and let the script advance to the next eligible slate if needed:

```bash
python scripts/predict_start.py --slate-date 2026-03-25
```

### 4. Train a model manually

```bash
python scripts/train_model.py \
  --model-type hist_gradient_boosting_poisson \
  --training-window all_available
```

### 5. Compare model types

```bash
python scripts/compare_models.py
```

### 6. Run a broader feature and hyperparameter search

```bash
python scripts/tune_strikeout_models.py \
  --model-type hist_gradient_boosting_poisson \
  --model-type extra_trees \
  --decay-days 60 \
  --decay-days 90 \
  --subset-size 12 \
  --subset-size 20 \
  --subset-size 30
```

This writes a JSON leaderboard to `outputs/model_search.json`. The search report now includes walk-forward
metrics, holdout metrics, and the winning decay schedule for each candidate. Add `--persist-best` to save
the winning model artifact, and `--save-spec my-search-winner` to save the winning model, feature subset,
decay setting, and hyperparameters as a named spec.

The broader CLI tuning flow now also supports an extensive staged mode:

- `--search-mode extensive` builds or reuses a shared feature-impact report
- `--feature-impact-report path/to/report.json` reuses an existing feature ranking instead of recomputing it
- `--screened-subsets-report path/to/report.json` reuses a previously screened subset pool
- `--walk-forward-finalists N` limits the expensive walk-forward stage to the top holdout/CV finalists

You can generate the shared ranking report directly with:

```bash
python scripts/strikeout_feature_analysis.py --spec-name active
```

That writes:

- `outputs/extensive_feature_impact_report.json`
- `outputs/extensive_feature_impact_report.csv`

Latest completed feature-impact pass on the active spec:

- strongest group: `Pitcher Recent Form`
- next-most useful groups: `Pitcher Skill`, then `Game Context`
- weakest individual group tracks: `Opponent Trends` and `Lineup Matchup`
- top individual features: `pitcher_strikeouts_last_10`, `pitcher_strikeouts_last_5`, `pitcher_strikeouts_last_3`, `pitcher_k_rate_last_10`, `pitcher_pitches_last_5`

Additional runtime behavior:

- local parquet loads now suppress low-signal PyArrow CPU-probe stderr noise that can appear in restricted runtimes
- numerically unstable `poisson_glm` search candidates are skipped, and the search now raises a direct error if no stable candidates survive

### 7. Pull daily live strikeout lines manually

```bash
python scripts/pull_strikeout_lines.py
```

Live mode no longer depends on `outputs/starter_game_table.parquet`; that file is only required for historical pulls.

Or for a specific date:

```bash
python scripts/pull_strikeout_lines.py --date 2026-03-26 --mode live
```

### 8. Import historical lines manually

```bash
python scripts/import_historical_lines.py --input /path/to/historical_lines.csv
```

## Odds API Configuration

The live line-pull workflow uses `ODDS_API_KEY`.

Current local setup:

- the key can be exported from the venv activation script
- the app does not currently have its own in-UI settings screen for the key

If you are using the venv activation script approach, activate first:

```bash
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; else source /Users/maxxe/VSCode/Projects/k-machine/.venv/bin/activate; fi
```

Then the UI and line-pull scripts will read `ODDS_API_KEY` automatically from that shell session.

The line-pull workflow now handles transient Odds API failures (including HTTP 429 rate limits) by logging the failed request and continuing, so the command still returns a JSON summary.

## Daily Line Pull Automation

The line cache is designed so daily line pulls can be run once, saved locally, and reused later by the UI and CLI.

That means:

- if today's lines were already harvested, the UI will reuse the saved cache
- it will not make an unnecessary live odds request for the same matchup/day

### Recommended Codex automation target

Run this command once per day:

```bash
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; else source /Users/maxxe/VSCode/Projects/k-machine/.venv/bin/activate; fi
python scripts/pull_strikeout_lines.py
```

### Suggested Codex automation settings

Name:

```text
Daily strikeout lines
```

Workspace:

```text
/Users/maxxe/VSCode/Projects/k-machine
```

Suggested prompt:

```text
Activate the local virtual environment and run `python scripts/pull_strikeout_lines.py` from the k-machine workspace. Return the JSON summary of how many matchups were found, how many API requests were made, and how many quotes were saved. If the pull fails, report the error clearly.
```

Suggested schedule:

- once each morning before you use the app
- for example, daily around `9:00 AM` local time

If you later want the automation to backfill paid historical lines, you can switch the command to something like:

```bash
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; else source /Users/maxxe/VSCode/Projects/k-machine/.venv/bin/activate; fi
python scripts/pull_strikeout_lines.py --start-date 2024-03-30 --end-date 2025-09-28 --mode historical
```

## Current Data, Specs, And Artifacts

### Important files

- the implementation plan and progress tracker below are updated to reflect the current slate-browser, live-schedule, and UI notice behavior
- current implementation status:
  - [docs/implementation_progress.md](/Users/maxxe/VSCode/Projects/k-machine/docs/implementation_progress.md)
- long-form implementation plan:
  - [docs/mlb_pitcher_strikeout_model_plan.md](/Users/maxxe/VSCode/Projects/k-machine/docs/mlb_pitcher_strikeout_model_plan.md)
- ordered implementation checklist:
  - [docs/ordered_implementation_checklist.md](/Users/maxxe/VSCode/Projects/k-machine/docs/ordered_implementation_checklist.md)
- packaged first-release `.dmg` plan:
  - [docs/first_release_dmg_plan.md](/Users/maxxe/VSCode/Projects/k-machine/docs/first_release_dmg_plan.md)
- current corpus metadata:
  - [outputs/corpus_metadata.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/corpus_metadata.json)
- current starter table:
  - `outputs/starter_game_table.parquet`
- current active model spec:
  - [feature_specs/active.json](/Users/maxxe/VSCode/Projects/k-machine/feature_specs/active.json)
- retained step-8A handedness candidate spec:
  - [feature_specs/opening-day-hgb-tuned.json](/Users/maxxe/VSCode/Projects/k-machine/feature_specs/opening-day-hgb-tuned.json)
- opponent feature validation report:
  - [outputs/opponent_feature_validation.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/opponent_feature_validation.json)
- opponent candidate search report:
  - [outputs/opponent_feature_candidate_search.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/opponent_feature_candidate_search.json)
- pitcher-vs-opponent validation report:
  - [outputs/pitcher_vs_opponent_feature_validation.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/pitcher_vs_opponent_feature_validation.json)
- handedness and lineup-composition validation report:
  - [outputs/handedness_feature_validation.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/handedness_feature_validation.json)
- workload and leash validation report:
  - [outputs/workload_leash_feature_validation.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/workload_leash_feature_validation.json)
- named spec artifacts:
  - `models/specs/*.joblib`
  - `models/specs/*.metadata.json`
- saved line cache:
  - `data/odds/pitcher_strikeout_lines.json`

### Saved models

- HistGB Poisson:
  - `models/baseline_hgb.joblib`
  - [models/baseline_hgb.metadata.json](/Users/maxxe/VSCode/Projects/k-machine/models/baseline_hgb.metadata.json)
  - the promoted default now uses a 70-feature HistGB mix with the richer opponent windows from phase 1 but without the pitcher-vs-opponent package, posting `MAE 1.8036`, `RMSE 2.2584`, and `R^2 0.1503` on the current saved holdout artifact through `2026-04-06`
  - the retained step-8A handedness candidate is [feature_specs/opening-day-hgb-tuned.json](/Users/maxxe/VSCode/Projects/k-machine/feature_specs/opening-day-hgb-tuned.json), which won the all-model holdout sweep but stayed unpromoted after losing the recent live-like backtest window to the active spec
  - the step-13 workload/leash candidates were evaluated but not retained as saved specs because the best variant still regressed to `MAE 1.8108 / RMSE 2.2871+` on the main holdout
  - the weather challenger is [feature_specs/weather-active-hgb.json](/Users/maxxe/VSCode/Projects/k-machine/feature_specs/weather-active-hgb.json); a direct settled-row 2026-03-25 through 2026-04-06 evaluation against saved lines did not improve ATS versus the active model (`61.65%` vs `68.10%`, 279 graded bets each), so it remains an experiment rather than a promotion candidate
- Extra Trees:
  - `models/extra_trees.joblib`
  - [models/extra_trees.metadata.json](/Users/maxxe/VSCode/Projects/k-machine/models/extra_trees.metadata.json)
- Random Forest:
  - `models/random_forest.joblib`
  - [models/random_forest.metadata.json](/Users/maxxe/VSCode/Projects/k-machine/models/random_forest.metadata.json)
- Poisson GLM:
  - `models/poisson_glm.joblib`
  - `models/poisson_glm.metadata.json`

## Current Limitations

- no packaged desktop app yet
- no in-app API key settings yet
- no full historical strikeout-line archive yet
- ATS metrics remain sparse until historical line coverage improves
- the archive review page is now built, but richer streak analysis and deeper leaderboard drill-downs are still future work
- deeper projected-lineup feed integration is still future work beyond manual imports and confirmed MLB boxscore lineups
- park and umpire context are still future work

## Recommended Next Use

If you are using the system day to day, the most practical workflow is:

1. `source .venv/bin/activate`
2. run the daily line pull or let your Codex automation run it
3. `python scripts/run_ui.py`
4. use the workbench page for single matchups or slate projections
5. use the model tuner when you want to retrain, change feature groups, or adjust hyperparameters
