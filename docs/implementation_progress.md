# MLB Strikeout Model Progress Report

## Purpose

This document tracks progress made against the original implementation plan in [docs/mlb_pitcher_strikeout_model_plan.md](/Users/maxxe/VSCode/Projects/k-machine/docs/mlb_pitcher_strikeout_model_plan.md), including what is already built, what is partially scaffolded, and what is still left to do.

## Current Status Summary

The project has moved from planning into a working local system with a full multi-season training corpus.

Completed so far:

1. Local Python environment created in the workspace.
2. Core dependencies installed for `pybaseball`, `pandas`, and `scikit-learn`.
3. A monthly-cached Statcast corpus loader now exists and can pull data from 2023 through the current date.
4. A full starter-level training table has been built from the multi-season pitch-level corpus.
5. A first-pass feature analysis was run on the 2024 regular season.
6. A detailed implementation plan markdown file was written.
7. The project now has package scaffolding for data, features, models, prediction, and UI.
8. Baseline train and predict entry-point scripts now exist.
9. The baseline train and predict flow has been validated end to end inside the local virtual environment.
10. A working local Flask UI now exists for interactive prediction runs.
11. The baseline model now includes recent pitcher-versus-opponent history features.
12. The UI can now fetch a selected day’s MLB slate, pull probable starters, and project strikeouts for every listed starter using an automatic day-before cutoff.
13. The UI now includes a dedicated Model Tuner that can train alternate model specs, report 80/20 split accuracy, tune hyperparameters, and save named spec versions as standalone files.
14. The UI now has a top navigation bar and the Model Tuner lives on its own dedicated page instead of crowding the main workbench.
15. The top navigation now hides on downward scroll and reappears when the user scrolls back up, while keeping its own layout space instead of sitting over page content.
16. The full requested Statcast corpus from January 1, 2023 through March 16, 2026 has now been pulled and cached locally in monthly chunks.
17. The baseline model has been retrained on a regular-season-only starter table spanning March 30, 2023 through September 28, 2025, and the saved production artifacts are refreshed.
18. The app and CLI now automatically check whether new completed games are available on launch, rebuild the corpus if needed, and retrain the saved model when the local starter table advances.
19. The Model Tuner now supports selectable training windows such as all available data, this season, last 2 months, last 1 year, and last 2 years, and stores that setting in each saved spec.
20. The project now supports multiple trained model families, including HistGB Poisson, Extra Trees, Random Forest, and Poisson GLM, and can compare multiple saved specs side by side in both the UI and CLI.
21. A model comparison run and a broader search workflow now exist; the current saved tuned HistGB Poisson spec is the strongest persisted starting point among the completed tuning runs.
22. The system now supports strikeout-line comparison and ATS-style grading through a local odds cache, live Odds API pulls for current or future games, and cached historical-line evaluation on training/test data.
23. A standalone line-harvest script now exists so current-day strikeout lines can be pulled once per day into the local cache and reused by the UI and CLI without redundant API calls.
24. The slate workflow now auto-loads today's MLB slate or the next eligible regular-season/postseason slate, while still allowing exact-day manual browsing that can stay on no-game dates.
25. The slate page now shows Baseball Reference pitcher headshots plus live ERA, K/9, and WHIP, and colors team abbreviations with team-primary branding.
26. The slate page now separates the matchup browser from the custom prediction runner, adds an active-spec one-click matchup analysis action, and auto-dismisses UI notices after 15 seconds.
27. Historical training rows now include lineup-aware batter-vs-pitcher aggregate features based on the actual starting lineup for that game.
28. Saved specs are now the runtime unit for prediction, and the Model Tuner includes a bottom-of-page saved-spec manager for loading, editing, renaming, and deleting specs.
29. Form-driven page reloads now preserve scroll position instead of jumping the user back to the top of the page.

## Completed Work

## 1. Data access and multi-season corpus

Completed:

- `pybaseball` data access works locally in the project virtual environment.
- A reusable monthly corpus builder now exists at [src/k_machine/data/corpus.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/data/corpus.py).
- A corpus build entry point now exists at [scripts/build_training_corpus.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/build_training_corpus.py).
- A runtime sync service now exists at [src/k_machine/runtime/sync.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/runtime/sync.py).
- A reusable model comparison entry point now exists at [scripts/compare_models.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/compare_models.py).
- Statcast data from January 1, 2023 through March 16, 2026 has now been pulled and cached locally in monthly parquet chunks under [data/raw/statcast_monthly](/Users/maxxe/VSCode/Projects/k-machine/data/raw/statcast_monthly).
- The corpus builder now filters the training table to regular-season games only with `game_type = "R"`.
- The latest corpus metadata exists at [outputs/corpus_metadata.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/corpus_metadata.json).
- The latest model comparison report exists at [outputs/model_comparison.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/model_comparison.json).

Impact:

- The project no longer depends on a one-season pilot pull.
- The expensive raw-data fetch is now reusable because the monthly chunks are cached locally.
- The starter table and model can now be rebuilt from a multi-season corpus instead of a narrow pilot window.

## 2. Starter-level table

Completed:

- A starter-game table was derived from the multi-season Statcast pitch-level corpus.
- The processed starter table exists at [outputs/starter_game_table.parquet](/Users/maxxe/VSCode/Projects/k-machine/outputs/starter_game_table.parquet).
- The current table contains 14,578 regular-season starter appearances built from the 2,309,254-row cached pitch corpus.
- The current starter table spans March 30, 2023 through September 28, 2025.

Included in the table:

- game date
- pitcher ID
- pitcher name
- pitcher team
- opponent team
- handedness
- strikeouts
- pitches
- batters faced proxy
- rolling pitcher features
- rolling opponent features

Impact:

- The project now has a usable multi-season training dataset instead of only a pilot sample.

## 3. Pilot feature analysis

Completed:

- A feature-analysis prototype script exists at [scripts/strikeout_feature_analysis.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/strikeout_feature_analysis.py).
- The feature ranking report exists at [outputs/feature_analysis.csv](/Users/maxxe/VSCode/Projects/k-machine/outputs/feature_analysis.csv).
- Baseline metrics exist at [outputs/model_metrics.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/model_metrics.json).
- The current saved production model metadata exists at [models/baseline_hgb.metadata.json](/Users/maxxe/VSCode/Projects/k-machine/models/baseline_hgb.metadata.json).

What this established:

- recent pitcher strikeout form matters
- recent pitcher workload matters
- recent pitch-quality metrics matter
- opponent strikeout tendency matters
- pitcher-versus-opponent recent history can now be represented directly in the baseline schema
- the daily slate workflow can now turn a selected date into a full starter projection table
- the project now supports saved model-spec versioning and model retraining directly from the UI
- the project has enough signal to justify the next implementation phase
- the current tuned production starter spec is a HistGB Poisson model retrained on the larger regular-season 2023-2025 corpus with these current metrics:
- `MAE = 1.8302`
- `RMSE = 2.3047`
- `R^2 = 0.1342`
- `baseline MAE = 1.9739`
- additional model tests on the same full-corpus split now show:
- `Random Forest: MAE = 1.8444, RMSE = 2.3150, R^2 = 0.1264`
- `Extra Trees: MAE = 1.8460, RMSE = 2.3182, R^2 = 0.1240`
- `Poisson GLM: MAE = 1.8485, RMSE = 2.3240, R^2 = 0.1196`
- reduced feature-subset and hyperparameter search runs favored the full enriched feature set over aggressive pruning

## 4. Project scaffolding

Completed:

- project packaging file: [pyproject.toml](/Users/maxxe/VSCode/Projects/k-machine/pyproject.toml)
- package root: [src/k_machine/__init__.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/__init__.py)
- config module: [src/k_machine/config.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/config.py)
- data module: [src/k_machine/data/io.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/data/io.py)
- corpus builder: [src/k_machine/data/corpus.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/data/corpus.py)
- feature module: [src/k_machine/features/baseline.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/features/baseline.py)
- model training module: [src/k_machine/models/training.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/models/training.py)
- prediction service: [src/k_machine/predict/service.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/predict/service.py)
- odds cache service: [src/k_machine/odds/cache.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/odds/cache.py)
- odds and ATS service: [src/k_machine/odds/service.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/odds/service.py)
- UI scaffold: [src/k_machine/ui/app.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/ui/app.py)
- UI template: [src/k_machine/ui/templates/index.html](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/ui/templates/index.html)
- UI base layout: [src/k_machine/ui/templates/base.html](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/ui/templates/base.html)
- tuner page template: [src/k_machine/ui/templates/tuner.html](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/ui/templates/tuner.html)
- slate page template: [src/k_machine/ui/templates/slate.html](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/ui/templates/slate.html)
- UI styles: [src/k_machine/ui/static/styles.css](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/ui/static/styles.css)
- nav behavior script: [src/k_machine/ui/static/nav.js](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/ui/static/nav.js)
- tuner behavior script: [src/k_machine/ui/static/model-tuner.js](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/ui/static/model-tuner.js)
- slate behavior script: [src/k_machine/ui/static/slate.js](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/ui/static/slate.js)
- scroll restore script: [src/k_machine/ui/static/scroll-restore.js](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/ui/static/scroll-restore.js)
- UI runner: [scripts/run_ui.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/run_ui.py)
- slate service: [src/k_machine/slate/service.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/slate/service.py)
- tuning spec service: [src/k_machine/tuning/specs.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/tuning/specs.py)
- optimization service: [src/k_machine/models/optimization.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/models/optimization.py)
- active model spec: [feature_specs/active.json](/Users/maxxe/VSCode/Projects/k-machine/feature_specs/active.json)

Impact:

- The repo now has a real code layout instead of only ad hoc analysis files.

## 5. Baseline runnable scripts

Completed:

- training entry point: [scripts/train_model.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/train_model.py)
- corpus build entry point: [scripts/build_training_corpus.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/build_training_corpus.py)
- model comparison entry point: [scripts/compare_models.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/compare_models.py)
- historical-line import entry point: [scripts/import_historical_lines.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/import_historical_lines.py)
- strikeout-line harvest entry point: [scripts/pull_strikeout_lines.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/pull_strikeout_lines.py)
- broader search entry point: [scripts/tune_strikeout_models.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/tune_strikeout_models.py)
- prediction entry point: [scripts/predict_start.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/predict_start.py)
- UI entry point: [scripts/run_ui.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/run_ui.py)
- saved baseline model: [models/baseline_hgb.joblib](/Users/maxxe/VSCode/Projects/k-machine/models/baseline_hgb.joblib)
- saved model metadata: [models/baseline_hgb.metadata.json](/Users/maxxe/VSCode/Projects/k-machine/models/baseline_hgb.metadata.json)
- saved odds cache: [data/odds/pitcher_strikeout_lines.json](/Users/maxxe/VSCode/Projects/k-machine/data/odds/pitcher_strikeout_lines.json)

What they currently do:

- `build_training_corpus.py` pulls monthly Statcast data, caches it locally, and rebuilds the starter table from January 1, 2023 through a requested end date while filtering the training corpus to regular-season games.
- `train_model.py` now trains any supported model type from the current multi-season starter table, supports recency-weighted training samples, and includes recent pitcher-versus-opponent history features.
- `compare_models.py` benchmarks the supported model types on the current starter table with a shared time-based split and writes the comparison report to disk.
- `tune_strikeout_models.py` runs ranked feature-subset and hyperparameter searches and can persist a winning model/spec.
- `import_historical_lines.py` now lets the user load a one-time historical strikeout-line file into the local odds cache for reuse in evaluation and past-game comparisons.
- `predict_start.py` now automatically syncs the local corpus/model on launch, supports selecting multiple saved specs in one command, supports auto-slate mode, and can optionally compare each projection to a strikeout betting line.
- `run_ui.py` launches a local Flask app that now also auto-syncs the local corpus/model on startup before serving predictions.
- the Flask app now also supports a selected-day slate workflow that pulls probable starters and runs projections for every starter on that slate with `cutoff_date = game_date - 1 day`
- the single-matchup and slate UI workflows now both include optional strikeout-line comparison controls
- the odds layer now uses a cache-first approach:
  - past-game requests read local historical lines from disk only
  - current-day and future-game requests use The Odds API when `ODDS_API_KEY` is set, then save the pulled lines into the local cache
- the live odds layer now checks the local cache before calling The Odds API, so once a day’s line set has been harvested the UI and CLI will reuse the saved quotes instead of issuing another provider request
- a standalone `pull_strikeout_lines.py` script now supports:
  - live daily harvesting from probable starters for the selected date
  - date-range historical backfill wiring for future paid historical-odds use
  - force-refresh overrides when the user explicitly wants to bypass the cache
- model training metrics now include ATS-style evaluation summaries from any cached historical lines that match the holdout partition
- runtime sync now retrains saved models if their metadata predates ATS metrics
- the Flask app now also supports a Model Tuner that:
  - shows grouped feature selections
  - lets the user choose the model type for the training run
  - lets the user choose model-specific hyperparameters from an advanced settings panel
  - lets the user choose the training horizon for the model run
  - auto-saves the active spec to a standalone JSON file
  - trains a model with an 80/20 time-based split
  - reports the resulting metrics
  - saves named model-spec versions as separate files
  - provides a bottom-of-page manager for rename, delete, and edit/load actions on saved specs
- the single-matchup UI now also supports running multiple selected saved specs at once and showing all resulting projections together
- the daily-slate UI now also supports running multiple selected saved specs at once and shows one projection column per selected spec instead of a separate status column
- the main workbench now uses a compact dismissible auto-refresh status banner that defaults to a green up-to-date state and flips to a red refreshing state while prediction or slate requests are being submitted
- the UI now has a top navigation bar with a dedicated tuner page, so the main workbench only shows matchup and slate workflows
- the navigation bar now hides on downward scroll and returns on upward scroll without collapsing page layout beneath it
- the train and predict path has been executed successfully with the local `.venv` interpreter
- the Flask app routes were validated with a local test client for both page load and prediction submission
- the UI now keeps the pitcher selection usable after predictions by using a standard select control instead of a one-shot datalist field
- the slate route was validated against a live MLB schedule response and rendered a full table of starter projections
- the Model Tuner was validated for train, save-version, load-version, rename/delete, and post-train prediction compatibility
- the Model Tuner was validated with a non-default training window selection and passed that setting through the UI into model training
- the Model Tuner now also persists the selected model type and hyperparameters in the active spec and saved spec files
- the new split-page navigation was validated so tuner actions remain on the tuner page and the home page stays focused on prediction workflows
- the shared layout now loads a dedicated nav script and the hide/show scroll hooks were validated
- the shared layout now also restores scroll position after form-driven reloads
- the full corpus build was executed successfully through March 16, 2026
- the baseline model was retrained successfully on 14,578 starter rows with a June 8, 2025 holdout split
- the runtime auto-sync path was validated on both the CLI prediction entry point and the Flask app startup path
- the model comparison script was executed successfully on the full regular-season corpus
- the multi-spec CLI path was validated with the active spec and named saved specs
- the multi-spec UI path was validated with a single matchup request that returned saved-spec outputs together

Limitations:

- the current live prediction path still cannot populate lineup-aware batter-vs-pitcher features until a projected or confirmed lineup source is added
- it does not yet integrate live projected lineups into pregame prediction features
- the historical ATS metrics are only as complete as the locally cached historical strikeout-line archive

## 5A. Betting-line comparison and ATS evaluation

Completed:

- a dedicated local odds cache now exists at [data/odds/pitcher_strikeout_lines.json](/Users/maxxe/VSCode/Projects/k-machine/data/odds/pitcher_strikeout_lines.json)
- a cache manager now exists at [src/k_machine/odds/cache.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/odds/cache.py)
- live line lookup and ATS grading helpers now exist at [src/k_machine/odds/service.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/odds/service.py)
- the CLI now supports a `--compare-lines` flag for single-matchup prediction requests
- the main UI now exposes strikeout-line comparison checkboxes for both the single-matchup and full-slate workflows
- past prediction dates now use the historical cache lookup path instead of the live odds path
- same-day and next-day prediction dates now try the live Odds API path first when `ODDS_API_KEY` is present, then persist the pulled quotes into the local cache
- the model training path now computes ATS-style holdout metrics from cached historical lines and stores them in model metadata
- ATS summaries are now reported by discrepancy bands such as `0+`, `1+`, `2+`, and `3+` strikeouts versus the line
- the live-line comparison path is now explicitly gated so line refresh attempts only run for the current day or the next day, since farther-out lines are not expected to exist reliably

Still missing:

- a large real historical strikeout-line archive in the local cache
- a free large-scale historical player-prop source has not been identified yet, so older ATS coverage remains cache-dependent
- richer consensus-line logic beyond the current median-of-books summary
- postgame settlement archiving and day-level accuracy review on saved prediction reports

## Partially Implemented Work

## 6. Recency weighting

Partially completed:

- the training scaffold now supports exponential sample weighting by recency
- the Model Tuner can now switch the training horizon between presets such as all available data, this season, last 2 months, last 1 year, and last 2 years

Still missing:

- tuning the best decay constant across multiple seasons
- validating whether different decay constants should be used for different feature groups

## 7. Current-date cutoff and developer mode concepts

Partially completed:

- the prediction CLI accepts a cutoff date
- the prediction CLI defaults to today
- the prediction CLI has a developer-mode flag

Still missing:

- a richer developer-mode report
- historical matchup backtest utilities
- an app-level developer mode UI

## 8. App workflow

Partially completed:

- a working local Flask app now exists
- pitcher selector exists and remains reusable after predictions
- team selector exists
- cutoff date control exists
- home/away selector exists
- developer mode exists in the UI
- styled result cards now exist
- a daily-slate date picker exists
- the UI now renders a full per-starter slate projection table
- the slate workflow automatically sets the prediction cutoff to the day before the selected game date
- the slate page now has a dedicated matchup browser section that auto-loads today's slate or the next eligible regular-season/postseason slate within 30 days
- the matchup browser now supports exact-day previous/next navigation and can stay on a selected no-games date instead of auto-skipping forward
- the matchup browser now has a one-click `Run Predictions For This Slate` action that uses the active spec and conditionally enables line comparison only when the viewed date is today or tomorrow
- the slate page now has a separate custom-prediction section with its own calendar input and saved-spec selectors that does not change the matchup browser state
- the app now auto-dismisses shared banners and message notices after 15 seconds
- a Model Tuner exists in the UI
- the Model Tuner now lives on its own page
- a top navigation bar exists across the app
- the Model Tuner stores the active spec in a standalone file
- the Model Tuner now stores the selected training window alongside the feature list in each spec file
- the Model Tuner now stores the selected model type and hyperparameters alongside the feature list and training window in each spec file
- the Model Tuner can save named feature/model spec versions without deleting prior specs
- the Model Tuner now exposes a saved-spec manager with edit/load, rename, and delete actions
- the UI now shows the automatic startup sync result so the user can see whether new games were loaded or the saved model was already current
- the single-matchup form now includes saved-spec selection checkboxes so multiple trained specs can be run together

Still missing:

- richer explanation of prediction drivers
- team logos and richer asset presentation beyond current headshots and team-color styling
- saved prediction archives and per-day accuracy review
- richer controls for tuner experiments, such as decay tuning and explicit model-version selection

## Not Started Yet

## 9. Multi-season training table

Completed:

- the pilot-only dataset has been expanded into a full requested corpus from January 1, 2023 through March 16, 2026
- the starter table has been rebuilt from that corpus
- the training table is now filtered to regular-season starts only
- the saved baseline model has been retrained on the expanded table

Why it matters:

- the model now learns from multiple seasons instead of a one-year pilot
- live predictions no longer depend on a narrow single-season base table

## 10. Pitcher-versus-opponent recent-history features

Partially completed:

- starts versus the selected team within the last 365 days are now included
- starts versus the selected team within the last 730 days are now included
- average strikeouts against that team over the last 365 and 730 days are now included
- average K rate against that team over the last 365 and 730 days are now included
- previous strikeouts against that team are now included
- days since the last appearance against that team are now included

Still missing:

- validating their value on a fuller multi-season training set

## 10A. Lineup-aware batter-versus-pitcher features

Partially completed:

- historical training rows now aggregate prior pitcher-versus-batter history for the actual starting lineup in that game
- 365-day and 730-day windows now exist for lineup batter count, plate appearances, strikeouts, and aggregate K rates
- the enriched features are available to the training and tuning workflows

Still missing:

- live projected or confirmed lineup ingestion so those features can be populated before future games
- validation of how much those lineup features improve pregame prediction performance once live lineup data exists

## 11. Stronger opponent strikeout-rate features

Partially started in the pilot, but not finished:

- last-5 opponent K features exist
- last-5 opponent features now exist on the expanded multi-season table for both overall and handedness-specific windows

Still missing:

- last-10 opponent features
- more robust handedness split features
- a cleaner dedicated opponent-rate module

## 12. Historical backtesting workflow

Not started:

- automated cutoff-date backtesting for known historical starts
- reporting prediction vs actual on a matchup-by-matchup basis

## 13. Daily slate automation

Partially completed:

- pull probable starters for a selected slate date
- map each starter to the opposing team
- run the model for every listed starter
- display the results in the UI with an automatic day-before cutoff
- auto-load today's slate or the next eligible regular-season/postseason slate within a 30-day search window
- support exact-day manual browsing with previous/next arrows without auto-advancing through empty dates
- separate the matchup browser from the custom slate prediction controls
- support one-click active-spec analysis directly from the matchup browser

Still missing:

- local export or saved slate history
- one-click report generation output
- fuller handling of TBD or missing-probable games

## 14. Headshots, logos, and display assets

Partially completed:

- active-player headshot integration now exists on the slate page through Baseball Reference player pages
- team-color styling now exists for team abbreviations in matchup cards and projection tables

Still missing:

- team logo integration
- richer report-display assets beyond the current headshots, cards, and team-color styling

## 15. Real-time game and probable starter integration

Partially completed:

- live MLB schedule pulls now happen on slate-page load and on slate requests
- probable starter ingestion now powers both the matchup browser and slate projection workflows
- automatic current-day resolution now falls forward to the next eligible regular-season/postseason slate when needed

Still missing:

- background or timed automatic slate refresh while the user keeps the page open
- alternate or fallback probable-starter sources beyond the current live MLB schedule feed
- richer handling for TBD-probable cases and late starter changes

## 16. Prediction archive and daily accuracy review

Planned only, not implemented:

- save daily predictions to a local spreadsheet or tabular file
- automatically compare saved predictions to actual results after the slate date passes
- compute per-day accuracy summaries
- expose a UI workflow to inspect prediction accuracy for a chosen day

## 17. Model tuner and saved-spec enhancements

Partially completed:

- grouped feature selection exists
- model-type selection exists in the tuner
- model-specific hyperparameter controls exist in the tuner
- feature sets can be trained from the UI
- 80/20 split metrics are shown after a tuner run
- active specs are auto-saved
- named specs can be saved as separate files
- saved specs can be loaded, renamed, and deleted from the UI
- saved specs are now the runtime prediction unit in the UI and CLI

Still missing:

- user-facing diff view between saved specs
- one-click rollback of a saved spec into the active model without retraining
- richer experiment metadata such as custom notes, decay settings, and historical cutoff selection

## What Remains To Reach the Original Plan

The highest-priority remaining items are:

1. Validate and improve the enriched feature set now that the model is training on the full 2023-2026 corpus.
2. Strengthen and validate the pitcher-vs-opponent recent-history features on the larger dataset.
3. Validate lineup-aware batter-versus-pitcher features once live lineup inputs exist.
4. Strengthen opponent strikeout-rate features, especially by handedness and longer windows.
5. Build historical backtesting around arbitrary cutoff dates.
6. Harden the live slate workflow around late probable-starter changes, no-starter/TBD handling, and report/export output.
7. Add saved prediction archives and daily accuracy review after the slate workflow is stable.
8. Expand the Model Tuner with comparison tools and deeper experiment controls.

## Recommended Next Build Step

The next practical implementation step should be:

1. add live projected-lineup ingestion so the new lineup-aware training features can be used pregame
2. add longer-window opponent strikeout features such as last-10 overall and last-10 versus handedness
3. build a historical backtest view around arbitrary cutoff dates so predictions can be checked against actual starts
4. tighten the daily slate workflow around missing or TBD probable starters and export/report output
5. keep the corpus builder as the standard refresh path before retraining

## Files Added In This Scaffolding Pass

- [pyproject.toml](/Users/maxxe/VSCode/Projects/k-machine/pyproject.toml)
- [src/k_machine/config.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/config.py)
- [src/k_machine/data/io.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/data/io.py)
- [src/k_machine/data/corpus.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/data/corpus.py)
- [src/k_machine/features/baseline.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/features/baseline.py)
- [src/k_machine/models/training.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/models/training.py)
- [src/k_machine/predict/service.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/predict/service.py)
- [src/k_machine/ui/app.py](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/ui/app.py)
- [src/k_machine/ui/templates/index.html](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/ui/templates/index.html)
- [src/k_machine/ui/static/styles.css](/Users/maxxe/VSCode/Projects/k-machine/src/k_machine/ui/static/styles.css)
- [scripts/train_model.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/train_model.py)
- [scripts/build_training_corpus.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/build_training_corpus.py)
- [scripts/predict_start.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/predict_start.py)
- [scripts/run_ui.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/run_ui.py)
- [docs/implementation_progress.md](/Users/maxxe/VSCode/Projects/k-machine/docs/implementation_progress.md)
