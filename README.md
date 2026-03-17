# K-Machine

Local MLB starting pitcher strikeout prediction system built around `pybaseball`, local tabular ML models, and a Flask UI.

## What The Project Does

This codebase builds a local machine learning workflow for predicting how many strikeouts an MLB starting pitcher will record against a selected opponent.

It currently supports:

- building and caching a multi-season Statcast corpus locally
- deriving a starter-level training table from pitch-level data
- training multiple scikit-learn regression models for strikeout prediction
- predicting single matchups from the CLI and from a local web UI
- projecting an entire MLB daily slate from probable starters
- comparing multiple model types side by side
- tuning feature sets and training windows from the UI
- comparing projections to strikeout betting lines
- caching live betting lines locally for reuse
- computing ATS-style model evaluation metrics when historical lines exist in the local cache

## Current Implemented Feature Set

### Data and corpus pipeline

- Monthly Statcast pulls are cached under `data/raw/statcast_monthly/`.
- The training corpus currently starts at `2023-01-01`.
- Training is filtered to regular-season games only.
- The current saved corpus metadata is in [outputs/corpus_metadata.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/corpus_metadata.json).

Current saved corpus state:

- raw pitch rows: `2,309,254`
- starter rows: `14,578`
- starter date range: `2023-03-30` through `2025-09-28`

### Feature engineering

The baseline feature pipeline currently includes:

- game context
  - home/away
  - month
  - days rest
  - pitcher start number
  - previous start strikeouts
- pitcher recent form
  - strikeouts over last 3 and last 5 starts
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
- opponent recent strikeout tendencies
  - overall recent K totals and K rate
  - handedness-specific recent K totals and K rate
  - recent whiff, CSW, first-pitch strike rate, and plate appearances
- pitcher vs opponent history
  - starts against that team over the last 365 and 730 days
  - average Ks and K rate against that team
  - most recent strikeout total vs that team
  - days since last facing that team

The current active feature spec is in [feature_specs/active.json](/Users/maxxe/VSCode/Projects/k-machine/feature_specs/active.json).

### Models

The project currently supports these user-selectable model types:

- `hist_gradient_boosting_poisson`
- `extra_trees`
- `random_forest`

Saved model artifacts live in `models/`.

The current default saved model is [baseline_hgb.metadata.json](/Users/maxxe/VSCode/Projects/k-machine/models/baseline_hgb.metadata.json), which is a `HistGradientBoostingRegressor` with Poisson loss.

Current saved baseline metrics:

- MAE: `1.8514`
- RMSE: `2.3385`
- R²: `0.1086`
- train rows: `11,644`
- test rows: `2,934`

### UI

The local Flask app currently includes:

- a workbench page for single-matchup prediction
- a daily slate page on the main workbench for full-slate projections
- a dedicated feature tuner page
- multi-model prediction selection
- optional betting-line comparison on single-matchup and slate predictions
- a dismissible auto-refresh status banner
- a top navigation bar shared across pages

### Feature tuner

The feature tuner currently supports:

- grouped feature selection
- model-type selection
- training-window selection
- 80/20 time-based train/test split evaluation
- saving the active spec automatically
- saving named specs as standalone JSON files
- loading previous specs

### Odds and ATS support

The betting-line workflow currently supports:

- live/current and future pitcher strikeout lines through The Odds API
- local line caching in `data/odds/pitcher_strikeout_lines.json`
- cache-first line reuse so the app does not re-request lines unnecessarily
- historical line import through `scripts/import_historical_lines.py`
- paid historical backfill wiring for The Odds API through `scripts/pull_strikeout_lines.py`
- ATS-style grading when lines exist in the local cache

Important limitation:

- The system does not ship with a historical strikeout-line archive.
- ATS coverage for older games depends on cached/imported historical lines.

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
- `scripts/predict_start.py`
  - CLI prediction entry point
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
5. Apply recency weighting during training.
6. Train the selected model type.
7. Evaluate it on a time-ordered holdout split.
8. Save the model artifact and metadata locally.

### Prediction flow

1. Load the local starter table and the selected saved model.
2. Auto-refresh the corpus/model if the local cache is stale.
3. Build a prediction feature row using only data before the cutoff date.
4. Run one or more trained models.
5. If line comparison is enabled:
   - use cached historical lines for past dates
   - use cached live lines if already harvested for current/future dates
   - otherwise request live lines from The Odds API if `ODDS_API_KEY` is available
6. Render the prediction and, if available, line-side/edge information.

### Daily slate flow

1. Pull the MLB schedule and probable starters for the selected day.
2. Set `cutoff_date = game_date - 1 day`.
3. Build feature rows for each listed starter.
4. Run one or more models across the slate.
5. Optionally compare each projection to cached/live strikeout lines.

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

### 3. Run a CLI prediction

Example:

```bash
python scripts/predict_start.py \
  --pitcher "Chris Sale" \
  --team NYM \
  --cutoff-date 2025-09-15 \
  --home-start away \
  --model-type hist_gradient_boosting_poisson \
  --model-type random_forest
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

### 6. Pull daily live strikeout lines manually

```bash
python scripts/pull_strikeout_lines.py
```

Or for a specific date:

```bash
python scripts/pull_strikeout_lines.py --date 2026-03-26 --mode live
```

### 7. Import historical lines manually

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
source .venv/bin/activate
```

Then the UI and line-pull scripts will read `ODDS_API_KEY` automatically from that shell session.

## Daily Line Pull Automation

The line cache is designed so daily line pulls can be run once, saved locally, and reused later by the UI and CLI.

That means:

- if today’s lines were already harvested, the UI will reuse the saved cache
- it will not make an unnecessary live odds request for the same matchup/day

### Recommended Codex automation target

Run this command once per day:

```bash
source .venv/bin/activate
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
source .venv/bin/activate
python scripts/pull_strikeout_lines.py --start-date 2024-03-30 --end-date 2025-09-28 --mode historical
```

## Current Data, Specs, And Artifacts

### Important files

- current implementation status:
  - [docs/implementation_progress.md](/Users/maxxe/VSCode/Projects/k-machine/docs/implementation_progress.md)
- long-form implementation plan:
  - [docs/mlb_pitcher_strikeout_model_plan.md](/Users/maxxe/VSCode/Projects/k-machine/docs/mlb_pitcher_strikeout_model_plan.md)
- current corpus metadata:
  - [outputs/corpus_metadata.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/corpus_metadata.json)
- current starter table:
  - `outputs/starter_game_table.parquet`
- current active feature spec:
  - [feature_specs/active.json](/Users/maxxe/VSCode/Projects/k-machine/feature_specs/active.json)
- saved line cache:
  - `data/odds/pitcher_strikeout_lines.json`

### Saved models

- HistGB Poisson:
  - `models/baseline_hgb.joblib`
  - [models/baseline_hgb.metadata.json](/Users/maxxe/VSCode/Projects/k-machine/models/baseline_hgb.metadata.json)
- Extra Trees:
  - `models/extra_trees.joblib`
  - [models/extra_trees.metadata.json](/Users/maxxe/VSCode/Projects/k-machine/models/extra_trees.metadata.json)
- Random Forest:
  - `models/random_forest.joblib`
  - [models/random_forest.metadata.json](/Users/maxxe/VSCode/Projects/k-machine/models/random_forest.metadata.json)

## Current Limitations

- no packaged desktop app yet
- no in-app API key settings yet
- no full historical strikeout-line archive yet
- ATS metrics remain sparse until historical line coverage improves
- prediction archive and day-level accuracy review are still planned, not built
- lineup, weather, park, and umpire context are still future work

## Recommended Next Use

If you are using the system day to day, the most practical workflow is:

1. `source .venv/bin/activate`
2. run the daily line pull or let your Codex automation run it
3. `python scripts/run_ui.py`
4. use the workbench page for single matchups or slate projections
5. use the feature tuner only when you want to retrain or experiment with the current model setup
