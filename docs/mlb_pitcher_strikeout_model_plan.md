# MLB Pitcher Strikeout Prediction Implementation Plan

## Goal

Build a local machine learning system that predicts how many strikeouts an MLB starting pitcher will record against a selected opponent if they faced that team on the cutoff date.

The system should:

1. Use `pybaseball` as the primary data source.
2. Train on multiple past MLB seasons.
3. Weight recent performance more heavily than older performance.
4. Include opponent strikeout tendencies.
5. Include recent pitcher history against the selected team when it exists within the last 1-2 years.
6. Support both a command-line workflow and an app workflow.
7. Default to treating the current date as the live prediction cutoff.
8. Provide a developer mode that allows historical cutoff dates for backtesting and debugging.

## Recommended Stack

- Data access: `pybaseball`
- Data processing: `pandas`, `numpy`
- Baseline and production-first model: `scikit-learn`
- Candidate model family: gradient-boosted tabular regression, starting with `HistGradientBoostingRegressor`
- Experimental search layer to evaluate later: `H2O AutoML` over the same engineered feature table
- Storage: local parquet and CSV files
- UI options:
  - CLI for direct scripted prediction and testing
  - App UI for user selection of pitcher and opponent team

TensorFlow and PyTorch should be treated as optional later experiments, not the first implementation. This problem is tabular and medium-sized, so `scikit-learn` is the fastest way to get a reliable local system running.

`H2O AutoML` is a viable later experiment for this project because it can search multiple strong tabular model families on regression problems, supports observation weights, and can run Poisson-style count modeling. It should remain an optional experiment path instead of the first production runtime because it introduces an H2O/JVM server lifecycle, a separate model-artifact format, and additional scoring/runtime integration work compared with the current lightweight `scikit-learn` path.

Current implementation note:

- the optional `h2o_automl` family is now wired into the saved-spec registry and prediction runtime through MOJO artifacts
- the first retained H2O spec is `h2o-automl-initial`, trained on the earlier 78-feature phase-1 package with a bounded `last_2_months` window and kept for future ATS review rather than promotion
- the current promoted HistGB default is now a 70-feature package after the phase-2 step-8 larger-corpus ablation demoted the pitcher-vs-opponent feature group
- the phase-2 step-8A handedness track is now implemented as a separate saved-spec experiment; the full 86-feature HistGB candidate won the cross-model holdout sweep but stayed unpromoted because the recent live-like backtest window regressed against the active 70-feature default
- the phase-2 step-13 workload/leash track is now implemented in the corpus and prediction path, but its validation report kept the active default unchanged because all workload variants regressed on the main holdout and none of the new features ranked among the top-20 overall drivers

## Core Modeling Principle

Every training row should represent one historical start by one pitcher against one opponent on one date.

The target should be:

- `strikeouts`: total strikeouts recorded by the starter in that game

Every feature must be computed using only information available before that game date.

## Data Strategy

## 1. Build the base training table

Primary source:

- `pybaseball.statcast()` pitch-level data

Reason:

- It is the cleanest way to derive starter-level rows, pitch-level quality metrics, and opponent context from one consistent source.

For each game:

1. Identify each team’s starting pitcher from the first pitcher appearance for that team in the game.
2. Aggregate that starter’s pitch-level data into one start-level row.
3. Store:
   - game date
   - pitcher ID
   - pitcher name
   - pitcher team
   - opponent team
   - home/away
   - handedness
   - strikeouts
   - batters faced proxy
   - pitches thrown
   - pitch quality and pitch mix summaries

Suggested initial training window:

- 2023 through current date

Current implementation note:

- the local corpus and starter-table workflow now operate from `2023-01-01` forward, with the current saved starter table spanning March 30, 2023 through September 28, 2025

## 2. Use a cutoff-date-first design

The system should always work relative to a `cutoff_date`.

Live mode:

- `cutoff_date = today`

Developer mode:

- `cutoff_date = user-selected historical date`

Rules:

- Training features for a historical start must only use data before that start date.
- Live prediction features must only use data on or before the current date.
- Historical test predictions must only use data on or before the developer-selected cutoff date.

This makes the same pipeline usable for:

- training
- backtesting
- live prediction

## Feature Groups

## 3. Pitcher recent-form features

These should be the strongest baseline features.

Create rolling features over the pitcher’s recent starts:

- strikeouts in last 3 starts
- strikeouts in last 5 starts
- strikeouts per inning in last 3 starts
- strikeouts per inning in last 5 starts
- K rate in last 3 starts
- K rate in last 5 starts
- K-BB rate in last 5 starts
- innings pitched per start in last 3 starts
- innings pitched per start in last 5 starts
- batters faced in last 3 starts
- batters faced in last 5 starts
- pitches thrown in last 3 starts
- pitches thrown in last 5 starts
- previous start strikeouts
- days rest since previous start
- season start count

Reason:

- The pilot feature analysis showed recent strikeout totals, recent pitch counts, and recent bat-missing skill were among the strongest signals.

## 4. Pitcher pitch-quality features

Aggregate the pitcher’s recent pitch-level skill into rolling windows:

- whiff rate
- CSW rate
- zone rate
- first-pitch strike rate
- average release speed
- max release speed
- average spin rate
- pitch-type usage shares
- pitch-type-specific whiff rates if coverage is sufficient

Useful pitch mix shares:

- four-seam share
- sinker/two-seam share
- cutter share
- slider share
- curveball share
- changeup/fork/split share

Reason:

- These features help the model distinguish sustainable strikeout skill from short-term box-score noise.

Add handedness-focused pitcher skill features where coverage is sufficient:

- pitcher strikeout rate versus right-handed batters
- pitcher strikeout rate versus left-handed batters
- pitcher whiff rate versus right-handed batters
- pitcher whiff rate versus left-handed batters
- recent left-handed batter share faced
- recent right-handed batter share faced

These should be tested together with lineup handedness percentages so the model can learn whether a pitcher’s platoon profile matches the expected opposing lineup rather than treating each split in isolation.

## 5. Opponent team strikeout features

These are required.

Pull or derive team strikeout tendencies from recent offensive performance.

Include:

- team strikeout rate overall
- team strikeouts per game over last 5 games
- team strikeouts per game over last 10 games
- team plate appearances over last 5 games
- team K rate over last 5 games
- team K rate over last 10 games
- team whiff rate over last 5 games
- team CSW seen over last 5 games if derivable from pitch-level data
- team strikeout tendency versus right-handed pitchers
- team strikeout tendency versus left-handed pitchers
- team home strikeout rate
- team away strikeout rate
- team home strikeout tendency versus right-handed pitchers
- team home strikeout tendency versus left-handed pitchers
- team away strikeout tendency versus right-handed pitchers
- team away strikeout tendency versus left-handed pitchers

Preferred opponent features:

- `opp_k_rate_overall`
- `opp_k_rate_last_5`
- `opp_k_rate_last_10`
- `opp_k_rate_vs_hand_last_5`
- `opp_k_rate_vs_hand_last_10`
- `opp_strikeouts_last_5`
- `opp_strikeouts_vs_hand_last_5`
- `opp_home_k_rate`
- `opp_away_k_rate`
- `opp_home_k_rate_vs_hand`
- `opp_away_k_rate_vs_hand`

Reason:

- Opposing team strikeout behavior is one of the most important matchup signals and must be present in both training and prediction pipelines.

Current implementation note:

- opponent feature generation now lives in `src/k_machine/features/opponent.py`
- the live and training paths now share last-10 overall and same-hand opponent windows for strikeouts, plate appearances, K rate, whiff rate, CSW rate, first-pitch strike rate, and pitcher-facing K rate
- the promoted HistGB default now also uses targeted home/away opponent K-rate splits plus same-hand variants and the remaining last-10 CSW / first-pitch-strike extensions
- the current validation and candidate-search artifacts for this feature track live in `outputs/opponent_feature_validation.json` and `outputs/opponent_feature_candidate_search.json`, with the validation report now using an ablation-safe baseline so promoted packages still show measurable incremental value

## 6. Pitcher-versus-opponent history features

These should be added to the pitcher context exactly as requested.

Use the pitcher’s recent performances against the selected opponent only if they are recent enough.

Time windows:

- primary: within the last 365 days
- fallback: within the last 730 days

Suggested head-to-head features:

- starts against this team in last 365 days
- starts against this team in last 730 days
- average strikeouts against this team in last 365 days
- average strikeouts against this team in last 730 days
- average K rate against this team in last 365 days
- average K rate against this team in last 730 days
- average pitches thrown against this team in last 365 days
- average batters faced against this team in last 365 days
- most recent strikeouts against this team
- days since last appearance against this team

Rules:

- If no recent head-to-head history exists, leave these features null and let the model fall back to general pitcher and opponent features.
- Do not use very old head-to-head history as if it were equally relevant to recent data.
- If there is only one prior appearance against that team, keep the sample count feature so the model can learn the confidence level.

Current validation note:

- the larger-corpus step-8 ablation now keeps this head-to-head group unpromoted in the active HistGB default, because the current 70-feature package scores better overall without it even though some elite-starter and established-history slices still show localized value

## 7. Season and context features

Include low-cost game context:

- home or away
- month
- league season year
- pitcher handedness
- opponent handedness split context
- days rest

Potential later additions:

- park factor
- weather
- umpire
- projected lineup strikeout rate
- projected lineup left-handed batter share
- projected lineup right-handed batter share
- projected lineup strikeout tendency by handedness

Current implementation note:

- historical training rows now already include lineup-aware batter-versus-pitcher aggregate features based on the actual starting lineup for that game
- live prediction now supports saved projected or confirmed lineups plus historical actual lineups inferred from cached Statcast
- saved specs should remain lineup-agnostic, with confirmed, projected, or historical actual lineups applied automatically whenever available and with lineup usage surfaced in the UI and CLI

Handedness emphasis note:

- treat opponent home/away splits, opponent RHP/LHP splits, pitcher RHH/LHH strikeout splits, and lineup handedness percentages as one connected matchup family
- test these features both individually and in grouped ablations because the value is likely in the interaction between the splits

## Recency Weighting

## 8. Make newer information matter more

The training process should give stronger weight to starts and statistics that are closer to the prediction date.

Use two layers of recency emphasis:

### A. Recency inside feature engineering

Use rolling windows where newer performances naturally dominate because old ones fall out of the window.

Examples:

- last 3 starts
- last 5 starts
- last 10 games for the opponent
- last 365 days for head-to-head history

### B. Recency inside model training

Assign a sample weight to each training row based on how close it is to the training cutoff.

Recommended first implementation:

- exponential decay by age in days

Example:

- `sample_weight = exp(-age_in_days / decay_constant)`

Suggested decay constants to test:

- 45 days
- 75 days
- 120 days

This allows:

- starts closer to the target date to matter more
- older data to remain useful, but with less influence

## Training Data Design

## 9. Multi-year training table

The main training data should span several seasons.

Recommended approach:

1. Pull all regular-season data from 2022 through the current cutoff date.
2. Build one start-level table with the same feature schema for every season.
3. Add:
   - `season`
   - `game_date`
   - `days_from_cutoff`
   - `sample_weight`
4. Exclude rows where the starter’s recent history is too sparse only if the model cannot handle missingness.
5. Prefer models that tolerate missing values.

Recommended split strategy:

1. Train on the earliest period.
2. Validate on a later time block.
3. Test on the most recent holdout block.

Example:

- train: 2022 through 2024-07-31
- validate: 2024-08-01 through 2025-04-30
- test: 2025-05-01 through selected cutoff

Exact ranges should depend on data availability when the final multi-season dataset is built.

## Modeling Plan

## 10. Baseline model

Use:

- `HistGradientBoostingRegressor(loss="poisson")`

Reasons:

- good fit for count prediction
- handles nonlinear feature interactions
- works well on tabular data
- efficient locally
- easy to retrain and compare

Baseline comparisons:

- mean strikeout baseline
- recent-start average baseline
- opponent-adjusted heuristic baseline

Metrics:

- MAE
- RMSE
- R-squared
- calibration by strikeout bucket

## 11. Candidate model comparisons

After the baseline is working, compare:

- `RandomForestRegressor`
- `XGBoost` or `LightGBM` if later added
- `H2O AutoML` as a structured experiment over GBM, GLM, XGBoost, DRF/XRT, and stacked ensembles
- regularized linear model as a simple benchmark

Do not start with a neural network.

Only consider TensorFlow or PyTorch later if:

- lineup-level sequence modeling becomes important
- the project expands to larger multimodal inputs
- a simple tabular model clearly plateaus

If `H2O AutoML` is used, keep these constraints:

- Keep the current Python feature-engineering pipeline as the source of truth and only hand the finished feature table into H2O.
- Preserve recency weighting through an observation-weight column so H2O runs match the current training philosophy.
- Reuse the saved-spec registry fields `runtime_backend` and `artifact_strategy` so H2O experiments can sit on the same leaderboard and promotion surface instead of creating a parallel spec format.
- Treat chronological leakage as a hard blocker:
  - use walk-forward splits or explicit time-based validation and leaderboard frames
  - if cross-validation is used, drive it with a time-aware fold assignment rather than randomized default folds
- Use fixed `max_models`, a fixed seed, and initially exclude deep learning so experiments stay reproducible and aligned with the local tabular use case.
- Only promote an H2O-backed spec if it beats the strongest saved `HistGradientBoostingRegressor` family on the same walk-forward/backtest metrics and the runtime overhead is acceptable for local CLI/UI prediction.

Current implementation note:

- the phase-1 default H2O include-algo set is intentionally narrowed to `GLM, GBM` for local stability, with `XGBoost` disabled and `DeepLearning` excluded
- MOJO export/import is now the chosen artifact strategy for live scoring, and the shared prediction service can reload retained H2O specs without special-case CLI/UI code

## Pipeline Implementation Steps

## 12. Project structure

Recommended local structure:

```text
data/
data/raw/
data/processed/
docs/
models/
outputs/
scripts/
src/
src/data/
src/features/
src/models/
src/predict/
src/ui/
```

## 13. Data ingestion scripts

Create scripts/modules for:

1. Pulling Statcast pitch-level data by month and caching to parquet
2. Building starter-level rows from raw pitch-level data
3. Building rolling pitcher features
4. Building rolling opponent features
5. Building pitcher-vs-opponent recent history features
6. Merging all features into one training table

Each stage should persist local artifacts so reruns do not require full redownloads.

## 14. Feature-generation rules

The feature code should support any arbitrary cutoff date.

Input:

- target game date
- pitcher ID
- opponent team
- cutoff date

Output:

- one row with all pregame features

Important rule:

- the exact same feature code should be used for both historical training rows and live predictions

## 15. Training pipeline

Implement a training script with arguments such as:

```bash
python scripts/train_model.py --start-season 2022 --cutoff-date 2026-03-16 --model hgb
```

The training script should:

1. Build or load the processed training table.
2. Apply time-based train/validation/test splits.
3. Compute sample weights using recency decay.
4. Train the model.
5. Save:
   - fitted model
   - feature list
   - config
   - metrics
   - feature importance report

## 16. Prediction interfaces

There should be both options.

### Option A: CLI

Provide a direct command such as:

```bash
python scripts/predict_start.py --pitcher "Zac Gallen" --team "LAD"
```

Expected behavior:

1. Assume `cutoff_date = today` unless overridden.
2. Resolve the pitcher identity.
3. Resolve the opponent team.
4. Build all pregame features using data on or before the cutoff date.
5. Run the selected saved spec or specs.
6. Return:
   - predicted strikeouts
   - confidence interval or prediction band
   - top feature contributions or summary drivers

Current implementation note:

- the CLI now supports `--spec` for named saved specs, can compare multiple saved specs in one run, and also supports automatic slate mode through `--today` or `--slate-date`

### Option B: App

Provide a local app where the user can:

1. Select a pitcher from a searchable list.
2. Select an opponent team from a dropdown.
3. Optionally change the cutoff date in developer mode.
4. Run one or more saved specs and view the prediction.

Required app behavior:

- default mode assumes today as the cutoff
- developer mode exposes historical cutoff controls
- the model should behave as if the selected pitcher and team are facing each other on the chosen date

Current implementation note:

- the app now has a dedicated Workbench page, a separate Slate page, and a Model Tuner page
- the Model Tuner now saves named specs that bundle model family, feature set, training window, and hyperparameters together
- those named saved specs are now the runtime prediction units used by both the UI and CLI

## 17. Developer mode

Developer mode should exist in both the CLI and the app.

Purpose:

- test historical examples
- debug feature generation
- compare predictions to actual outcomes

Developer mode controls:

- cutoff date
- optional start-season override
- optional decay constant override
- optional saved-spec override

Useful outputs in developer mode:

- full feature row
- sample-weight settings
- recent pitcher history used
- recent opponent history used
- recent pitcher-vs-team history used
- actual historical strikeout result if the matchup already happened after that cutoff

## Evaluation and Backtesting

## 18. Historical matchup testing

Backtest on past starts by pretending the game had not happened yet.

For each historical test start:

1. Set cutoff to the day before the game.
2. build the feature row
3. predict strikeouts
4. compare with actual strikeouts

Track:

- MAE overall
- MAE by pitcher tier
- MAE by opponent team
- error by handedness
- error by home/away split
- error by pitcher-handedness and lineup-handedness bucket
- error by strikeout range bucket
- calibration for 4+, 6+, 8+, 10+ strikeout thresholds

Current implementation note:

- the phase-1 market layer now converts point forecasts into Poisson-based over/under probabilities for common strikeout lines and saved matchup lines
- archive and backtest review now record Brier score, log loss, fair prices, EV, realized edge, and positive-EV recommendation tracking when saved line data exists
- the current local line stores are still empty, so those calibration fields are implemented but not yet populated by real imported line history

## 19. Feature diagnostics

For every training cycle, generate:

- model feature importance
- permutation importance
- univariate correlation summary
- missingness summary
- drift summary between training and recent periods

This should be saved to local reports so feature decisions remain explainable.

## Current Pilot Findings

The current local pilot analysis already supports the first build direction.

Strong early features from the 2024 prototype include:

- recent pitcher strikeouts
- recent batters faced
- recent pitches thrown
- pitcher strikeouts per inning
- pitcher innings pitched per start
- recent whiff rate
- recent CSW rate
- recent average velocity
- recent average spin rate
- opponent recent strikeout totals
- opponent recent K rate
- opponent recent K rate versus pitcher handedness

Weak or lower-priority early features include:

- month
- some first-pitch-strike variants
- some pitch-mix shares without richer context

Existing local prototype files:

- [scripts/strikeout_feature_analysis.py](/Users/maxxe/VSCode/Projects/k-machine/scripts/strikeout_feature_analysis.py)
- [outputs/feature_analysis.csv](/Users/maxxe/VSCode/Projects/k-machine/outputs/feature_analysis.csv)
- [outputs/model_metrics.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/model_metrics.json)

Current implementation note:

- the current active/default saved spec is a 70-feature HistGB Poisson model with holdout `MAE 1.8076`, `RMSE 2.2842`, and `R^2 0.1495`
- the retained step-8A handedness candidate is an 86-feature HistGB Poisson saved spec with holdout `MAE 1.7920`, `RMSE 2.2659`, and `R^2 0.1631`, but it is not the default because the recent live-like backtest window regressed
- the project now also supports Extra Trees, Random Forest, and Poisson GLM inside the saved-spec workflow, plus a broader search script for feature-subset and hyperparameter experiments

## Future Plans

## 20. Daily slate automation

The first phase of this is now partially implemented.

Current implemented behavior:

1. the slate page can auto-load today's slate or the next eligible regular-season/postseason slate within a 30-day lookahead
2. the matchup browser can also be stepped exact-day with previous/next arrows and can stay on no-game dates
3. the page can show probable starters before any projections are run
4. the matchup browser now has a one-click action that runs predictions on the currently viewed slate with the active spec
5. a separate custom slate runner can still project an arbitrary calendar date with selected saved specs
6. the slate UI now shares the same saved-spec runtime model as the workbench and CLI

Implemented now:

1. slate CSV and JSON export from the UI
2. one-click local slate report saves under the output archive
3. warning-state handling for TBD/missing probable starters, doubleheaders, and schedule-source notes

Still planned:

1. archive browsing/review of saved slate outputs inside the app
2. alternate/fallback probable-starter sources

Preferred output options:

- local HTML report
- CSV export
- app dashboard view

For the initial slate implementation:

- the selected game date should drive the workflow
- the prediction cutoff should automatically be set to the day before the selected game date
- the UI should show every probable starter, their opponent, and the projected strikeout total for that slate

## 21. Real-time and near-real-time data

This is also partially implemented now.

Current implemented behavior:

- live MLB schedule pulls are used for slate-page resolution
- probable starters are ingested from the live schedule feed when available
- the app can search forward from today to the next eligible regular-season/postseason slate
- exact-day manual browsing is separate from automatic forward-search behavior

Still planned:

- background refresh while the user remains on the page
- richer handling for late probable-starter changes and TBD cases
- alternate/fallback probable-starter sources if the current schedule feed is incomplete

This may require supplementing `pybaseball` with another source for probable starters if needed.

## 22. Visual presentation upgrades

This is partially implemented now.

Current implemented behavior:

- starting pitcher headshots are shown on the slate page
- team branding is partially represented through team-primary color styling in matchup and prediction views

Still planned:

- team logos
- broader pitcher/team branding treatment
- richer report-display assets outside the current slate page

Display them next to predictions so the slate report is easier to scan.

## 23. Extended roadmap

Later improvements to consider:

- live probable lineup strikeout rates
- batter-level expected lineup composition for future games
- park effects
- weather effects
- umpire effects
- deeper betting-line comparisons beyond the current same-day/next-day gated workflow
- prediction intervals and probability distributions
- top comparable historical starts
- permanent saved line-history accumulation for every pulled or imported strikeout prop line
- ATS leaderboards by saved spec and by edge-to-line bucket

## 24. Prediction archive and accuracy tracking

This is planned only and should not be implemented yet.

Future work should add a local prediction archive that:

1. saves daily slate predictions to a local spreadsheet or tabular file
2. records the date the predictions were generated
3. records the projected strikeout totals for every starter on that slate
4. after the day has passed, automatically compares those predictions to actual strikeout totals
5. computes per-day accuracy summaries
6. exposes a UI feature that lets the user review accuracy on a selected past day

Future work should also add a permanent local strikeout-line history store that:

Current implementation note:

- the permanent raw quote history store, selected-line store, one-time matchup protection, and a first ATS leaderboard page are now implemented
- prediction archive rows, settlement archiving, ROI accounting, and deeper leaderboard drill-downs are still future work

Future work should continue from that base by ensuring the system:

1. saves every pulled or imported line forever rather than treating line data as temporary cache only
2. records pitcher, game, market, source, bookmaker, line value, and pull/import timestamp
3. uses a one-time line selection rule so once a line has been pulled for a pitcher in a game, that matchup is not requested from the provider again
4. grades saved predictions against that saved local line history rather than spending new provider credits later
5. supports ATS leaderboard rollups for:
   - all time
   - last 30 days
   - last 7 days
   - last 1 day
6. groups ATS performance into exact edge buckets:
   - `0.01-0.50`
   - `0.51-1.00`
   - `1.01-2.00`
   - `2.01-4.00`
   - `4.01+`
7. exposes a dedicated saved-spec leaderboard page for ATS performance and sample-size review

Preferred future outputs:

- local spreadsheet or CSV history
- per-day accuracy summary
- model error breakdown by slate
- historical audit trail of projections versus outcomes
- ATS leaderboard by saved spec
- ATS win-rate and ROI breakdown by edge bucket

## 25. Packaged macOS app and DMG distribution

Future work should also support packaging this project as a native-feeling macOS desktop app that can be exported as a `.dmg` and shared with other users.

This should be treated as a packaging and deployment layer on top of the existing local system, not as a separate product with different model logic.

Core product goals for the packaged app:

- ship a desktop app that runs the already-defined feature engineering and prediction workflows locally
- allow each user to provide and manage their own The Odds API key inside the app
- never ship the app with an API key preconfigured
- preserve the same local-first model behavior, cached data, and prediction logic already defined in this plan
- allow a non-technical user to install the app from a `.dmg`, launch it, enter a key, and use the prediction workflows without touching the terminal

Preferred packaging direction:

- keep the Python backend as the core engine
- package the UI as a desktop shell rather than rewriting the product logic
- likely use one of:
  - a lightweight embedded webview wrapper around the local Flask app
  - or a native desktop wrapper that launches the local Python service in the background and renders the interface in an app window

High-level implementation approach:

1. Separate the project into three layers clearly:
   - core data and model engine
   - app service layer
   - desktop shell layer
2. Keep all feature generation, model training, prediction, and odds logic inside the Python core package.
3. Treat the current Flask app as an intermediate delivery layer that can still be used for local web access during development.
4. Add a desktop launcher that:
   - starts the local backend service if it is not already running
   - waits for readiness
   - opens the UI inside a desktop app window
5. Package the full app into a macOS application bundle.
6. Build a signed and distributable `.dmg` around that application bundle once packaging is stable.

Required desktop-app behavior:

- first launch should work without any API key entered
- all model features should still function except odds pulls that require an API key
- if no key is configured, betting-line workflows should remain visible but clearly unavailable until configured
- the app should provide a settings or preferences screen where the user can:
  - paste a The Odds API key
  - validate that key
  - replace the key later
  - clear the key entirely
- the configured key should only apply to that installed copy of the app for that user
- the key should not be embedded in the app binary, repo, config template, installer, or model artifact files

API key storage requirements:

- do not store the key in source code
- do not store the key in bundled static config shipped inside the `.app` or `.dmg`
- do not require users to set shell environment variables once the app is packaged
- store the key per user in an app-managed configuration path or, preferably, in macOS secure credential storage such as Keychain
- if a non-Keychain fallback is needed, keep it outside the application bundle and clearly scoped to the user profile
- key reads should happen at runtime only
- exporting a `.dmg` should not capture any developer machine key that was used during testing

Data and cache storage requirements for the packaged app:

- the application bundle itself should be treated as read-only after install
- all downloaded data, model artifacts, corpus metadata, odds caches, and user specs should live in user-writable app support directories
- the app should create those directories on first launch
- the app should be able to reuse the same cached corpus and odds files between launches
- uninstalling the app bundle should not silently remove user data unless an explicit cleanup workflow is provided

Runtime nuances that must be accounted for:

- auto-refresh and model retraining should still work when new games are available
- daily line-harvest automation should still be callable from inside the packaged app
- if the backend runs as a local embedded service, port conflicts and service lifecycle need to be handled cleanly
- startup should fail gracefully if required write permissions are missing
- the packaged app should surface sync progress and odds-provider errors in the UI rather than only in terminal logs
- logs should be written to a user-accessible application log location for debugging

Build and release requirements:

- create a production packaging target for macOS
- produce a reproducible application bundle from the repo
- wrap that bundle in a `.dmg`
- do not include developer-only caches, raw local test data, or secret values in the release artifact
- document the exact release process so a new version can be rebuilt consistently
- if the app will be shared broadly, plan for code signing and notarization so macOS users can open it without security friction

Versioning and migration requirements:

- user data formats such as feature specs, cached line files, model metadata, and app settings may evolve over time
- the desktop app should include simple migration logic for known schema changes
- a new app version should not silently break older cached data if migration can be done automatically

Testing requirements before packaging:

- clean-machine install test
- first-launch test with no API key configured
- API-key entry and validation test
- prediction workflow test
- daily slate workflow test
- line-comparison workflow test
- cache reuse test across launches
- app update test against an existing user-data directory

This desktop packaging work should happen after the local web app, model workflows, odds cache flows, and prediction archive behaviors are stable enough that the desktop shell can remain thin.

## Immediate Build Order

## 26. Recommended next implementation sequence

1. Refactor the current prototype into reusable `src/` modules.
2. Expand the dataset from the 2024 pilot to a multi-season table.
3. Add recency sample weighting.
4. Add pitcher-vs-opponent recent-history features.
5. Add stronger opponent strikeout-rate features overall, by handedness, and by home/away split.
6. Add pitcher workload-efficiency features such as strikeouts per inning and innings pitched per start.
7. Add pitcher-vs-batter-handedness strikeout splits and test them jointly with lineup handedness percentages.
8. Build the train/save/load model workflow.
9. Build the CLI prediction path.
10. Build the app prediction path with default live cutoff and developer mode.
11. Add historical backtesting utilities.
12. Add daily slate automation and report generation later.
