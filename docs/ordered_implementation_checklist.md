# Ordered Implementation Checklist

This checklist consolidates the highest-priority next actions, the remaining unfinished work from the implementation plan and progress report, and the additional recommended system tweaks identified from the current state of the project.

Source tags:

- `[Next]` = highest-priority follow-up work based on the current state of the app
- `[Plan]` = unfinished work already captured in the original plan or progress report
- `[Recommended]` = new follow-up work that is not yet explicitly in the plan

Implementation rule:

- Each item below is ordered by execution priority, not by original source.
- Each item includes scope, implementation detail, and completion criteria so it can be worked directly as an execution backlog.

## Phase 1: Highest-Leverage Modeling And Evaluation Work

### 1. [Next][Plan] Live lineup ingestion and lineup-aware pregame prediction

- [x] Add a lineup provider abstraction that can pull projected or confirmed starting lineups for upcoming games and normalize batter IDs, handedness, and batting order into a local cache.
  Implementation:
  The new lineup service now supports confirmed upcoming lineups from MLB Stats API boxscores plus manual projected-lineup imports through `scripts/import_lineups.py`, and normalizes them into one matchup-level snapshot shape with ordered batter IDs and batting slots.
- [x] Create a cached lineup store under the existing data layer so lineup snapshots can be reused by both single-matchup and slate prediction flows without repeated external calls.
  Implementation:
  Saved lineup snapshots now persist in `data/lineups/saved_lineups.json` through `src/k_machine/lineups/cache.py`, and the runtime reads from that local store before attempting any new lookup.
- [x] Extend the prediction feature builder so it can populate the `lineup_bvp_*` columns from projected or confirmed lineups before first pitch, while preserving missing-safe behavior when no lineup exists.
  Implementation:
  The prediction runtime now builds lineup BvP overrides from cached raw Statcast batter-vs-pitcher history, using saved projected or confirmed lineups for future games and historical actual lineups inferred from the raw cache for completed games.
- [x] Keep runtime behavior lineup-agnostic at the spec level so every saved spec can use lineup-dependent features when a lineup is present and fall back cleanly when no lineup is available.
  Implementation:
  Saved specs no longer carry a separate lineup mode. The runtime now applies confirmed, projected, or historical actual lineups automatically whenever lineup data exists, and otherwise uses the same missing-safe feature path for every spec.
- [x] Add UI and CLI indicators showing whether a projection used lineup-enhanced features or fell back to non-lineup mode.
  Implementation:
  Workbench, slate, and CLI prediction outputs now expose lineup source, lineup status, and the number of populated lineup features for each spec result.
- [x] Run controlled evaluations comparing the same saved spec family with and without lineup features to measure incremental value before promoting a lineup-driven default.
  Implementation:
  `scripts/evaluate_lineup_modes.py` now compares the same model family with lineup-backed features available versus the automatic no-lineup fallback path and writes a comparison JSON for promotion decisions.

Completion criteria:

- Pregame predictions can use lineup-aware batter-vs-pitcher features when lineup data exists.
- The system clearly distinguishes lineup-backed projections from fallback projections.
- Every saved spec uses the same lineup-aware runtime behavior automatically.

### 2. [Next][Plan] Historical backtesting workflow around arbitrary cutoff dates

- [x] Build a reusable backtest service that replays historical starts with `cutoff_date = game_date - 1 day` and runs the exact same prediction path used for live forecasts.
  Implementation:
  `src/k_machine/backtest/service.py` now replays historical starter rows directly through `predict_matchup(...)`, preserving the live feature-build, lineup-resolution, and saved-spec runtime behavior. First-career starts now pass pitcher team/hand context through the shared prediction path and use a cold-start feature row instead of failing the replay.
- [x] Support backtests for both individual matchups and date-range batches so saved specs can be evaluated on realistic historical slices.
  Implementation:
  The backtest service accepts single-matchup slices through pitcher and team filters or full date-range batches across the historical starter table, and the CLI and Flask UI both expose that same range-based workflow.
- [x] Store per-row backtest outputs including predicted strikeouts, actual strikeouts, selected spec, feature snapshot metadata, and any line-comparison context.
  Implementation:
  Backtest rows now persist stable row IDs, matchup metadata, projections, actual strikeouts, error fields, bucket labels, lineup metadata, feature snapshot metadata, and saved line-comparison context into JSON and CSV bundles under `outputs/backtests/`.
- [x] Add summary reporting for MAE, RMSE, R², bucket accuracy, and over/under performance by spec, team, pitcher, and date range.
  Implementation:
  Backtest summaries now compute overall and grouped rollups for MAE, RMSE, R², mean signed error, bucket accuracy, line coverage, and ATS record by spec, opponent team, pitcher team, pitcher, and game date.
- [x] Expose the backtest workflow through CLI first, then add an app-facing backtest screen or developer-mode UI.
  Implementation:
  The workflow is now available in `scripts/run_backtest.py` and in the Flask UI through a dedicated `Backtests` page with saved-spec selection, range filters, and one-click report saving.

Completion criteria:

- Any saved spec can be replayed over an arbitrary historical window without code changes.
- Backtest outputs are persisted and reusable for model comparison and regression checks.

### 3. [Next][Plan] Prediction archive and day-level accuracy review

- [x] Add a durable prediction archive schema that stores every saved projection row, including timestamp, spec name, inputs, outputs, line context, and eventual actual result.
  Implementation:
  Archived prediction rows now persist in `data/predictions/prediction_archive.json` through `src/k_machine/archive/service.py`, with request timestamps, prediction kind, matchup inputs, saved-spec metadata, feature snapshots, lineup context, line context, and settlement fields.
- [x] Add a permanent line-history store that saves every strikeout line ever pulled or imported, keyed by game, pitcher, market, source, bookmaker, and pull timestamp, and never deletes historical rows.
  Implementation:
  Raw quote history now lives in `data/odds/pitcher_strikeout_line_history.json`, with matchup-level selected lines in `data/odds/selected_strikeout_lines.json`. New provider pulls and imported files append into the permanent stores through `src/k_machine/odds/cache.py`, while preserving the existing mutable quote cache for fast lookup.
- [x] Enforce a one-time line-selection policy for live provider pulls:
  - once a line has been pulled and saved for a given pitcher/game/market combination, the system must not attempt to pull that same matchup again from the provider.
  - future grading and leaderboard work must use the saved local line history only, not a fresh provider request.
  Implementation:
  The odds service now checks the saved selected-line store before any live or historical provider request and skips already-saved matchups even when force-refresh style flags are present, protecting API credits.
- [x] Write archive rows automatically for single-matchup and slate predictions.
  Implementation:
  UI and CLI prediction flows now append archive rows automatically for single-matchup and slate requests through `src/k_machine/archive/service.py`, while keeping developer-mode single-matchup runs out of the operational archive.
- [x] Add settlement logic that revisits archived predictions after games complete and attaches actual strikeouts, line outcome, and edge realization.
  Implementation:
  Archive settlement now reuses the local starter table plus the saved selected-line store to backfill actual strikeouts, prediction error, ATS result, and realized edge for completed games without issuing new provider requests.
- [x] Build daily and range-based reports that summarize prediction quality by spec, by slate, and by market context.
  Implementation:
  `scripts/review_prediction_archive.py` and the archive review UI now generate filtered daily/range summaries, recent-window summaries, slate-date summaries, and edge-bucket market-context rollups, and can save JSON/CSV review bundles under `outputs/prediction_reviews/`.
- [x] Add ATS bucketing for exact edge ranges:
  - `0.01-0.50`
  - `0.51-1.00`
  - `1.01-2.00`
  - `2.01-4.00`
  - `4.01+`
- [x] Add leaderboard rollups for each saved spec across:
  - all time
  - last 30 days
  - last 7 days
  - last 1 day
- [x] Create a dedicated ATS leaderboard page that ranks saved specs by bucketed win rate, ROI, sample size, and settled over/under performance from the permanent local line database.
  Implementation:
  The first iteration is now exposed in the Flask UI as `ATS Leaderboard`, driven from `src/k_machine/odds/leaderboard.py`. It grades all saved specs against the permanent selected-line store and reports all-time, 30-day, 7-day, and 1-day ATS summaries plus exact edge-bucket performance.
- [x] Add a UI review page so archived predictions can be filtered by date, pitcher, team, or spec.
  Implementation:
  The Flask app now exposes a dedicated `Archive` page with date, pitcher, team, and spec filters, recent 7/30/100-prediction windows, row-level settlement review, and one-click saved review reports.

Completion criteria:

- The app can answer “how has this spec performed over the last 7, 30, or 100 predictions?” from local archived data.
- Archived rows become the foundation for both model QA and betting QA.
- Every pulled line is retained permanently in a local database and is reused for future grading instead of re-consuming provider credits.

### 4. [Next][Plan] Slate workflow hardening for operational use

- [x] Add explicit handling for `TBD`, missing probable starters, scratched pitchers, doubleheaders, and late slate changes.
  Implementation:
  Slate matchups and projection rows now carry structured warning metadata derived from missing/TBD probable starters, starter notes from the schedule feed, disruptive game statuses, and doubleheader indicators. Those warnings flow through both preview and projection output instead of failing silently.
- [x] Add warnings on matchup cards and result rows when projections were made against incomplete or unstable schedule/starter data.
  Implementation:
  The slate UI now shows warning pills on matchup cards and projection rows, plus banner-level warning counts for the overall slate view.
- [x] Add export options for the projected slate, at minimum CSV and JSON, with stable row identifiers and save timestamps.
  Implementation:
  The slate page now exposes CSV and JSON export actions backed by `src/k_machine/slate/reporting.py`, and exported rows include stable `row_id` values and report save timestamps.
- [x] Add one-click saved report generation for the currently viewed slate so a daily output can be archived or reviewed later.
  Implementation:
  A `Save Report` action now writes both JSON and CSV copies of the active slate into `outputs/slate_reports/<selected_date>/`.
- [x] Add source freshness metadata to slate pages so the user can see when the schedule and probable starters were last refreshed.
  Implementation:
  Slate preview and projection payloads now expose `source_refreshed_at` metadata from the MLB schedule/probable-starter fetch, and the UI surfaces the refreshed time directly.

Completion criteria:

- The slate workflow fails gracefully instead of silently producing weak or ambiguous projections.
- Daily slate outputs can be exported and revisited later.

### 5. [Next][Plan] Opponent feature expansion and validation

- [x] Add last-10 overall and versus-handedness strikeout features for opponents, including strikeouts, plate appearances, K rate, whiff rate, and pitcher-facing K rate.
  Implementation:
  `src/k_machine/features/opponent.py` now computes shared opponent windows for both corpus augmentation and live prediction, including last-10 overall and same-hand strikeouts, plate appearances, K rate, whiff rate, CSW rate, first-pitch strike rate, and pitcher-facing K rate.
- [x] Add opponent home/away strikeout splits, including overall K rate plus versus-handedness variants where sample coverage is strong enough.
  Implementation:
  The new opponent module now adds prior home and away split snapshots with overall and versus-handedness K rates, gated behind minimum prior-game coverage before a split rate is exposed.
- [x] Refactor opponent feature generation into a dedicated module so feature logic is easier to test and extend.
  Implementation:
  Opponent feature logic now lives in `src/k_machine/features/opponent.py`, and both `src/k_machine/data/corpus.py` and `src/k_machine/features/baseline.py` call that shared module instead of maintaining separate rolling-opponent implementations.
- [x] Add validation slices that measure whether longer windows help overall or only in specific matchups, home/away contexts, or parts of the season.
  Implementation:
  `scripts/validate_opponent_features.py` now writes `outputs/opponent_feature_validation.json`, using an ablation-safe comparison between a saved-spec anchor and a candidate opponent-feature package across overall, home/away, handedness, location-by-hand, season-segment, and readiness slices. The current `last10_extensions` report compares a 68-feature ablated baseline to the promoted 78-feature default and improves holdout from `MAE 1.8132 / RMSE 2.2911` to `MAE 1.8111 / RMSE 2.2891`.
- [x] Rerun the tuner and search workflow with the richer opponent feature pool and compare promoted specs against the current tuned HistGB default.
  Implementation:
  `scripts/search_opponent_feature_candidates.py` now reruns a targeted saved-spec search around the tuned HistGB default and writes `outputs/opponent_feature_candidate_search.json`. This phase initially promoted a 78-feature HistGB mix that added last-10 CSW and first-pitch-strike features on top of the prior targeted package, improving holdout to `MAE 1.8111 / RMSE 2.2891`. Phase 2 step 8 later removed the pitcher-vs-opponent subgroup after a larger-corpus ablation, leaving the current active/default HistGB spec at 70 features while preserving the richer opponent windows introduced here.

Completion criteria:

- Opponent context includes both short and medium windows plus home/away and pitcher-handedness split views.
- The value of added opponent features is measured, not assumed.

### 6. [Next][Plan][Recommended] Model Tuner expansion into a real experiment system

- [x] Add walk-forward cross-validation support so saved specs are ranked on multiple time splits instead of only one 80/20 split.
  Implementation:
  `src/k_machine/models/training.py` now records a four-split walk-forward summary alongside the existing holdout slice, and both saved-spec metadata and the model-tuner result card surface those walk-forward metrics. The saved active/default HistGB artifact was retrained under this flow and now records `walk_forward MAE 1.8277 / RMSE 2.2883 / R² 0.1538`.
- [x] Add decay-constant tuning to the tuner and search workflow, including support for testing more than one recency schedule per model family.
  Implementation:
  The model tuner now exposes a `Decay Days` control, `src/k_machine/models/optimization.py` can evaluate more than one decay schedule per search run, and `scripts/tune_strikeout_models.py` now accepts repeated `--decay-days` flags so broader searches can compare multiple recency schedules in one pass.
- [x] Add a spec leaderboard that stores run date, metrics, feature count, training window, hyperparameters, and promotion status.
  Implementation:
  Saved specs are now normalized into an experiment-registry view in `src/k_machine/tuning/specs.py` and rendered in `src/k_machine/ui/templates/tuner.html` with saved date, walk-forward and holdout metrics, feature count, training window, decay setting, hyperparameters, and explicit promotion status.
- [x] Add spec comparison views showing metrics deltas, parameter diffs, and feature diffs between two saved specs.
  Implementation:
  `compare_specs(...)` in `src/k_machine/tuning/specs.py` now powers a dedicated compare form on the Model Tuner page, showing metric deltas plus parameter and feature-set differences between any two saved specs.
- [x] Add rollback/promotion workflows so a saved spec can be promoted to active without retraining when the artifact already exists.
  Implementation:
  `promote_spec(...)` now copies an already-trained saved artifact into the active spec slot, preserves the saved-spec metadata, stamps `promoted_from` and `promoted_at`, and the Model Tuner now exposes a `Promote` action for trained saved specs.
- [x] Add richer experiment metadata such as user notes, rationale, and model family tags.
  Implementation:
  Saved specs now carry freeform notes, rationale, and tag lists, and the spec schema also reserves `runtime_backend` and `artifact_strategy` fields so the future H2O experiment track can reuse the same registry/promotion surface.

Completion criteria:

- The Model Tuner can be used to run, compare, rank, and promote experiments without manual file inspection.
- Saved specs become a managed experiment registry instead of a loose directory of JSON files.

### 6A. [Recommended] H2O AutoML experiment track for count regression

Current consideration already in place:

- Saved-spec metadata now includes generic `runtime_backend` and `artifact_strategy` fields, and the experiment leaderboard/promotion flow already reads those fields without assuming every future backend will remain pure scikit-learn joblib forever.

- [x] Add an optional H2O training adapter that consumes the existing engineered starter table and selected feature list without duplicating feature logic inside H2O.
  Implementation:
  `src/k_machine/models/h2o_backend.py` now trains `h2o_automl` runs directly from the existing engineered pandas frame, and the shared experiment/prediction services load the backend through generic `runtime_backend` and `artifact_strategy` metadata instead of branching the feature pipeline.
- [x] Keep evaluation time-safe by using walk-forward splits or explicit validation and leaderboard frames with `nfolds = 0`, or by supplying a time-based `fold_column`; do not rely on randomized default folds for chronological data.
  Implementation:
  The H2O adapter now trains with `nfolds = 0` and an explicit chronological leaderboard split, while the outer experiment system continues to record the same holdout and four-split walk-forward summaries used by the scikit-learn families.
- [x] Pass the existing recency sample weights through an H2O observation-weight column so AutoML experiments preserve the current recency emphasis.
  Implementation:
  The H2O backend now forwards recency weights through `__sample_weight`, normalizing them before H2O ingestion so relative recency emphasis is preserved without collapsing the effective row count.
- [x] Limit the first H2O experiment set to tabular/count-friendly algorithms such as GBM, GLM, XGBoost, and stacked ensembles, and exclude deep learning unless later evidence justifies the extra complexity.
  Implementation:
  The phase-1 H2O defaults are intentionally narrowed to the stable `GLM, GBM` subset, with `XGBoost` disabled at JVM startup and `DeepLearning` excluded from the adapter.
- [x] Decide on artifact strategy before any promotion: use H2O binary models only for local experiments, or add MOJO export/import plus a runtime scoring adapter for live CLI/UI prediction.
  Implementation:
  The H2O path now uses MOJO export/import. Named-spec artifacts write to `models/specs/*.mojo.zip`, `load_model_bundle(...)` reloads them through `h2o.import_mojo(...)`, and `predict_matchup(...)` scores them through the same runtime path used by the UI and CLI.
- [x] Promote an H2O-backed spec only if it beats the current tuned HistGB default on walk-forward, backtest, and ATS-style evaluation while keeping local runtime overhead acceptable.
  Implementation:
  The first retained H2O spec is [feature_specs/h2o-automl-initial.json](/Users/maxxe/VSCode/Projects/k-machine/feature_specs/h2o-automl-initial.json), backed by [models/specs/h2o-automl-initial.mojo.zip](/Users/maxxe/VSCode/Projects/k-machine/models/specs/h2o-automl-initial.mojo.zip) and [outputs/h2o_automl_step6a.json](/Users/maxxe/VSCode/Projects/k-machine/outputs/h2o_automl_step6a.json). It is intentionally kept as a saved experiment, not promoted, because ATS evidence is not available yet and the active HistGB default remains stronger on the current global benchmark.

Completion criteria:

- H2O AutoML can be run repeatably against the existing feature table as an optional experiment path.
- Any promoted H2O spec has a documented artifact and scoring path and has cleared time-safe backtesting against the current default family.

### 7. [Next][Recommended] Market-oriented probability and calibration layer

- [x] Add a probability output layer that converts point forecasts into probabilities of clearing common strikeout lines.
  Implementation:
  `src/k_machine/odds/market.py` now converts point forecasts into Poisson-based over/under probabilities, fair prices, and common-line probability tables. `predict_matchup(...)` now returns `common_line_probabilities`, and line comparisons now include line-clear probabilities alongside the existing edge call.
- [x] Evaluate calibration for over/under markets using archived or backtested line data.
  Implementation:
  Archive, backtest, and holdout-line evaluation now route through the shared market summarizer, which records Brier score, log loss, over-rate calibration buckets, and positive-EV recommendation results whenever saved line data exists. The current local line stores are still empty, so the new calibration fields are structurally present but local real-data coverage remains `0` until lines are imported or harvested.
- [x] Add fair-odds and expected-value calculations for common book pricing.
  Implementation:
  Line comparisons now include best-market implied probabilities, fair over/under American prices, and per-side expected value using the saved line and saved bookmaker prices for that matchup.
- [x] Track realized edge by spec in archived prediction summaries using the single saved line chosen at first pull/import time.
  Implementation:
  Archive and backtest rows now persist realized edge, over/under probabilities, positive-EV recommendation state, recommendation outcome, and recommendation ROI derived from the single saved selected line for each matchup.
- [x] Expose market-specific metrics in training and backtest reports so profitable behavior can be optimized directly rather than inferred from MAE alone.
  Implementation:
  Training holdout ATS payloads now include a `market` section, while archive/backtest summaries and exports now expose market rows, calibration rows, Brier score, log loss, positive-EV counts, average EV, recommended-bet ROI, and calibration buckets.

Completion criteria:

- The system can answer “what is the probability this pitcher clears 5.5 Ks?” rather than only returning a point estimate.
- Betting-oriented QA becomes first-class.

## Phase 2: Feature Validation, Diagnostics, And Model Reliability

### 8. [Plan] Validate pitcher-versus-opponent features on the larger corpus

- [x] Run ablation testing with and without pitcher-vs-team features.
  Implementation:
  `scripts/validate_pitcher_vs_opponent_features.py` now writes `outputs/pitcher_vs_opponent_feature_validation.json`, comparing four packages on the full 2023-2025 regular-season corpus: no pitcher-vs-opponent features, counts-and-recency only, the raw average package, and a shrinkage-replacement package.
- [x] Break out gains or losses by repeat-division matchups, elite starters, and small-sample opponents.
  Implementation:
  The new validation report now slices every non-reference package against the prior raw package across repeat-division vs cross-division matchups, elite vs non-elite starters using the top-quartile `pitcher_k_rate_last_10` threshold, small-sample opponent history (`< 2` prior starts in the last 730 days), and exact prior-start buckets.
- [x] Decide whether some pitcher-vs-team features should be demoted, regularized, or replaced by shrinkage-based variants.
  Implementation:
  On the current holdout, the 70-feature `no_pitcher_vs_opponent` package wins at `MAE 1.8076 / RMSE 2.2842`, ahead of `counts_and_recency_only` (`1.8086 / 2.2855`), the prior raw package (`1.8111 / 2.2891`), and the shrinkage replacement (`1.8115 / 2.2867`). The active/default HistGB artifacts in `feature_specs/active.json` and the paired active model metadata were refreshed to remove the entire pitcher-vs-opponent package. The shrinkage features remain in the catalog as unpromoted diagnostics for later reuse, and a later step-8A experiment reused the same saved-spec slot for a separate handedness-track candidate.

### 8A. [Recommended] Handedness and lineup-composition feature validation

- [x] Add pitcher-vs-right-handed-batter and pitcher-vs-left-handed-batter strikeout-rate features to the training and prediction feature builders.
  Implementation:
  `src/k_machine/data/corpus.py`, `src/k_machine/features/baseline.py`, and `src/k_machine/lineups/service.py` now carry pitcher-vs-LHH/RHH source columns through the corpus build, rolling feature augmentation, and live prediction path, exposing `pitcher_k_rate_vs_lhh_last_5`, `pitcher_k_rate_vs_rhh_last_5`, `pitcher_pas_vs_lhh_last_5`, and `pitcher_pas_vs_rhh_last_5` in both historical training rows and runtime feature snapshots.
- [x] Add lineup handedness composition features such as projected left-handed batter share, right-handed batter share, and handedness-specific lineup strikeout tendency.
  Implementation:
  The lineup feature builders now add `lineup_lefty_share`, `lineup_righty_share`, pitcher-hand history counts, and handedness-specific batter strikeout tendency features over 365-day and 730-day windows for both historical and live lineup contexts.
- [x] Evaluate grouped matchup features that combine opponent home/away splits, opponent RHP/LHP splits, pitcher RHH/LHH strikeout splits, and lineup handedness percentages.
  Implementation:
  The handedness track now includes grouped matchup features such as `opp_location_k_rate_vs_hand` and `matchup_weighted_pitcher_k_rate_last_5`, and `scripts/validate_handedness_feature_track.py` compares four HistGB packages plus a cross-model sweep over `hist_gradient_boosting_poisson`, `extra_trees`, `random_forest`, `poisson_glm`, and `h2o_automl`.
- [x] Save ablation and slice reports showing whether these handedness-focused features improve overall MAE, handedness-specific error, and live-like backtest performance.
  Implementation:
  `scripts/validate_handedness_feature_track.py` writes `outputs/handedness_feature_validation.json`, including overall package metrics plus slice reports by pitcher hand, lineup handedness bucket, lineup hand-history availability, and weighted pitcher-hand readiness. The winning holdout candidate is the 86-feature `full_handedness_track` HistGB package at `MAE 1.7920 / RMSE 2.2659 / R² 0.1631`, but a live-like replay from `2025-09-01` through `2025-09-28` kept the active/default spec in place after it beat the saved candidate `MAE 1.7478 vs 2.0023`, `RMSE 2.1989 vs 2.4494`, and `bucket_accuracy 0.3481 vs 0.3112`.

Completion criteria:

- The project has an explicit, tested handedness-focused feature track instead of treating platoon context as a minor add-on.
- Promotion decisions for handedness features are based on ablation and backtest evidence.

### 9. [Plan] Add recurring feature diagnostics to every training cycle

- [ ] Save feature importance, permutation importance, missingness, and drift reports as training artifacts.
- [ ] Add comparisons between full-history and recent-period data distributions so changing league environments are visible.
- [ ] Flag suspicious feature shifts or possible leakage automatically before a model is promoted.

### 10. [Recommended] Add data-quality and leakage checks

- [ ] Add corpus validation tests for duplicate starts, impossible dates, missing IDs, and home/away mismatches.
- [ ] Add feature-generation assertions that prevent post-cutoff data leakage into historical rows.
- [ ] Fail training early when core columns or expected date relationships are broken.

### 11. [Recommended] Add live-safe and lineup-confirmed spec governance

- [ ] Add explicit metadata in saved specs declaring whether lineup features are optional, preferred, or required.
- [ ] Prevent a spec that requires lineup data from being silently used without lineup context.
- [ ] Surface that governance in the UI and CLI so spec behavior is obvious to the operator.

### 12. [Recommended] Add ensemble support across saved specs

- [ ] Add a simple ensemble layer that can average or weighted-average multiple saved specs.
- [ ] Compare ensemble outputs against single-spec outputs in backtests and archive summaries.
- [ ] Promote ensemble use only if it improves both error metrics and market calibration.

### 13. [Recommended] Add pitcher workload and leash proxies

- [x] Add rolling strikeouts-per-inning and innings-pitched-per-start features.
  Implementation:
  `src/k_machine/data/corpus.py` now derives `outs_recorded`, `innings_pitched`, and `strikeouts_per_inning` from the pitch-level starter outing, while `src/k_machine/features/baseline.py` turns those into rolling workload features such as `pitcher_innings_pitched_last_5` and `pitcher_strikeouts_per_inning_last_5` for both historical and live prediction paths.
- [x] Add rolling innings, pitch ceiling, removal timing, and recent workload stress indicators.
  Implementation:
  The step-13 workload track also adds `pitcher_pitches_per_inning_last_5`, `pitcher_pitches_per_batter_last_5`, `pitcher_last_inning_reached_last_5`, `pitcher_max_pitches_last_5`, `pitcher_removed_mid_inning_rate_last_5`, and `pitcher_workload_stress_last_3`, with source outing columns derived from the starter corpus rebuild.
- [x] Estimate “manager leash” or expected outing length from recent usage and game context.
  Implementation:
  `src/k_machine/features/baseline.py` now computes `pitcher_expected_outs_last_5`, a pregame heuristic based on recent innings, pitch average, pitch ceiling, recent rest, mid-inning removals, and current home/away context.
- [x] Test whether leash-aware features improve strikeout forecasts for mid-tier starters more than ace starters.
  Implementation:
  `scripts/validate_workload_leash_features.py` now writes `outputs/workload_leash_feature_validation.json`, comparing the active 70-feature HistGB default against `workload_efficiency_only`, `leash_context_only`, and the full 79-feature workload track. None of the workload packages beat the current default on the main holdout: baseline stays best at `MAE 1.8076 / RMSE 2.2842`, while the full workload track slips to `MAE 1.8109 / RMSE 2.2879`. The mid-tier-vs-ace slice shows the leash-only package is slightly less harmful for mid-tier starters than for aces, but it still regresses both groups (`mid_tier MAE -0.0028`, `ace MAE -0.0054` versus baseline), so the features remain implemented but unpromoted.

## Phase 3: User-Facing Analysis And Workflow Enhancements

### 14. [Plan] Richer developer mode and prediction-driver explanations

- [ ] Expand developer mode outputs to show the exact history slices used for pitcher, opponent, and pitcher-vs-opponent features.
- [ ] Add app-level developer mode controls for deeper inspection and historical debugging.
- [ ] Add human-readable explanation panels describing the strongest factors behind a prediction.
- [ ] Add confidence band or prediction interval outputs so users can judge uncertainty.

### 15. [Plan] Saved prediction archives and review UI

- [ ] Add a dedicated page for archived predictions and results.
- [ ] Support filtering by date, pitcher, opponent, spec, and whether line comparison was enabled.
- [ ] Show trend summaries and recent win/loss streaks by spec once archive volume grows.

### 16. [Plan] Visual presentation upgrades

- [ ] Add team logos and richer team branding where it improves scan speed without clutter.
- [ ] Improve result-card and slate-row visual hierarchy for easier at-a-glance comparison.
- [ ] Extend current headshot and color styling into report/export outputs where useful.

### 17. [Plan] Background refresh and alternate probable-starter sourcing

- [ ] Add optional background refresh for the slate page while it remains open.
- [ ] Add one fallback source for probable starters if the current MLB schedule feed is incomplete.
- [ ] Compare source disagreements and surface them clearly when starter certainty is low.

### 18. [Recommended] Automated daily tuning and reporting workflow

- [ ] Add a scheduled workflow that rebuilds the corpus if needed, runs lightweight tuning, and generates a daily model-status report.
- [ ] Include warnings when the active spec has fallen behind the best recent saved spec.
- [ ] Keep the automation read-mostly by default and require explicit promotion before replacing the active spec.

## Phase 4: Longer-Horizon Model And Data Expansions

### 19. [Plan][Recommended] Park, weather, and umpire context

- [ ] Add park factors, weather context, and umpire assignment data once lineup work is stable.
- [ ] Keep these features modular so they can be turned on or off for ablation testing.
- [ ] Evaluate whether these features help only same-day forecasts or also historical backtests.

### 20. [Recommended] Market-aware training and reporting improvements

- [ ] Add edge-bucket reporting for the permanent ATS bands `0.01-0.50`, `0.51-1.00`, `1.01-2.00`, `2.01-4.00`, and `4.01+` to all saved model metadata and archive summaries.
- [ ] Add line-availability diagnostics so the system can distinguish “no saved line exists” from “prediction not yet settled.”
- [ ] Compare model behavior by line size, book count, and juice context.
- [ ] Use these reports to choose between specs when MAE differences are small but market behavior differs.

### 21. [Plan] Prediction intervals, calibration, and threshold reporting

- [ ] Add bucketed calibration reporting for 4+, 6+, 8+, and 10+ strikeout thresholds.
- [ ] Add threshold-based accuracy tables for commonly bet lines.
- [ ] Store interval and threshold outputs in both backtests and live archives.

## Phase 5: Packaging And Productization

### 22. [Plan] Desktop packaging and DMG delivery

- [ ] Separate the project cleanly into core engine, app service layer, and desktop shell layer.
- [ ] Add packaged-app settings for API-key management without relying on shell environment variables.
- [ ] Move user data, cached corpora, model artifacts, and saved specs into user-writable app-support directories.
- [ ] Add migration logic for specs, metadata, and cache files so app upgrades do not break prior data.
- [ ] Build reproducible macOS packaging, signing, notarization, and release documentation.
- [ ] Run clean-machine install tests, upgrade tests, cache reuse tests, and odds-key configuration tests before any distribution.

Completion criteria:

- The desktop app remains a thin delivery layer around the existing Python engine.
- Packaging does not fork the model logic or create a second product path.

## Suggested Execution Order

Use the checklist in this order unless a dependency forces a change:

1. Lineup ingestion and lineup-safe spec handling
2. Historical backtesting
3. Prediction archive and review
4. Slate hardening and export
5. Opponent feature expansion
6. Model Tuner and experiment system upgrades
7. Probability/calibration layer
8. Diagnostics, QA, and ensemble/workload enhancements
9. Presentation, refresh, and workflow polish
10. Park/weather/umpire and market-aware model evaluation
11. Desktop packaging
