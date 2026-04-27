# Leaderboard Sync Performance Plan

## Current Findings

- The H2O saved spec was a discrete per-page slowdown.
  - Direct `load_model_bundle(...)` profiling showed normal sklearn specs load in about `0.004s` to `0.012s` each.
  - The `h2o-automl-initial` bundle stalled at load time and then failed after about `1.65s` because it has to start H2O/Java.
  - This model is not a good fit for normal leaderboard page loads.
- A foundational cache-reuse bug was causing repeated backfill work.
  - Saved leaderboard backfill rows were mostly stored with lineup status `historical_actual`.
  - Reuse logic only accepted `projected` and `confirmed`, so the leaderboard kept treating those saved backfills as missing and recomputing them.
  - After fixing that reuse logic, the measured missing settled spec-matchups dropped from roughly `3,808` to `102` for the non-H2O leaderboard stack.
- The remaining leaderboard latency is still mostly foundational.
  - With H2O excluded, model loading is about `0.10s` total.
  - A no-op backfill scan is still about `9.5s`.
  - `collect_ats_evaluation_rows(...)` is about `6.6s`.
  - `build_ats_leaderboard(...)` with precomputed evaluation rows is still about `22.6s`.

## Root Causes Still Open

### 1. Expensive actual-result lookup path

- `lookup_actual_strikeouts(...)` filters the full starter dataframe for each saved line independently.
- The leaderboard currently repeats that dataframe scan for every selected line whenever it rebuilds evaluation rows.

### 2. Repeated market-probability recomputation

- `build_ats_leaderboard(...)` calls `compare_prediction_to_line(...)` for:
  - the consensus saved line
  - every bookmaker line under that matchup
  - every tracked spec
- The current selected-line store has about `350` settled lines, `17` tracked specs, and an average of about `6.6` bookmaker quotes per line.
- That means the leaderboard is doing on the order of `45,000` Poisson market evaluations per render.
- Those evaluations are repeated even when the archived prediction and line information are already stable.

### 3. Page-load backfill scan still iterates across the full settled-line universe

- The current backfill helper still loops every settled saved line against every tracked spec to determine whether anything is missing.
- Even after reuse is fixed, a page with nothing new to backfill still pays this full scan cost.

## Fix Plan

### Phase 1. Cheap result lookup

- Build a one-pass matchup-to-actual-strikeouts index from `starts`.
- Replace repeated `lookup_actual_strikeouts(...)` dataframe filtering inside leaderboard evaluation with direct dict lookups.
- Reuse the same precomputed evaluation rows for both the line-database summary and the leaderboard body during a single request.

### Phase 2. Cache market comparisons

- Add an in-request cache for leaderboard line comparisons keyed by:
  - `predicted_strikeouts`
  - line value
  - over/under prices when they matter
  - actual strikeouts
- Reuse cached bookmaker comparison results across specs whenever the same prediction/line tuple appears.
- Avoid rebuilding the full market summary when only the ATS side/outcome is needed for a downstream summary path.

### Phase 3. Stop scanning all historical rows on every page load

- Add a durable leaderboard backfill index keyed by `(matchup_id, spec_name)` or derive it once from the archive and persist the latest reusable row ids.
- Use that index to short-circuit the backfill helper before it walks every settled line against every tracked spec.
- Keep page-load backfill only for genuinely missing settled rows; everything else should be a constant-time existence check.

### Phase 4. Optional leaderboard snapshot cache

- If Phases 1 through 3 are still not enough, add a cached leaderboard artifact keyed by:
  - archive file mtime or hash
  - selected-lines file mtime or hash
  - tracked spec set
- Normal page loads can reuse the snapshot when none of those inputs changed.
- Sync and training actions would invalidate it explicitly.

## Recommended Order

1. Implement the actual-result index.
2. Add cached market comparisons inside `build_ats_leaderboard(...)`.
3. Replace the full backfill scan with a persistent reusable-row index.
4. Only add full leaderboard snapshot caching if the page is still too slow after the first three changes.

## Success Criteria

- Normal `/leaderboard` open should complete in low single-digit seconds without H2O.
- A no-op leaderboard load with no new settled lines should avoid any heavy historical backfill scan.
- `/leaderboard/sync` should only spend real time when:
  - new final results were discovered, or
  - new settled lines truly lack a reusable archived prediction.
