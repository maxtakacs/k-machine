# First Release DMG Plan

## Goal

Ship a first macOS `.dmg` release that a user can install and run without Python or Codex, while preserving local user-created specs/models across app updates and keeping the Odds API key out of the shipped bundle.

## Release Scope

- package the app as a standalone macOS application distributed in a `.dmg`
- bundle the UI, CLI/runtime code, default data/model assets, and required Python dependencies
- do not embed `ODDS_API_KEY` in the build, source tree, app bundle, or release pipeline output
- prompt the user for an API key on app launch when no key is stored
- prompt again whenever the user attempts a live line pull without a stored key
- persist a user-provided API key inside the installed application environment, not in the shipped bundle
- preserve user-created specs/models across upgrades
- add an in-app automation page for daily line pulls that runs locally without Codex automations or any external scheduler dependency beyond the user machine

## Product Decisions

### 1. Packaging format

- target macOS app bundle plus `.dmg`
- use a Python app packaging path suitable for Flask plus local assets, likely `PyInstaller` first because the app already has a local entry point and bundled assets
- treat this first release as Intel/Apple Silicon validation scope, with separate universal-binary work only if packaging/runtime tests show it is needed

### 2. Runtime model

- the packaged app should launch a local embedded runtime and open the existing UI in an app shell or browser
- avoid dependence on the current dev venv activation workflow
- move all release-time configuration reads away from shell-session assumptions

### 3. User data boundary

- split the app into:
  - immutable bundled assets shipped inside the app
  - mutable user data stored in `~/Library/Application Support/K-Machine/`
- user data should include:
  - saved specs
  - saved model artifacts
  - odds cache
  - prediction archive
  - line-pull automation state
  - app settings
  - imported/exported reports
- bundled defaults should be copied into the user data directory on first launch only
- subsequent launches must read/write only from the user data directory

### 4. API key storage

- do not store the key in `.env`, venv activation, or the app bundle
- store the user-provided key in a local app-managed settings store
- preferred storage order:
  1. macOS Keychain for the secret itself
  2. app settings file holding only metadata such as “key present” and last-updated timestamp
- if Keychain integration is deferred for the first release, use an application settings file in the user data directory with explicit note that Keychain is the follow-up hardening step

### 5. Automation model

- provide a dedicated Automation page in the packaged app
- let the user:
  - enable/disable daily pulls
  - choose run time
  - inspect last run / next run / last result
  - run a manual test
- automation must run locally from the installed app itself
- preferred macOS implementation:
  - install/remove a per-user `launchd` agent from inside the app
  - have that agent call the packaged app’s internal line-pull command/runtime entry point
- do not rely on Codex automations, cron setup by hand, or external hosted jobs

## Implementation Plan

## Phase 1. Packaging foundation

1. Choose the packaging tool and document the release build pipeline.
   - validate `PyInstaller` against Flask, static assets, templates, models, H2O runtime needs, and local file layout
   - confirm what must be bundled vs first-run copied

2. Create a dedicated packaged-app entry point.
   - start the local runtime in production mode
   - resolve app paths from frozen-binary context
   - remove assumptions tied to repository-relative execution

3. Define release asset layout.
   - bundle default active model/spec assets
   - bundle any baseline data artifacts required for first-run usability
   - exclude user secrets and mutable caches from the app bundle

4. Build first-launch data bootstrap.
   - create `Application Support/K-Machine`
   - create subdirectories for settings, specs, models, odds, archives, outputs, and automation state
   - copy bundled defaults into user space only when missing

## Phase 2. Config and secret handling

5. Replace current shell-based `ODDS_API_KEY` dependency with app settings resolution.
   - centralize config lookup order
   - prefer stored app key over environment variable in packaged mode
   - keep environment-variable fallback for developer workflows

6. Add launch-time API key check.
   - on app open, if no stored key exists, show a blocking or high-priority setup prompt
   - allow skip so the user can still use non-live functionality

7. Add live line-pull key prompt behavior.
   - when a user initiates a live pull without a key, present inline modal/page prompt
   - on submit, validate non-empty key, store it, and continue the intended action

8. Add settings management for the stored key.
   - view masked key state
   - replace key
   - clear key

## Phase 3. Spec/model portability and update safety

9. Move saved-spec discovery to the user data directory abstraction.
   - active spec and named specs should resolve from user space
   - shipped defaults should be treated as bootstrap templates, not the ongoing write target

10. Add explicit import/export support for user-created models/specs.
   - import by JSON spec file
   - rehydrate model artifact from the referenced trained artifact when present
   - if the artifact is missing, queue retraining or mark as “spec only”

11. Define update-safe migration behavior.
   - app updates must never overwrite user-created specs/models
   - startup migration should:
     - detect older user storage versions
     - migrate paths/metadata forward
     - preserve unknown future-safe fields where possible

12. Add conflict handling for imported specs.
   - same-name import should offer rename, replace, or skip
   - active/default shipped specs should not clobber user-owned specs during updates

## Phase 4. Automation page and internal scheduler

13. Build the Automation page in the packaged app.
   - status summary
   - enable/disable control
   - daily scheduled time selector
   - manual run button
   - recent run history

14. Implement the internal automation command path.
   - reusable callable entry point for daily pull logic
   - structured logging/result capture into user data
   - clear failure states when no API key is present

15. Implement local scheduling with `launchd`.
   - create/install launch agent plist
   - update schedule on user edits
   - unload/remove agent when disabled
   - record schedule state back into app settings

16. Add automation safety behavior.
   - no duplicate overlapping runs
   - clear retries/failure reporting
   - manual run should not require the schedule to be enabled

## Phase 5. DMG build and release hardening

17. Create the `.dmg` build pipeline.
   - signed app if feasible for first release
   - deterministic release artifact naming
   - versioned output directory

18. Validate fresh-install behavior.
   - install from `.dmg`
   - first launch without API key
   - save key
   - run live pull
   - create user spec
   - update app
   - confirm user spec/model still exists

19. Validate upgrade behavior.
   - install prior build
   - create/edit user assets
   - install newer build
   - confirm bootstrap assets update without overwriting user assets

20. Write release docs.
   - install instructions
   - first-launch setup
   - API key management
   - automation setup
   - spec/model import/export and upgrade behavior

## Required Code/Architecture Changes

- introduce an application-path service that separates bundled resources from user-writable resources
- refactor config loading so `ODDS_API_KEY` is not tied to shell activation
- refactor spec/model directory constants to resolve through the new user-data layer in packaged mode
- add a settings service for persisted app preferences and secret state
- add UI flows for:
  - first-launch key prompt
  - live-pull missing-key prompt
  - automation management
  - import/export of specs/models
- add a packaging entry point and build scripts for macOS app generation

## Open Decisions

1. Should the packaged app open in the system browser or inside a native webview shell?
2. Is Keychain required for `v1`, or is an app-local encrypted/plain settings store acceptable for first release?
3. Should importing a JSON spec automatically retrain if the referenced model artifact is missing?
4. Which bundled defaults should ship inside `v1`:
   - only active/default model
   - active plus retained named experiments
5. Is code signing/notarization required for the first public release, or can that be a second-release hardening step?

## Recommended Delivery Order

1. packaging path + user data directory abstraction
2. stored settings/API key flow
3. spec/model persistence and import/export
4. automation page + `launchd` integration
5. `.dmg` build pipeline + install/upgrade QA

## Acceptance Criteria

- a user can install and open the app from a `.dmg` without local Python setup
- the shipped bundle contains no Odds API key
- the app prompts for the key on first open when none is stored
- the app prompts again on live line pull if no key is stored
- a provided key is stored locally and reused on future launches
- user-created specs/models survive app updates
- specs can be imported from JSON into the packaged app
- daily line-pull automation can be enabled/disabled inside the app
- the automation runs locally without Codex or other external automation products
