# AgentOS — Development Guidelines

## Project Overview

AgentOS is an AI agent orchestration platform with a Python backend (FastAPI) and React/TypeScript frontend (Vite). The backend manages agent lifecycles, sessions, and sub-agent delegation. The frontend provides a chat UI with @mention routing, global/project settings, and real-time WebSocket updates.

## Architecture

- **Backend**: `agent_os/` — FastAPI app at `agent_os/api/app.py`, daemon via uvicorn
- **Frontend**: `web/` — React + TypeScript + Vite, dev server on port 5173
- **Tests**: `tests/unit/`, `tests/platform/` — pytest with pytest-asyncio

## Testing Requirements

**Every feature or bug fix MUST be verified through real daemon testing before committing.**

### 1. Unit Tests First

Run the unit test suite to catch regressions:

```bash
python -m pytest tests/unit/ tests/platform/ -q
```

Expected: unit + platform green except the 3 documented pre-existing env-fails
(`test_consumer2_wiring::test_echo_with_null_provider`,
`test_macos_provider_integration::test_portal_readonly`,
`test_pty_reconciliation::test_windows_provider_run_process_accepts_use_pty`).

NOTE: `test_consumer3_wiring.py` is **no longer** a pre-existing failure. Its
reds were *stale test fixtures* — the shared `_setup_handle_with_pending_approval`
helper predated the approve/deny refactor (SessionKey-keyed handles +
`get_pending()` + the `has_result_for` guard) and the seam-3 `"default"`
retirement. Fixed in the seam-3 sweep; consumer3 now passes. The old
"sandbox user not configured" reason was inaccurate for these (they use
mocked/null providers, not the sandbox account).

### 2. TypeScript Check (for frontend changes)

```bash
cd web && npx tsc -b
```

Must produce zero errors.

### 3. Frontend Unit Tests (Vitest)

Vitest + React Testing Library is wired up in `web/`. Tests live at `web/src/**/*.test.{ts,tsx}`.

```bash
cd web && npm test
```

When to run it:
- **Required** when you touch code that has existing tests covering it.
- **Encouraged** when you add non-trivial logic (hooks, utilities, parsers, state machines, message-shape transforms). Add a test alongside the change.
- **Skip** for pure UI tweaks (styling, copy, layout) where there's nothing to assert beyond what the eye can see.

Vitest runs in jsdom — it does **not** replace the daemon integration test or the QR-code mobile test. It cannot catch layout bugs, WebSocket behavior, real-device rendering, or backend integration. Treat it as a fast logic gate, not a substitute for end-to-end verification.

### 4. Daemon Integration Test (MANDATORY)

After unit tests pass, restart the daemon with new code and test the actual behavior:

```bash
# Use the restart script:
bash scripts/restart-daemon.sh

# Or manually:
python -m uvicorn agent_os.api.app:create_app --factory --port 8000
```

Then verify the change works end-to-end:
- For backend changes: use curl or a test script to hit the API endpoints
- For sub-agent changes: inject a message with `target` and verify the response
- For frontend changes: start Vite with `--host` and print the QR code so the user can test on mobile (see Frontend QR Code section below)
- For chat/message changes: check `/api/v2/agents/{pid}/chat` to verify message shape in session

### 5. What Counts as "Tested"

- API endpoint returns expected response codes and body
- Messages appear in session JSONL with correct `role`, `source`, `content`
- Frontend renders the change correctly (no collapsed sections where bubbles should be, etc.)
- No 400/500 errors in daemon logs

## Daemon Management

Use `scripts/restart-daemon.sh` to restart the daemon with fresh code:

```bash
bash scripts/restart-daemon.sh          # restart on default port 8000
bash scripts/restart-daemon.sh 8321     # restart on custom port
```

The script kills any existing daemon, starts a new one, and verifies it's responding.

## Key Conventions

- Branch: `feature/web-ui` — all work happens here
- Backend entry point: `python -m uvicorn agent_os.api.app:create_app --factory --port 8000`
- Frontend dev server: `cd web && npx vite --host 127.0.0.1 --port 5173`
- Sub-agent pipe mode: spawns `claude -p <msg> --output-format stream-json --verbose` per message
- Session continuity: `--resume <session_id>` flag for multi-turn sub-agent conversations

## Frontend QR Code (for mobile testing)

After making frontend changes, ALWAYS set up mobile testing so the user can test on their phone:

1. **Restart the daemon** connected to the production cloud relay on Railway:
   ```bash
   AGENT_OS_RELAY_URL=https://agentos-relay-production.up.railway.app bash scripts/restart-daemon.sh
   ```

2. **Start Vite dev server** bound to all interfaces:
   ```bash
   cd web && npx vite --host 0.0.0.0 --port 5173
   ```

3. **Print a QR code of a pairing link** so the user can scan it. The daemon
   answers only this computer and paired phones (spec 210), so the bare LAN
   address shows the phone a scan screen. Mint a one-time grant from this
   computer (5 minutes, single use) and put it in the link; the phone is paired
   when it opens it, and stays paired until removed in Settings → Phone Pairing:
   ```bash
   PYTHONIOENCODING=utf-8 python -c "
   import io, sys, json, urllib.request, qrcode
   req = urllib.request.Request('http://127.0.0.1:8000/api/v2/pairing/wifi-grant', method='POST')
   g = json.load(urllib.request.urlopen(req))
   url = 'http://%s:5173/#pair=%s' % (g['ip'], g['grant'])
   print(url, flush=True)
   qr = qrcode.QRCode(border=1)
   qr.add_data(url)
   qr.make()
   f = io.StringIO()
   qr.print_ascii(out=f, invert=True)
   sys.stdout.buffer.write(f.getvalue().encode('utf-8'))
   "
   ```
   (Or open Settings → Phone Pairing on the computer's own window and scan its QR.)

The cloud relay is deployed on Railway at `agentos-relay-production.up.railway.app`. Do NOT start a local relay — always use the production deployment. The user tests UI changes on a real mobile device via LAN. Always provide the QR code before claiming frontend work is done.

## Relay Deployment Rule

After any relay redeployment to Railway, ALWAYS restart the local daemon. The relay stores device registrations and tunnel state in-memory — a redeploy wipes all of it. The daemon will hold a zombie WebSocket connection to the dead relay process indefinitely. Restart forces re-registration and fresh tunnel.

## Services & Testing

After making code changes to the daemon or backend services, ALWAYS restart the service before testing. Never test against a running instance with stale code.

## Behavioral Rules

- When asked to only investigate or diagnose, do NOT make code edits (including debug logging) unless explicitly asked. Report findings only.
- If a requested task file or resource doesn't exist, STOP and ask the user for clarification. Do not infer a different task and start executing it without confirmation.

## Debugging Guidelines

- When a fix attempt fails twice for the same issue, stop and present the user with a summary of what was tried, what failed, and ask for direction before continuing. Do not keep iterating on the same approach.
- When fixing a bug that involves cached state (config objects, agent handles, running instances), always consider that in-memory references may be stale. Restart or refresh all dependent components after the fix.
- For bug fixes, use the `test-gated-bugfix` skill to enforce red-green-refactor workflow with automatic stop after 3 failed attempts.

## Agent Coordination Rules

- When spawning parallel agents, always define file scope boundaries (`allowed_files`, `forbidden_files`) in each task description. Use the `coordinated-agents` skill.
- The coordinator must run the full test suite after merging all sub-agent work.
- Sub-agents must not commit — only the coordinator commits.
- Sub-agents must not modify files outside their defined scope.

## Project-Specific Knowledge

- This project uses Python (backend/daemon) and TypeScript (frontend/desktop). The Kimi/Moonshot API requires temperature=1 and uses api.moonshot.cn as the base URL. When configuring LLM providers, check for hardcoded defaults in ALL code paths (backend, frontend, agent loop).

## React Anti-Patterns to Avoid

- **Never rely on closure variables mutated inside `setState` updaters.** React 19 batching makes the read timing unpredictable — the updater may be deferred to the render phase, so a local variable set inside the updater can still be `false` when read outside it. Use `flushSync` if you need synchronous state computation, or restructure to avoid cross-boundary communication entirely. See the `toggleDirectory` fix in `FileExplorer.tsx` for a concrete example.

## Internationalization (i18n)

The web UI is bilingual (English + Simplified Chinese). All user-facing strings
go through `t('key')` from `web/src/i18n/useT.ts`, backed by the typed catalog
`web/src/i18n/strings.ts` (the runtime source of truth, generated once from
`docs/i18n/ui-terms.zh-Hans.csv`). The language dropdown lives in Global
Settings; the choice persists in `localStorage['orbital.locale']` (per-device,
no backend). Full rationale and the maintainability verdict on the CSV approach
are in `docs/i18n/MAINTAINABILITY.md`.

**When adding or changing UI, remember the translation surface:**

- Use `t('your.key')` — never a bare string literal in JSX. Add a catalog entry
  (`en` required, `zh` optional). Find a component's existing keys with
  `node web/scripts/keys-for.mjs <File.tsx>`.
- Missing `zh` renders English via the `zh → en → key` fallback. **Ship
  English-first; never block a feature on translation.** Translate a surface
  when it stabilizes, not on every churn.
- Run `node web/scripts/check-i18n.mjs` before committing UI changes (warns on
  missing zh, **errors** on placeholder mismatch / missing en).
- **Never hand-edit `docs/i18n/ui-terms.zh-Hans.csv` in Excel** — it mangles
  leading `+`/`=`/`-`/`@` cells into `#NAME?` (this corrupted 3 rows here). Edit
  in a CSV-safe editor, then regenerate with `node web/scripts/gen-i18n.mjs`.
- **Plurals:** use two keys (`.one` / `.other`) chosen in code — no ICU. See
  `blocked.aria.one`/`.other` in `BlockedBadge.tsx`.
- **Counts/word order:** bake `{n}` into the string (zh word order differs).
- **Non-React code** (utils, module-level helpers, class components) can't call
  the `useT()` hook — thread an **optional translator param defaulting to
  English** (`(k, v) => translate('en', k, v)`) so callers/tests that omit it
  get byte-identical output. See `chatTransform.ts` and `ChatView.tsx`'s
  `capsuleSummaryText`. Bind it to `locale` in a `useMemo`, not the unstable `t`.
- **Don't translate** dynamic/backend strings (provider notes, file paths, model
  names, agent output) — those aren't UI chrome.
- When touching layout-sensitive UI, verify Chinese fits via a Playwright
  EN-baseline + ZH-overflow screenshot pass (long zh strings can overflow
  fixed-width controls).
- **Translation editors (dev only):** `bash scripts/i18n-editor.sh` (add
  `--fresh` to start at onboarding, `--stop` to tear down) boots an isolated
  dev daemon (`scripts/dev_daemon_isolated.py`: own PID file, scratch data dir
  under `~/.orbital-i18n-editor`, in-memory keyring so headless starts never
  hang on the Keychain and the packaged app can keep running) plus Vite
  proxied to it, then prints the URLs: `http://127.0.0.1:5173/?i18n=edit` is a
  click-to-translate overlay on the real UI (`?i18n=off` disables it; picking
  intercepts clicks, Esc turns it off; the panel docks left/right, pushes the
  app aside, and collapses to a pill), `http://127.0.0.1:5173/__i18n/readme`
  is the README proposal editor. Both are served by
  `web/dev/i18nEditorPlugin.ts` (`apply: 'serve'`, never built). Edits land as
  plain files under `docs/i18n/pending/` (`ui-overrides.json` = catalog changes
  keyed by string key; `README.md` / `README.zh-CN.md` = draft READMEs) and are
  **not** applied to `strings.ts` or the real READMEs until someone folds them
  in. API keys pasted into that daemon last only for its lifetime.

## Release Process

Cutting an Orbital release means producing platform-specific installers (`.exe` for Windows, `.dmg` for macOS), tagging the SHA, and publishing to GitHub Releases. PyInstaller cannot cross-compile, so each platform is built on its native machine.

> **CARDINAL RULE — verify the CI-built installer, never a local build.** Every
> installer you smoke-test, hand to a user, or attach to a release MUST be the
> artifact produced by the CI pipeline (`gh workflow run ci.yml --ref <branch>`
> for a branch, or the v* tag build for a release), then downloaded from that
> run. **Do not** test a locally-run `bash scripts/build-*.sh` artifact and
> assume users get the same thing. They do not: local dev builds are ad-hoc
> signed with **no hardened runtime**, while CI release builds are Developer-ID
> signed + hardened-runtime + notarized — a different binary with different
> runtime constraints. This exact gap shipped the v0.6.6 browser regression: the
> hardened-runtime signing stripped JIT from the bundled `node` driver (no
> `allow-jit` entitlement → V8 `SIGTRAP`), which was **invisible on every local
> build** because local builds aren't hardened. If you cannot reproduce a user's
> environment locally, the answer is to pull the CI installer, not to trust the
> local one.

### Pre-flight (run once, on either platform)

1. **Confirm clean working tree:**
   ```bash
   git status      # must be clean
   git rev-parse HEAD
   ```

2. **Bump version strings.** Eight locations carry a version and have been kept
   aligned since v0.12.0. Update every one to the new `{X.Y.Z}` (match the exact
   old string; the repo also contains unrelated `0.11.0`-style pins such as
   `agent-client-protocol==0.11.0` and `SUPPORTED_ACP_SDK_VERSION` — leave those):
   - `pyproject.toml` — `version` field
   - `web/package.json` — `version` field
   - `web/package-lock.json` — the two ROOT `version` fields (top-level and `packages[""]`), not dependency entries
   - `agent_os/desktop/agentos-macos.spec` — `CFBundleShortVersionString` and `CFBundleVersion`
   - `installer/agentos-setup.iss` — `AppVersion` AND `OutputBaseFilename`
   - `scripts/build-desktop.sh` — the version inside the echoed installer-path string
   - `scripts/build-macos.sh` — `DMG_NAME`
   - `agent_os/desktop/agentos.spec` — no version to bump (Windows spec carries none)

   Commit with message `chore: bump version to v{X.Y.Z}`.

3. **Verify clean build from cold state** (catches `.tsbuildinfo`-cached failures like the v0.5.1 regression):
   ```bash
   rm -rf web/node_modules web/dist web/.tsbuildinfo
   cd web && npm ci && npx tsc -b && npm run build && cd ..
   python -m pytest tests/unit/ -q
   ```
   All four commands must exit zero before proceeding. **Do not skip — local builds can pass on stale caches while fresh checkouts fail.**

4. **Live mid-turn sub-agent terminal smoke** (backlog #23/#28, spec 091 §4):
   with a real LLM configured, make a worker's terminal event land while a
   management turn in the same session is still streaming, and confirm the
   manager wakes after that turn and acts on it. Orbital's own dispatches end
   their turn and hold user messages while the worker runs, so build the
   overlap with an automation assigned to a worker: create a `file_watch`
   trigger with `agent` set (e.g. codex, task "Reply with the single word
   PONG"), fire it by touching a watched file, and the moment the log shows
   `Trigger … dispatched directly to '<agent>' (session=…)` send a long
   text-only request (e.g. a 1200-word essay) into that session. Pass: the
   terminal row is timestamped inside the essay's LLM call but written after
   the essay row, and a second management run follows it and answers it. The
   deferred path is also unit-tested through a real `AgentLoop.run()` task
   (`tests/unit/test_wake_on_deferred_terminal.py`), but it must be exercised
   under a live LLM at least once per release.

5. **Model spec drift (advisory):** `python3 scripts/check-model-specs.py`
   diffs `providers.json` windows/outputs against models.dev. Review every
   "ours HIGHER" context row against the provider's own docs or model list
   (an over-declared window overflows before compaction); fix or note it.

---

### Windows build

**Machine requirement:** Windows 10/11 with Python 3.x, Node.js, Git Bash (or WSL), and Inno Setup installed (with `iscc` on PATH).

**Steps:**

1. From the repo root in Git Bash:
   ```bash
   bash scripts/build-desktop.sh
   ```
   This is the Windows build path — runs PyInstaller against `agent_os/desktop/agentos.spec`, copies the React SPA into `dist/Orbital/web/`, and invokes Inno Setup automatically if `iscc` is on PATH.

2. Verify outputs exist:
   - PyInstaller bundle at `dist/Orbital/`, entrypoint `dist/Orbital/Orbital.exe`
   - Bundle includes `agent_os/vendor/rg/rg.exe` (Windows ripgrep — required for the `grep` tool to work on user machines)
   - Installer at `installer/Output/Orbital-Setup-{X.Y.Z}.exe`

3. If `iscc` was not on PATH during step 1, run Inno Setup manually now:
   ```bash
   iscc installer/agentos-setup.iss
   ```

4. Smoke test on a clean Windows VM (or fresh user account):
   - Install via the `.exe`
   - Launch Orbital
   - Create a test project
   - Verify the SmartScreen warning is the only "scary" dialog (expected — installer is unsigned)
   - Run an agent with a prompt that exercises `grep` to confirm ripgrep is bundled correctly

**Output filename convention:** `Orbital-Setup-{X.Y.Z}.exe` (controlled by `OutputBaseFilename` in the .iss — bump as part of pre-flight step 2).

---

### macOS build

**Machine requirement:** Apple Silicon Mac (M1 or later), macOS 13+ (Ventura), Python 3.x, Node.js, `create-dmg` (or `hdiutil` fallback).

**Note on architecture:** `agentos-macos.spec` does not set `target_arch`, so PyInstaller produces a binary matching the host machine — **arm64 only when built on Apple Silicon, x86_64 only when built on Intel.** It is *not* universal. Confirm after build with:
```bash
file dist/Orbital.app/Contents/MacOS/Orbital
```
If a universal binary is needed later, that is a spec change (`target_arch='universal2'`) plus a Python install with universal wheels — defer until there is real demand.

**Steps:**

1. From the repo root:
   ```bash
   bash scripts/build-macos.sh
   ```
   The script handles ad-hoc signing, xattr stripping, and DMG packaging — see `## macOS Build Notes` below for the gotchas it works around.

2. Verify outputs exist:
   ```bash
   ls -lh dist/Orbital-{version}-macOS.dmg
   ls -lh dist/Orbital.app/Contents/MacOS/Orbital
   ```

3. **Sanity-check that platform-specific assets are bundled** (these have caused regressions before):
   ```bash
   # ripgrep for grep tool — both archs are vendored at agent_os/vendor/rg/macos-{arm64,x86_64}/
   # and copied into the .app by the spec's datas list. Runtime selects via platform.machine().
   ls dist/Orbital.app/Contents/Resources/agent_os/vendor/rg/macos-arm64/
   ls dist/Orbital.app/Contents/Resources/agent_os/vendor/rg/macos-x86_64/

   # Patchright driver for browser automation
   ls dist/Orbital.app/Contents/Resources/patchright/driver/ | head -3

   # App Nap suppression code
   grep -l "beginActivity\|app_nap" agent_os/platform/macos/provider.py

   # Window close intercept
   grep -l "miniaturize\|windowShouldClose" agent_os/desktop/main.py
   ```

4. Smoke test on a clean Mac (or new user account):
   - Mount the `.dmg`, drag to Applications
   - First launch: expect Gatekeeper warning ("cannot be opened because Apple cannot check it for malicious software"). User must Right-click → Open → Open to bypass. Document this in release notes.
   - Verify agent runs, grep tool works, browser automation launches.

**Output filename convention:** `Orbital-{X.Y.Z}-macOS.dmg`

**Code signing:** Not currently configured. `scripts/build-macos.sh` contains commented-out Developer-ID `codesign` and `notarytool` placeholders for future use. The script *does* already perform ad-hoc signing (mandatory after asset copy — see `## macOS Build Notes` below). Defer Developer-ID signing + notarization until a signed certificate is available.

---

### Tag and publish (run once, after both platform builds succeed)

1. **Tag from the SHA that was built:**
   ```bash
   git tag -a v{X.Y.Z} -m "v{X.Y.Z}"
   git push origin v{X.Y.Z}
   ```

2. **Create GitHub Release** tied to the tag:
   - Title: `v{X.Y.Z}`
   - Upload both `Orbital-Setup-{X.Y.Z}.exe` and `Orbital-{X.Y.Z}-macOS.dmg` as release assets
   - Then run `bash scripts/release-aliases.sh v{X.Y.Z}`. It re-uploads the two installers
     under the stable names `Orbital-Setup.exe` / `Orbital-macOS.dmg`; the README's
     download buttons link to `releases/latest/download/<stable name>`, so a release
     without the aliases makes those buttons 404 until this runs.
   - Then run `bash scripts/sync-release-to-oss.sh` to mirror the release to the
     website's China download bucket. The website (`github.com/zqiren/orbital-website`,
     edited in `~/Desktop/orbital-marketing/download-site/`) has two download paths:
     `/en/` reads GitHub Releases live and needs nothing, but `/` (Chinese) serves
     installers and the version/SHA256 it shows from Aliyun OSS, which only changes
     when this script runs. Until then Chinese users keep downloading the previous
     version. The script refuses a tag that isn't `latest`, checks each download
     against GitHub's sha256, uploads the installers before `latest.json`, and then
     re-reads the public bucket to confirm. Needs `ossutil` 2.x configured in
     `~/.ossutilconfig` (a RAM key scoped to the bucket, on the release Mac only)
     and roughly 800 MB each way. `--check` verifies without uploading, so use it
     to answer "is the site current?".
   - Write release notes covering: user-visible changes, known issues (including the unsigned-installer warnings on both platforms), and install instructions

3. **Update the README install links** if they reference a specific version rather than `/releases/latest`.

---

### Post-release verification

Within 24 hours of publishing:

- `bash scripts/sync-release-to-oss.sh --check` must say `In sync.` (the Chinese website serves the new version)
- Download both installers from the public Releases page (not local artifacts) on a fresh machine each
- Run through the smoke test in each platform section
- If a regression is found: do **not** delete or modify the release; cut a v{X.Y.Z+1} patch instead
- **In-app upgrade from the previous release**, on the CI-built installers (gate below)

---

### In-app upgrade: what it reads from a release

The pill's one-click upgrade (`agent_os/updater.py`, `update_macos.py`,
`update_windows.py`) adds **no new release artifact and no new step**. It reads
what the steps above already publish, so each of those steps now matters to
installed apps too:

- **GitHub release `vX.Y.Z`**: it must be published (a draft or prerelease is
  refused), and carry `Orbital-macOS.dmg` / `Orbital-Setup.exe` (or the
  versioned names) with GitHub's sha256 `digest`. GitHub sets the digest itself.
  The app asks for exactly the offered tag, never `latest`.
- **OSS `releases/latest.json`** (`sync-release-to-oss.sh`): a zh UI tries the
  mirror first and uses it only when `version` equals the offered version, with
  `files.{mac,win}.sha256` as the hash. **Forget the sync** and Chinese users
  fall back to GitHub, which is often slow or blocked in China, so their
  upgrade may fail and leave them on the manual download. That download also
  serves the old version until the sync runs. Run the sync right after
  publishing.
- **Never replace an asset under an existing tag.** A replaced file no longer
  matches the digest, so in-flight downloads fail the hash and start over.
  This is safe but wasteful. Cut a new version instead.
- **macOS**: the `.app` inside the DMG must be Developer-ID signed with Team
  `UG8R3KRXSU`, bundle id `com.orbital.desktop`, and **notarized** (the app
  runs `spctl -a -t exec` before swapping). Main-branch and dispatch DMGs that
  are not notarized are refused, which is correct. Only tag builds update
  users.
- **Windows**: keep `AppId=Orbital`, `AppMutex=OrbitalDesktopShell` and the
  `[Code]` handshake (`/ORBITALUPDATE`, `OrbitalUpdateSetupReady`,
  `/ORBITALRELAUNCH`) in `installer/agentos-setup.iss`.
  `tests/unit/test_update_windows.py` pins them against the Python side.
- **First version that ships it**: users on older versions still upgrade by
  hand once. From then on, each release is installable in place from the
  previous one.

**Release gate: run once per release, on CI installers, never local builds:**

1. macOS: install the previous release's DMG to `/Applications`. Launch it,
   grant Desktop folder access (open a project there) and Calendar access
   (Sources → Mac Calendar). Wait for the pill **Update to vX.Y.Z**, click
   once, and watch: percentage, then Verifying…, then Restarting…, then the
   app reopens. Pass: Settings → About shows X.Y.Z. No Gatekeeper dialog
   appears. The project and its Desktop files still open without a new TCC
   prompt, and the Calendar source still reads events. `/Applications` holds
   no `.Orbital-update-*` folder. `~/Library/Caches/Orbital/updates/` is empty
   apart from logs.
2. macOS busy case: start a long agent turn, click the pill. The quit dialog
   says "Agents are still working". Cancel leaves the pill on
   **Restart to update**.
3. Windows: `docs/verification/in-app-upgrade-windows.md` steps 1 to 12.

---

### Hotfix workflow

If a bug is reported on a tagged version while main has moved ahead:

1. `git checkout -b hotfix/v{X.Y.Z+1} v{X.Y.Z}`
2. Apply the fix
3. Tag, build, publish v{X.Y.Z+1} via the steps above
4. Cherry-pick the fix back to main
5. Delete the hotfix branch

---

### Things this runbook does NOT cover (intentional)

- CI / GitHub Actions: `.github/workflows/ci.yml` now builds + tests on every
  push to main (frontend on ubuntu; `pytest tests/unit/` on macos-14 +
  windows-latest; `.dmg`/`.exe` build jobs uploading installer artifacts). It
  does NOT replace this manual runbook for *tagged releases* (signing,
  DMG/Inno naming, GitHub Release authoring are still manual).
- Code signing (Windows)
- Background or automatic updates (the in-app upgrade above runs only on the
  user's click: no download before it, no delta updates, no update service)
- Homebrew cask, winget, or other package-manager distribution
- Notarization (macOS) — gated on signing first

If any of these become priorities, add them as a separate section rather than inlining into the existing flow.

## macOS Build Notes (`scripts/build-macos.sh`)

- **Notarization scans INSIDE tar.gz archives — the bundled browser payload is
  not opaque to Apple.** `browsers.tar.gz` (patchright Chromium) was kept as a
  tarball partly so the hardened-runtime signer wouldn't strip Chromium's JIT,
  but Apple's notary unpacks it and validated every nested binary: patchright
  patches the Chromium binaries (breaking Google's signatures), and nothing
  inside had hardened runtime or secure timestamps → every notarization
  returned Invalid (44 issues, all under `browsers.tar.gz`). Fix (2026-08-08):
  Developer ID builds run `scripts/sign-browser-archive.sh`, which unpacks the
  archive, signs every loose Mach-O, seals nested bundles deepest-first
  (helper .apps → framework → Chrome .app) with the same permissive
  entitlements as the rest of the bundle (V8 needs `allow-jit` — the v0.6.6
  SIGTRAP lesson), verifies, and repacks. Bundle main executables must NOT be
  signed as bare files (codesign treats that as signing the enclosing bundle
  and validates subcomponents that aren't signed yet). After any change here,
  verify a manual-dispatch CI build reaches `status: Accepted` AND that browser
  automation still launches on the installed app.
- **Re-sign the bundle AFTER copying SPA/assets in.** PyInstaller ad-hoc signs the `.app` during its BUNDLE step. Steps that copy new files into `Contents/Resources/` (web SPA, icons) happen *after* that signing, so the new files aren't in `_CodeSignature/CodeResources` and the seal is broken (`codesign --verify` reports "a sealed resource is missing or invalid"). On macOS Sequoia+, Finder validates the seal when drag-installing from a DMG into `/Applications` and skips items whose hashes don't match — surfacing as **"The operation can't be completed because some items had to be skipped."** The app still launches fine from elsewhere (e.g. `~/Desktop`) because Gatekeeper doesn't re-validate there. Fix: `codesign --force --deep --sign - dist/Orbital.app` after asset copy, before DMG creation.
- **Use `ditto`, not `cp -r`, when staging the `.app` for DMG packaging.** The bundle contains ~2,500 symlinks (dyld framework versioning like `Current -> A`); `cp -r` dereferences them into real copies, bloating the DMG ~2x (587 MB staging → 247 MB DMG vs. 274 MB → 122 MB with `ditto`).
- **`com.apple.quarantine` xattrs should be stripped** (`xattr -cr dist/Orbital.app`) to avoid Gatekeeper nags. `com.apple.provenance` is a restricted kernel-added xattr on every Sequoia-built binary — it cannot be stripped by userspace and is **not** the cause of drag-install failures (the broken seal is).
- The bundle is ad-hoc signed, so first launch triggers Gatekeeper. Users must right-click → **Open** once, or we need a Developer ID + notarization (stubs already in the script).
- `create-dmg` (from Homebrew) produces nicer DMGs but isn't required; the `hdiutil` fallback path is what CI/users without brew hit — keep it correct.

## Known Issues

- `tests/platform/test_consumer3_wiring.py` — **now passes** (the old "Windows sandbox user not configured" note was stale; its reds were stale approve/deny test fixtures, fixed in the seam-3 sweep). The 3 actual pre-existing env-fails are: `test_consumer2_wiring::test_echo_with_null_provider`, `test_macos_provider_integration::test_portal_readonly`, `test_pty_reconciliation::test_windows_provider_run_process_accepts_use_pty`.
- ⚠️ `tests/platform/test_e2e_agent_isolation.py` and `test_macos_provider_integration.py` spawn a **real `sandbox-exec`** against the actual `~/Desktop` (e.g. `test_e2e_agent_isolation.py:121`). Running them can **revoke the dev tree's filesystem access mid-suite** (observed: `.venv` + `~/Desktop` EPERM-locked until access was re-granted). They need a guard so the live provider can't touch `~/Desktop/orbital-test` — logged in `ACTIVE-seam3-test-sweep-resume.md` as a follow-up. Until then, exclude both when running the full platform suite locally.
- `tests/test_e2e.py`, `tests/test_user_stories.py`, `tests/test_wiring.py` — require real LLM API key and platform setup
- Daemon on Windows: use `tasklist | grep python` / `taskkill /F /PID <pid>` if `pkill` doesn't work

## Robustness Testing

- Daemon runs at localhost:8000, must be started before tests
- Each test project gets its own temp workspace, never reuse
- Evidence goes to evidence/ at project root
- All fixes need regression tests (TEST RULE 1, no exceptions)
- Read ACTIVE-decisions.md before any architectural code changes
- Never modify ROBUSTNESS-batch-*.md, they are specs not code
- If pass criteria seem wrong, report to lead, do not change the spec
- After each fix, reload the daemon for the debugged code
