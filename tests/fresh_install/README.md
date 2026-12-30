# Fresh-install test

Replays a brand-new user's first minutes on a machine that has never seen
Orbital, against the **CI-built installer** (never a local build: local builds
are ad-hoc signed without the hardened runtime, and that gap has shipped
regressions). One scenario, `scenario.mjs`, runs on macOS and Windows.

## What it checks

| step | what a new user does | asserted on |
|---|---|---|
| 1 precondition | — | no Orbital app, data dir, `~/orbital`, logs; no Orbital process |
| 0 rig | had Codex + dsh installed already | Codex `config.toml` → OpenCode Go (Responses, `gpt-6-luna`), `codex login --with-api-key`; a localhost header forwarder for dsh |
| 2 install | macOS: mount DMG, `ditto` to /Applications. Windows: Inno `/VERYSILENT` | app present; version; codesign/spctl facts |
| 3 launch | opens the app normally (not `--smoke-test`) | daemon answers on the port in `~/orbital/daemon.pid.meta`; SPA served; OS window list + desktop screenshot |
| 4 keyless | Welcome page (Codex ready, import line unticked) → Start with no key → New session page (the Workbench on builds before 2026-12-17) → New project → pin Codex → "PONG". Builds before batch 1123: the four-page wizard → skip key | `setup.api_key_skipped` persisted; the New session page with its composer, project chip empty, picker offering No project + Auto (the upgrade run's old build may land on the Workbench); no New project dialog, no tour by itself; project on the chosen folder; the composer talks to Codex (its picker's mark from batch 1129 on, the placeholder before); Codex reply row with PONG in the session; Codex bubble in the chat |
| 5a card | Settings → Add provider → OpenCode Go (More search), key (tests itself), model `deepseek-v4-pro`, Save | key passes; `/settings/cards` default card has a key |
| 5b workers | Settings → Sub-agents → dsh key, base URL, model | `/settings/sub-agents` codex + dsh `ready` |
| 5c manager | new project, message Orbital | the composer talks to Orbital; a `management` reply row, rendered |
| 5d dispatch | ask the manager to send "PONG" to codex and dsh | each worker's result row with PONG |
| 6 browser | ask the manager to open example.com with its browser | a `browser` tool call whose result shows "Example Domain" |
| 7 upgrade | (separate machine) previous release, a project + Codex turn, quit, install new over it, relaunch, open the project and then its session (from batch 1129 a project opens on its landing page) | no first-run page (neither Welcome nor wizard); same project id; session rows intact; old reply renders |
| memory-check-* | (upgrade run with `--memory-check`, as CI runs it) the made-up old-layout memory in `memory_seed/` is put in the project after the old build quit; the new build's first use is an agent start in an app without a key, which changes the memory and is then refused; then a restart and the same again | the start answers `missing_api_key` (no model called); one `backups/before-topics-*`, byte-identical to the seed; every seeded note on disk exactly once, in its old file and queued for sorting, in a topic or in the tray (`memory-check.mjs`); the project and its session open after the restart. Not covered: the sorting itself, which needs a model (`--memory-seed`) |
| memory-* | (upgrade run with `--memory-seed <dir>` only) an old-layout project memory is put in the project on the old build, which also gets the OpenCode Go card; after the upgrade short messages to Codex drive the sorting into topic folders (spec 234) | the backup is byte-identical; Codex answers while notes are pending; pending empties within `--memory-wait-min` (default 25); every seeded first line is still there (`memory-inventory.json`); what the clean-up left out (`memory-cleanup-report.json`, for a person to read); old files, INDEX.md and topic folders have their new shape (`memory-after/`) |
| 8 evidence | — | screenshots per step, daemon/app logs, session JSONL + chat dumps, **scrubbed of the key** (`scrub-report.json`); any surviving copy fails the run |

Results: `results.md` / `results.json` in the evidence dir, every step
`passed`, `failed` or `not_verified` with the reason.

The UI is driven with Playwright in a browser pointed at the installed app's
own daemon (WebKit on macOS, the engine of the app's WKWebView; Chromium on
Windows, the engine of WebView2). The native window is opened too (the app is
launched normally) and recorded from the OS side, but Playwright cannot
attach to an embedded WKWebView/WebView2.

### Things a Go user has to do by hand (and the scenario does)

- **Codex model.** Up to v0.21.1 Orbital picked Codex's catalog default
  (`gpt-6-astra`) whenever no model was chosen in Orbital, overriding `model`
  in `~/.codex/config.toml`; OpenCode Go answers that id with "Model is
  unavailable". Fixed in v0.22.0 (spec 172 B): the new build must answer from
  `config.toml`'s `gpt-6-luna` alone, and "Model is unavailable" there is a
  real bug. The scenario therefore sets the model in Settings → Sub-agents →
  Codex only on the OLD build of the upgrade run.
- **dsh session header.** Go rejects any request without
  `x-opencode-session`; dsh's `DEEPSEEK_BASE_URL` route cannot add headers, so
  `rig/go-header-proxy.mjs` (test rig only, never product code) adds it and
  the base URL saved in Settings points at `http://127.0.0.1:18787`.
- **dsh model.** dsh's stock default `deepseek-flash` is not a Go model, and
  v0.21.1's Settings → Sub-agents → DeepSeek Harness → Model dropdown offers
  only `deepseek-official/deepseek-v4-flash` (not in dsh 0.2.2's catalog
  either). So the rig sets the model where a DSH Desktop user would: the
  `agent-default-model` row of `~/.dsh/profiles/desktop/cordis.patch.yml`
  (`deepseek-official/deepseek-v4-pro`), which Orbital mirrors when no model
  is chosen in Orbital (`--dsh-model` sets it in Orbital's UI instead).
- **Telemetry.** An app opened through LaunchServices does not inherit the
  shell's env, so on macOS the scenario passes `AGENT_OS_TELEMETRY_DISABLED`
  to the GUI session with `launchctl setenv` before `open` (the Tart rig and
  CI both set it); the daemon log then says "telemetry sender not started".
- MiniMax Code (`mcode`) has no scriptable credential (interactive
  `mcode login` only), so dsh is the ACP agent.
- No Claude Code anywhere (owner's rule).

## Run it locally (Tart macOS VM)

Never on the host Mac: the owner's real Orbital lives there. Each run clones a
golden VM, runs inside it, copies scrubbed evidence out and deletes the clone.

```bash
# once: golden image (Node 24, Codex, dsh, Playwright WebKit; no Orbital)
bash tests/fresh_install/tart/prepare-golden.sh

# each run (key on stdin into the VM, never on a command line)
set -a; source <file with ORBITAL_TEST_OPENCODE_KEY>; set +a
bash tests/fresh_install/tart/run.sh --tag v0.21.1 --out <evidence root>
bash tests/fresh_install/tart/run.sh --tag v0.21.1 --mode upgrade --out <evidence root>   # v0.21.0 -> v0.21.1
bash tests/fresh_install/tart/run.sh --run-id <CI run id> --out <evidence root>          # a CI artifact
bash tests/fresh_install/tart/run.sh --run-id <CI run id> --mode upgrade --old-tag v0.29.0 \
  --memory-seed <dir with DECISIONS.md, LESSONS.md, ...> --out <evidence root>           # + a real project memory
```

Tart 2.x on Apple Silicon; the base image is
`ghcr.io/cirruslabs/macos-sequoia-base:latest` (admin/admin, SSH on; the rig
authorizes its own key from `FRESH_STATE_DIR`, default
`~/.cache/orbital-fresh-install`). `--keep` leaves a failed clone running for
debugging. With `--memory-seed`, one failed sorting answer makes Orbital wait
30 minutes, which is longer than the default limit: pass
`--scenario-args "--memory-wait-min 45"` to give it a second try. The evidence
of such a run holds the seeded notes. A run costs roughly $0.10–0.30 of the Go plan's cap; don't loop it.

## What CI runs

`.github/workflows/ci.yml` jobs `fresh-install-macos` and
`fresh-install-windows`, each a matrix of `fresh` and `upgrade`, after
`build-macos` / `build-windows`, on the **same run's** installer artifact.
Only on `v*` tags and `workflow_dispatch` (real key, ~15 min, and secrets must
never reach pull requests). The key is the repo secret `OPENCODE_GO_TEST_KEY`.
Evidence uploads as `fresh-install-evidence-<os>-<scenario>` only when the
scrub check passes. On macOS the job creates an unlocked default keychain for
the runner user (a logged-in user's keychain is unlocked; the runner's login
keychain password is unknown); the app's keyring backend is not touched.

## Adding the Windows host (local VirtualBox VM, later)

The scenario is already OS-agnostic (`lib/platform.mjs` has the Windows
install/launch/quit/paths). A Windows host script needs to mirror
`tart/run.sh`: restore a clean snapshot (Node 24 with npm prefix
`%APPDATA%\npm`, `npm i -g @openai/codex @deepseek-ai/dsh@0.2.2-rc.1`,
`npx playwright install chromium`, no Orbital), copy the `.exe` and this
directory in over SSH (Tailscale), pipe the key on stdin, run
`node scenario.mjs --installer <exe> --evidence <dir> --require-key`, copy the
evidence out, run `node scrub.mjs <dir> --require-key` on the host, and revert
the snapshot.
