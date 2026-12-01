# orbit-page-1202.patch: four fixes to the shared project page

For the Orbit plugin repo, `web/src/project-page/` (base: plugin f615c6e, taken from the app's byte-identical vendored copy).
Does not ship in the app's 1201 release; the app's vendored copy was not touched.

## Apply

From the plugin repo root:

    git apply --check --directory=web/src/project-page orbit-page-1202.patch
    git apply --directory=web/src/project-page orbit-page-1202.patch

Paths in the patch are relative to `web/src/project-page` (`a/Orbit.tsx`, `a/canopy/render.ts`, ...). It applied cleanly to
the pristine copy here. Then, in the app: `python scripts/sync_project_page.py --from <plugin checkout>`.

## What each hunk does

### (a) Tree: the "Goals" root name no longer fades or lands on "Now"
- `canopy/render.ts`: new exported `ROOT_FOOT = 20` and `rootLabelY(ay, fs, boxAt, placed, floor)`. A root's name takes the
  first of its spots that is clear of the names already placed AND whose box ends above the floor; with none, the lowest
  spot above the floor, lifted a line at a time until clear. `drawRootLabels` calls it with `o.H - ROOT_FOOT` on the page
  and `o.H - 2` for a saved image (`o.big`), which has no fade, so exported pictures are placed as before.
- Before: the spot was tested for collisions first, then pushed up to `H - 2`, so it could land on its neighbour, and it sat
  inside the canvas's 18 px bottom mask (`project-page.css`, `.cnp-c`). The CSS mask is unchanged.
- Result: "Goals" now sits a little higher, on the trunk just above where the roots part. The alternative (more foot room
  in the framing) would have moved the whole tree, so I did not do it.
- Tests: `tests/roots.test.ts`, four "root names" cases (one reproduces the old rule's bad place with the measured boxes).

### (b) Galaxy: a chosen swarm stays reachable above the artifact sheet
Chosen: the picture rises. The README says a click chooses a folder, the page's list filters to it, and a star of the
chosen folder then opens; the sheet rising is part of that, so the sheet is left alone and the view moves.
- `orbit/view.ts`: `liftFor(heartY, spread, H, cover)` (pure) and an optional `lift` in `placePoints`' options, subtracted
  from the view's centre y, so stars, hearts, core, names and hit testing all move together. Not applied when measuring.
- `orbit/galaxy.ts`: `GalaxyHost.cover?()`; `stepLift` eases the rise (tau 0.2 s) towards `liftFor` for the chosen swarm
  and back to 0 when the choice or the sheet goes; `lift` is in the review hook `__galaxy()`. The tooltip now also flips
  above the pointer when it would run under the sheet.
- `Orbit.tsx`: `cover` is the open sheet's `offsetHeight`; the `[chosen]` effect also wakes the galaxy, so a frame is drawn
  after the sheet is in the page.
- The sheet opened from the line (no folder chosen) raises nothing.
- Tests: `tests/galaxy.test.ts`, three "lift" cases.

### (c) Nav: a memory file not written yet is not a link
- `ProjectPage.tsx` `Nav`: a file with `exists: false` is a disabled button with `data-unwritten` and the title
  `mem.unwritten`; `strings.ts` adds `mem.unwritten` (zh 还没有写入 / en Not written yet); `project-page.css` adds
  `.cx-mem button:disabled` (muted, default cursor).
- Tests: `tests/model.test.ts` (the word in both languages). The disabled state is DOM behaviour; the page's own tests are
  pure, so it was checked in the browser and by the app's host tests run against this copy (45 passed).

### (d) Tree: the slow turn costs less when nobody is at it (owner's decision)
- `bits.ts`: `TURN_FPS = 24`, `REST_FPS = 5`, `turnWait(watched)`.
- `canopy/view.ts`: tracks the pointer over the picture (`pointerenter` / `pointermove` / `pointerleave` on the root; a
  screen with no hovering pointer counts as over it) and `document.hasFocus()`. At rest the turn is drawn at 24 fps while
  the window has focus and the pointer is over the picture, 5 fps otherwise. Pointer entering or window focus draws the
  next frame at once (`kick`). A rest frame turns by the whole time since the last one (capped 0.5 s), so the speed is the
  same. Anything else moving (drag, inertia, zoom, camera, growth) is full rate as before. Hidden: none, as before.
- Tests: `tests/model.test.ts`, "the tree at rest".

## How it was checked
- The page's own tests from the scratch copy with the app's Vitest: 47 passed (38 before; 9 new). `tsc` over the scratch
  copy with the app's compiler options: clean. The app's `src/components/context` tests with
  `ORBITAL_PROJECT_PAGE_SRC` pointing at the scratch copy: 45 passed.
- Browser: app Vite started with `ORBITAL_PROJECT_PAGE_SRC=<scratch copy>` against an isolated daemon; headless Chromium.
  - (a) 1440x900 and 1100x700, light/dark, en/zh, 16-file and 2,903-file projects: no root name within 18 px of the canvas
    bottom, no two root boxes overlap, in all 16 cases. `shots\fa-*-tree-*.png`, `shots\fa-*-roots-zoom.png`.
  - (b) both sizes, folders report / docs / scripts: after the first click the star is above the sheet, the canvas (not
    the sheet) is under the pointer, the tooltip names the file, the second click opens that file; Esc returns the rise
    to 0. `shots\fb-*-chosen-*.png` (taken before the tooltip flip was added; the flip was type-checked, not re-shot).
  - (c) empty project, 4 theme/locale combos: four disabled words with the title, no request, no console error.
    `shots\p2-*-empty-page.png`.
  - (d) 2,903-file project, 10 s windows:

    | state | rAF/s before | rAF/s after | main thread before | main thread after |
    |---|---|---|---|---|
    | pointer outside, focused | 18-20 | 4.8 | 33% shell / 10% full | 8.6% shell / 2.9% full |
    | pointer over, focused | 18-20 | 17.5 | 33% / 10% | 33.6% / 10.3% |
    | pointer over, not focused | 18-20 | 4.9 | 33% / 10% | 9.1% / 2.9% |
    | hidden (simulated) | 0 | 0 | 0 | 0 |

    ("shell" = headless shell, software raster; "full" = full Chromium headless.) Turn speed measured 0.0415-0.0425 rad/s
    in all three drawn states against 2pi/150 = 0.0419. After focus returns or the pointer enters, 3 frames were requested
    within 120 ms. "Not focused" and "hidden" were simulated by overriding `document.hasFocus` / `document.hidden`.

## Not changed / to know
- The CSS mask at the tree's foot, the sheet's height, and the galaxy's layout numbers are untouched.
- At 5 fps the outer leaves of a large tree step about 3 px a frame; this is only while the pointer is elsewhere or the
  window is not in use.
- Not run: the plugin's own `node --test` runner and the plugin dashboard host (neither is on this machine); a real
  unfocused window; touch devices.
- After the sync the app's `ContextFileView` "not written yet" state (app side of defect 3) stays as a second line of
  defence for the tree's roots and any other caller; no app test needs changing (host tests pass against this copy).
