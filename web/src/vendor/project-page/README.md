# The project page (shared): edit it in the Orbit plugin repo, `web/src/project-page/`

> The Orbital app carries a byte-identical copy of this folder at `web/src/vendor/project-page/`, written only by the
> app's `scripts/sync_project_page.py`. **Never edit the copy**: the app's test `tests/unit/test_project_page_vendor.py`
> fails when a copied file differs from its manifest. Edit here, then run the sync in the app.

One body of code for a project's page: the Orbit plugin's dashboard (`#project=<id>`) and the Orbital app's project
landing (above the composer) both render `ProjectPage` from this folder. It holds both pictures (the tree, seen from 30° above
and the orbit, a galaxy of the project's files: `orbit/`) and their switch, the figures, the line of navigation, the artifact sheet, the styles, the data type,
the pure model, its words, and its tests. It imports nothing from either host.

## The host interface (`host.ts`, `ProjectPageProps`)

| Prop | What the host gives |
|---|---|
| `data` | the page's data (`data.ts`), already fetched; `null` until the first answer. A new object is the refresh: the page keeps where it is and draws what was added |
| `name`, `folder`, `folderTitle` | the head, shown before the data arrives |
| `locale` | `'zh'` or `'en'`; the page has its own catalog (`strings.ts`, zh the source of truth) |
| `theme` | `'light'` or `'dark'` |
| `openFile(rel)` | open a file of the project by its path relative to the folder (an artifact, or a memory file such as `orbital/DECISIONS.md`) |
| `openSession?(id)` | open one of the project's sessions (`PageSession.id`): the orbit's session points; absent (the plugin), they are only pointed at |
| `agentName(slug)`, `agentMark(slug)` | an agent's name; its mark for the canvas and tooltips (`{src?, color, letter, tile?}`) |
| `Logo` | an agent's mark as the host's own component, in the figures and rows |
| `picture?` | `{view, onView}` when the host keeps the Tree / Orbit choice (the plugin, in its address); default: the page's, remembered on the device |
| `figuresExtra?` | under the figures (the plugin: Start and Record) |
| `tabs?` | more items on the line under the picture, before 产出, each raising the sheet with its own body (`size: 'full'` covers the picture) |
| `initialSheet?` | the sheet open when the page opens: `'artifacts'` or a tab's key (the plugin's `&sessions` links) |
| `saveImage?` | `{icon, name}`: the tree's Save image, with that brand on the saved picture; absent: no button |
| `covered?()` | true while the host shows something over the page (a file it opened): the sheet stays up under it |

The page needs a height: its root (`.cx`) is a flex column that fills what the host gives it.

## Theme: the CSS variables a host defines (on an ancestor of `.cx`)

`--pp-ink` (text), `--pp-ink-2` (secondary text), `--pp-muted`, `--pp-paper` (the page's background), `--pp-hover`,
`--pp-accent` (focus, switches), `--pp-warn` (a memory file over its budget), `--pp-mono` (the folder and paths font),
`--pp-tile` (the small tile some marks sit on), and optionally `--pp-sheet` (the sheet's background; default
`--pp-paper`) and `--pp-border`. The galaxy's own colours (`--pp-g-*`: the night, the neutral files, memory, the names'
halo) are the page's, light and dark, set in `project-page.css`; the agents' are the Tree's (`canopy/agents.ts`). A host
drawing spheres elsewhere with `orbit/sphere.ts` defines `--pp-o-*` on its own root.

**The night.** In dark, with the Orbit up, the page sets `data-night` on `.cx` and stands on `--pp-g-night` (#0A0C12),
deeper than a card: the accepted look depends on it. A host may give its own card the same while that attribute is
there (the app does, `:has(.cx[data-night])` in its `projectPageTheme.css`).

## The Orbit (`orbit/`)

Every file in the folder is a star, the files of one main folder (the Tree's `treeUnits`) a swarm, memory the core,
each recorded edit a grain and each session a point; nothing decorative, no painted fog. Ported from the accepted
prototype (`~/orbital-wt/run/1201-cosmos-band4/`), numbers unchanged: `galaxyData.ts` (data → facts), `points.ts`
(the points), `scale.ts` (the size rule), `layout.ts` (orbits, the size rule applied, the fit; built in slices),
`view.ts` (where each point is for a view), `paint.ts` (halos and cores), `names.ts`, `strip.ts` (the bottom row and
the strands), `hit.ts` (a 12 px grid), `choice.ts` (what a click and Esc do), `tip.ts`, `galaxy.ts` (canvases, pointer,
the frame loop and its power rules). `Orbit.tsx` is its React side.

## The data: one shape, two backends

`data.ts` is the type; `sample.json` is one answer of it with notes (`_shape`: what may be null, what may be absent,
which objects are maps). Each backend has a test that runs its real output through `check_shape.py`: the same keys
and JSON types, nothing missing, nothing more than that backend's listed extras. A field added on one side therefore
fails the other side's test until it follows (change `data.ts`, `sample.json` and both backends together).

- The app: `GET /api/v2/projects/{id}/context` (`agent_os/context_page/`), `tests/unit/test_context_page_shape.py`.
- The plugin: `GET /api/plugin/projects/{id}` once `status` is `ready` (`src/orbital_plugin/dashboard/project.py`),
  `tests/test_project_page_shape.py`.
- `tokens_by_day` is optional: the plugin cannot date its token figures, so it leaves it out and the page shows no
  today figure and no growth line there.

## How the app gets it

`scripts/sync_project_page.py` in the app repo copies every file of this folder into `web/src/vendor/project-page/`
and writes `MANIFEST.json` there (the source, its commit, a SHA-256 per file). `--from <plugin checkout>` reads the
files as they are on disk; `--commit <ref>` reads them from the plugin's git history; `--check` compares and writes
nothing. The app imports `@orbital/project-page/…`, which Vite and TypeScript point at the copy.

To see one edit in both hosts while working: start the app's Vite with
`ORBITAL_PROJECT_PAGE_SRC=<plugin checkout>/web/src/project-page`; `@orbital/project-page` then points at the plugin's
own folder (live reload), and the copy is left alone. Off by default. Run the sync before committing the app.

## Tests

`tests/*.test.ts` run in both hosts' runners (`tests/harness.ts`): the app's `npm test` (Vitest) and the plugin's
`node --test` (`tests/test_launcher_panel.py` runs them). They cover the pure rules; each host tests its own adapter.

## Review hooks

`?pp-growth=text` shows the growth row as plain text (first day · today's change) instead of the curve, for comparing
the two. On the tree's canvas, `__canopy.yaw(v)` sets the turn and `__canopy.extent()` reports where the drawn tree
reaches (the framing check over a turn); `__canopy.leafNames()` lists a small project's named leaves;
`__canopy.info()` also tells the slow turn (`turn`: 0 standing still, 1 turning; `turnWanted`; `loop`: `frame`, `timer`
or `none`). A project's tree stands still (`none` once drawn), opened at the turn that hides the fewest leaves
(canopy/scene.ts `fullestYaw`); a drag turns it. Only the forest turns by itself. Its rule (bits.ts `turnWanted`): it turns while the window is in front and the pointer is not over
the picture, slows to a stop over half a second under the pointer or with another window in front, and stands still
with no frame or timer running then and while the page is hidden. "In front" is one rule for both pictures (bits.ts
`inFront`, read through `watchFront`: the window's last focus or blur event, or `document.hasFocus()`; typing in a host's
composer, a tooltip or the sheet keep it in front). The orbit's slow turn stands still behind another window too, easing
to a stop as under the pointer (orbit/view.ts `driftPaused`), then placing nothing and scheduling no frame or timer; back
in front it picks up from where it stood, with no rebuild. On the orbit's
canvas, `__galaxy()` reports the drawn picture (build time, scale, view, names, marks, swarms, where a file or a point of
a kind is) and has `setView(tilt, turn)` and `bench(n)` for screenshots and frame times (`bench(n, true)`: a frame that
keeps the points as placed, what a pointer move costs), and `placings()`, how often the points have been placed: a frame
the pointer asks for does not place them (orbit/view.ts `placeDue`).
