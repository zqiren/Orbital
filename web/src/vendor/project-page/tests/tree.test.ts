// SPDX-License-Identifier: GPL-3.0-or-later
//
// The Tree's drawing (canopy/render.ts) works out once what does not change from frame to frame (each file's edits, the
// folders' projected places, the leaves sorted by depth band): a frame drawn on buffers that have drawn other frames
// must be the very frame a fresh scene draws. Checked on a recording context (every call and its numbers).

import { eq, ok, test } from './harness.ts';
import { buildScene, fullestYaw, hash, type TreeIn } from '../canopy/scene.ts';
import { treeAgents } from '../canopy/agents.ts';
import { render, type Frame, type ViewState, type Words } from '../canopy/render.ts';

type Log = string[];
const num = (v: unknown) => (typeof v === 'number' ? +v.toFixed(4) : typeof v === 'string' ? v : typeof v);
/** a 2D context that records every call (and every style set) */
function recorder(log: Log): CanvasRenderingContext2D {
  const state: Record<string | symbol, unknown> = {};
  return new Proxy(state, {
    get: (_t, k) => {
      if (k === 'measureText') return (s: string) => ({ width: String(s).length * 6 });
      if (typeof k === 'symbol' || k in state) return state[k];
      return (...a: unknown[]) => { log.push(`${String(k)}(${a.map((x) => (x instanceof P2 ? `path#${x.id}:${x.ops.join(';')}` : num(x))).join(',')})`); };
    },
    set: (_t, k, v) => { state[k] = v; log.push(`${String(k)}=${num(v)}`); return true; },
  }) as unknown as CanvasRenderingContext2D;
}
let ids = 0;
class P2 { id = ids++; ops: string[] = []; constructor() { return new Proxy(this, { get: (t, k) => (k in t ? (t as never)[k] : (...a: unknown[]) => { t.ops.push(`${String(k)}(${a.map(num).join(',')})`); }) }); } }

function project(n = 400): TreeIn {
  const dirs = ['', 'docs', 'docs/specs', 'out', 'a/b/c', 'share/x', 'strategy'];
  const files = [];
  for (let i = 0; i < n; i++) {
    const d = dirs[Math.floor(hash('d' + i) * dirs.length)];
    files.push({ path: (d ? d + '/' : '') + `f${i}.md`, ed: [i % 3 ? 2 : 0, i % 5 ? 0 : 1], fresh: i % 13 === 0, t: i * 1000 });
  }
  return { id: 'p', key: 'p', name: 'p', born: 0, files };
}

test('tree drawing: a frame on buffers that drew other frames is the frame a fresh scene draws', () => {
  const g = globalThis as { Path2D?: unknown };
  const had = g.Path2D; g.Path2D = P2;
  try {
    const AG = treeAgents(['claude-code', 'codex'], () => undefined, () => {});
    const words: Words = { files: (n) => `${n} files`, story: () => '' };
    const fit = { cx: 540, cy: 320, fitW: 620, fitH: 560 };
    const frame: Frame = { W: 1080, H: 640, u: 1, fit: { all: fit, project: fit }, anchors: [[200, 300], [880, 300]], focus: { cx: 540, cy: 320, r: 220 }, cb: null, avoid: [] };
    const view = (yaw: number): ViewState => ({ yaw, pitch: 0.52, zoom: 1, panX: 0, panY: 0 });
    const draw = (sc: ReturnType<typeof buildScene>, yaw: number) => { const log: Log = []; ids = 0; render(recorder(log), sc, view(yaw), frame, { dark: false, AG, words, names: true }); return log; };
    const used = buildScene([project()], 'project', 2);
    for (const y of [0.1, 1.7, 3.3]) draw(used, y);   // the turn goes on
    const a = draw(used, 2.2), b = draw(buildScene([project()], 'project', 2), 2.2);
    ok(a.length > 1000, `a real frame (${a.length} calls)`);
    eq(a.length, b.length, 'as many calls');
    const at = a.findIndex((x, i) => x !== b[i]);
    eq(at, -1, at >= 0 ? `call ${at}: ${a[at]} vs ${b[at]}` : 'the same frame');
  } finally { g.Path2D = had; }
});

test('tree at rest: it is looked at from the turn that hides the fewest leaves, the same one each time', () => {
  const seen = (sc: ReturnType<typeof buildScene>, yaw: number, pitch = 0.52) => {
    const q = sc.fin.rh / 75, c = Math.cos(yaw), s = Math.sin(yaw), cells = new Set<string>();
    for (let i = 0; i < sc.nL; i++) {
      const x = sc.L.x[i] * c + sc.L.z[i] * s, z = -sc.L.x[i] * s + sc.L.z[i] * c;
      cells.add(`${Math.round(x / q)},${Math.round((sc.L.y[i] * Math.cos(pitch) - z * Math.sin(pitch)) / q)}`);
    }
    return cells.size;
  };
  const sc = buildScene([project(1200)], 'project', 2), yaw = fullestYaw(sc, 0.52);
  eq(fullestYaw(buildScene([project(1200)], 'project', 2), 0.52), yaw, 'the same files, the same turn');
  for (let a = 0; a < 24; a++) ok(seen(sc, sc.yaw0 + a / 24 * Math.PI * 2) <= seen(sc, yaw), `turn ${a} shows no more`);
  const bare = buildScene([{ ...project(0) }], 'project', 2);
  eq(fullestYaw(bare, 0.52), bare.yaw0, 'no files: the turn it always had');
});
