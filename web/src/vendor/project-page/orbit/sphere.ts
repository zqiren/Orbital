// SPDX-License-Identifier: GPL-3.0-or-later
//
// A folder (or a project) as a sphere: the drawing the Orbit pictures share
// (this page's Orbit; the plugin's front page and its rows' miniatures use the
// same code). Lifted from the plugin's prototype
// (prototypes/dashboard/concepts/orbit-switch/index.html, "drawing"), its
// rules unchanged. The colours are CSS variables read from the element given
// to readColours: --pp-o-* (project-page.css defines them under .cx; a host
// drawing spheres elsewhere defines them on its own root).

/** Each agent's paint (a variable on the page) and, where it has one, its opacity variable. */
const PAINT: Record<string, { paint: string; alpha?: string }> = {
  'claude-code': { paint: '--pp-o-cc' }, codex: { paint: '--pp-o-cx', alpha: '--pp-o-cx-a' }, cursor: { paint: '--pp-o-cu' },
  'kimi-code': { paint: '--pp-o-ki' }, 'minimax-code': { paint: '--pp-o-mm' }, orbital: { paint: '--pp-o-or' }, pi: { paint: '--pp-o-pi' },
};

export interface OrbitProject {
  key: string;
  name: string;
  /** Tokens per agent. */
  tok: Record<string, number>;
  tokT: number;
  /** Added recently (the pale layer: this page's last 7 days; the plugin's front page: since the last visit). */
  tokNewT: number;
  /** Days since its last activity; null when it has none. */
  days: number | null;
}

export interface Colours {
  paper: string; ink: string; ink2: string; muted: string; orbit: string; orbitHi: string;
  dust: string; shell: string; body: string; you: string;
  gloss: number; shade: number; dimmed: number; pale: number;
  col: Record<string, string>; aA: Record<string, number>;
}

/* ------------------------------------------------------------------ helpers (lifted) */

export const smooth = (x: number) => { x = Math.max(0, Math.min(1, x)); return x * x * (3 - 2 * x); };
export const ease = (t: number) => (t < 1 ? 1 - Math.pow(1 - t, 1.7) : 1);
export function mulberry32(a: number) {
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export const hashStr = (s: string) => {
  let h = 2166136261;
  for (const ch of String(s)) h = Math.imul(h ^ ch.codePointAt(0)!, 16777619);
  return h >>> 0;
};
const sum = (a: number[]) => a.reduce((s, x) => s + x, 0);

const cssOf = (el: Element, name: string) => getComputedStyle(el).getPropertyValue(name).trim();

export function readColours(root: Element, agents: string[]): Colours {
  const c = (n: string) => cssOf(root, n);
  return {
    paper: c('--pp-o-paper'), ink: c('--pp-o-ink'), ink2: c('--pp-o-ink-2'), muted: c('--pp-o-muted'), orbit: c('--pp-o-orbit'),
    orbitHi: c('--pp-o-orbit-hi'), dust: c('--pp-o-dust'), shell: c('--pp-o-shell'), body: c('--pp-o-body'), you: c('--pp-o-you-ring'),
    gloss: +c('--pp-o-gloss'), shade: +c('--pp-o-shade'), dimmed: +c('--pp-o-dimmed'), pale: +c('--pp-o-pale'),
    col: Object.fromEntries(agents.map((a) => [a, c(PAINT[a]?.paint ?? '--pp-o-other')])),
    aA: Object.fromEntries(agents.map((a) => { const v = PAINT[a]?.alpha; return [a, v ? +c(v) || 1 : 1]; })),
  };
}

export function prepare(canvas: HTMLCanvasElement, w: number, h: number) {
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext('2d')!; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); return ctx;
}

/** More tokens is never smaller; the biggest is at most five times as wide as one with almost none. */
export const sizeR = (t: number, rMax: number, tokMax: number) =>
  rMax * (0.2 + 0.8 * Math.sqrt(tokMax > 0 ? Math.max(0, t) / tokMax : 0));

/** [outer radius, where the layer of growth starts] */
export function shellOf(p: OrbitProject, rMax: number, tokMax: number): [number, number] {
  const r = sizeR(p.tokT, rMax, tokMax);
  if (!p.tokNewT) return [r, r];
  return [r, Math.min(sizeR(p.tokT - p.tokNewT, rMax, tokMax), r - Math.max(rMax * 0.075, r * 0.13, 2))];
}

/** where the bands of a disc must be cut so each band's area is its agent's share */
function cutsOf(fr: number[]) {
  const F = (y: number) => (Math.asin(y) + y * Math.sqrt(1 - y * y) + Math.PI / 2) / Math.PI;
  const out = [-1]; let acc = 0;
  for (let i = 0; i < fr.length - 1; i++) {
    acc += fr[i]; let lo = -1, hi = 1;
    for (let j = 0; j < 32; j++) { const m = (lo + hi) / 2; if (F(m) < acc) lo = m; else hi = m; }
    out.push((lo + hi) / 2);
  }
  out.push(1); return out;
}
const TILT_B = -0.3;   // the bands lean a little, as a planet's do

/** one project: its agents as bands, shaded as a sphere; around it, apart by a hairline, the layer of growth */
export function paintSphere(ctx: CanvasRenderingContext2D, x: number, y: number, r: number, rin: number,
  by: Record<string, number>, agents: string[], C: Colours, o: { focus?: string | null; alpha?: number } = {}) {
  if (r < 0.4) return;
  const parts = agents.filter((a) => by[a] > 0), tot = sum(parts.map((a) => by[a])), A = o.alpha == null ? 1 : o.alpha;
  const shell = rin < r - 0.05, gap = shell ? Math.min(1.4, Math.max(0.7, (r - rin) * 0.3)) : 0, rc = Math.max(0.4, shell ? rin - gap : r);
  const fd = (a: string) => (!o.focus || o.focus === a ? 1 : C.dimmed);
  ctx.save();
  if (shell) {
    ctx.globalAlpha = A; ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.arc(x, y, rin, 0, Math.PI * 2, true);
    if (parts.length) {
      /* the same bands, carried out past the hairline, pale: the body as it is now, its newest layer lighter */
      ctx.save(); ctx.clip('evenodd'); ctx.translate(x, y); ctx.rotate(TILT_B);
      const ys = cutsOf(parts.map((a) => by[a] / tot));
      parts.forEach((a, i) => {
        ctx.globalAlpha = A * C.aA[a] * fd(a) * C.pale; ctx.fillStyle = C.col[a];
        const y0 = i ? ys[i] * rc : -r - 1, y1 = i < parts.length - 1 ? ys[i + 1] * rc : r + 1; ctx.fillRect(-r - 1, y0, 2 * r + 2, y1 - y0);
      });
      ctx.restore();
    } else { ctx.fillStyle = C.shell; ctx.fill('evenodd'); }
  }
  ctx.beginPath(); ctx.arc(x, y, rc, 0, Math.PI * 2);
  ctx.globalAlpha = A; ctx.fillStyle = parts.length ? C.paper : C.body; ctx.fill();
  if (parts.length) {
    ctx.save(); ctx.clip(); ctx.translate(x, y); ctx.rotate(TILT_B);
    const ys = cutsOf(parts.map((a) => by[a] / tot));
    parts.forEach((a, i) => {
      ctx.globalAlpha = A * C.aA[a] * fd(a); ctx.fillStyle = C.col[a];
      const y0 = ys[i] * rc - 0.3, y1 = ys[i + 1] * rc + 0.3; ctx.fillRect(-rc - 1, y0, 2 * rc + 2, y1 - y0);
    });
    ctx.globalAlpha = A; ctx.fillStyle = C.paper; const hw = rc < 6 ? 0.45 : rc < 12 ? 0.7 : 0.9;
    for (let i = 1; i < parts.length; i++) ctx.fillRect(-rc - 1, ys[i] * rc - hw / 2, 2 * rc + 2, hw);
    ctx.restore();
  }
  // light from the upper left, a little shade toward the lower right
  ctx.globalAlpha = A;
  let g = ctx.createRadialGradient(x - rc * 0.42, y - rc * 0.46, 0, x - rc * 0.42, y - rc * 0.46, rc * 1.35);
  g.addColorStop(0, `rgba(255,255,255,${C.gloss})`); g.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = g; ctx.fill();
  g = ctx.createRadialGradient(x + rc * 0.15, y + rc * 0.2, rc * 0.45, x, y, rc * 1.02);
  g.addColorStop(0, 'rgba(0,0,0,0)'); g.addColorStop(1, `rgba(0,0,0,${C.shade})`);
  ctx.fillStyle = g; ctx.fill();
  ctx.restore();
}
