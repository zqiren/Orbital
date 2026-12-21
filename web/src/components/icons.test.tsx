// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * One icon weight (2026-12-21). Every line icon is drawn at ICON_STROKE (1px)
 * on screen, or ICON_STROKE_STRONG (1.5px) for a glyph on a filled coloured
 * surface, and both come from components/icons. These tests keep it that way:
 * nothing imports 'lucide-react' around the module, no other stroke width is
 * passed, and every icon is given its rendered `size` (absoluteStrokeWidth
 * works from `size`, so a CSS-only size would draw a thinner line).
 */

import { describe, it, expect } from 'vitest';
import { render } from '@testing-library/react';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';
import * as Icons from './icons';
import { Check, ICON_STROKE, ICON_STROKE_STRONG, Settings, svgStroke } from './icons';

const SRC = resolve(process.cwd(), 'src');

function walk(dir: string, out: string[] = []): string[] {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) {
      // A byte-identical copy of another repo (scripts/sync_project_page.py): never edited here.
      if (relative(SRC, p) === join('vendor', 'project-page')) continue;
      walk(p, out);
    } else if (/\.(ts|tsx)$/.test(name) && !/\.test\.(ts|tsx)$/.test(name)) {
      out.push(p);
    }
  }
  return out;
}

const FILES = walk(SRC).map((p) => ({ rel: relative(SRC, p), text: readFileSync(p, 'utf8') }));
const MODULE = join('components', 'icons.ts');

/** Drawings that are not UI line icons and keep their own stroke: logos,
 *  progress rings, the status mark, the stop glyph, the Workbench diagram. */
const OWN_STROKE: Record<string, string[]> = {
  [join('components', 'StopGlyph.tsx')]: ['{STROKE}'],
  [join('components', 'WeeklyUsageRing.tsx')]: ['{2}'],
  [join('components', 'ContextStrip.tsx')]: ['{2}', '{1.5}'],
  [join('components', 'SessionStatusGlyph.tsx')]: ['"2.5"'],
  [join('components', 'OrbitalMark.tsx')]: ['"12"'],
  [join('components', 'ProjectMark.tsx')]: ['{1}'],
  [join('components', 'sources', 'SourceMark.tsx')]: ['{4}'],
  [join('components', 'workbench', 'stage', 'Stage.tsx')]: ['b.sw', 'r.sw'],
};

/** Index just past the end of the JSX tag whose name ends at `i`. */
function tagEnd(s: string, i: number): number {
  let depth = 0;
  let quote: string | null = null;
  for (; i < s.length; i++) {
    const c = s[i];
    if (quote) {
      if (c === '\\') i++;
      else if (c === quote) quote = null;
    } else if (depth > 0) {
      if (c === '"' || c === "'" || c === '`') quote = c;
      else if (c === '{') depth++;
      else if (c === '}') depth--;
    } else if (c === '{') depth++;
    else if (c === '"' || c === "'") quote = c;
    else if (c === '>') return i + 1;
  }
  return s.length;
}

describe('components/icons: one icon weight', () => {
  it('draws the line at 1px on screen whatever the size', () => {
    const { container } = render(
      <>
        <Settings size={16} />
        <Settings size={24} />
        <Check size={10} strokeWidth={ICON_STROKE_STRONG} />
      </>,
    );
    const svgs = container.querySelectorAll('svg');
    expect(ICON_STROKE).toBe(1);
    expect(ICON_STROKE_STRONG).toBe(1.5);
    // stroke-width is in 24-grid units: drawn px = stroke-width × size / 24
    expect(Number(svgs[0].getAttribute('stroke-width')) * 16 / 24).toBeCloseTo(1, 5);
    expect(Number(svgs[1].getAttribute('stroke-width')) * 24 / 24).toBeCloseTo(1, 5);
    expect(Number(svgs[2].getAttribute('stroke-width')) * 10 / 24).toBeCloseTo(1.5, 5);
    // lucide's own class names stay, so selectors like svg.lucide-settings still work
    expect(svgs[0].classList.contains('lucide-settings')).toBe(true);
  });

  it('svgStroke gives a hand-drawn icon the same line', () => {
    expect(svgStroke(14) * 14 / 24).toBeCloseTo(1, 5);
    expect(svgStroke(11, 24, ICON_STROKE_STRONG) * 11 / 24).toBeCloseTo(1.5, 5);
    expect(svgStroke(14, 14)).toBe(1);
  });

  it('every export is an icon or one of the module helpers', () => {
    const helpers = new Set(['ICON_STROKE', 'ICON_STROKE_STRONG', 'svgStroke']);
    for (const [name, value] of Object.entries(Icons)) {
      if (helpers.has(name)) continue;
      expect(typeof value, name).toBe('object'); // a forwardRef component
    }
  });

  it("only components/icons imports 'lucide-react'", () => {
    const offenders = FILES.filter((f) => f.rel !== MODULE && /['"]lucide-react(\/[^'"]*)?['"]/.test(f.text)).map((f) => f.rel);
    expect(offenders).toEqual([]);
  });

  it('no stroke width other than the two weights is passed', () => {
    const offenders: string[] = [];
    for (const f of FILES) {
      if (f.rel === MODULE) continue;
      const own = OWN_STROKE[f.rel] ?? [];
      for (const m of f.text.matchAll(/\b(absoluteStrokeWidth|strokeWidth)\s*(=|:)\s*(\{[^}]*\}|"[^"]*"|[\w.]+)/g)) {
        const value = m[3];
        if (m[1] === 'absoluteStrokeWidth') { offenders.push(`${f.rel}: ${m[0]}`); continue; }
        if (value === '{ICON_STROKE_STRONG}' || value === '{ICON_STROKE}') continue;
        if (/^\{svgStroke\(/.test(value)) continue;
        if (own.includes(value)) continue;
        offenders.push(`${f.rel}: ${m[0]}`);
      }
    }
    expect(offenders).toEqual([]);
  });

  it('every icon is given its rendered size', () => {
    const offenders: string[] = [];
    for (const f of FILES) {
      if (!f.rel.endsWith('.tsx')) continue;
      const names = new Set<string>();
      for (const m of f.text.matchAll(/import\s*\{([^}]*)\}\s*from\s*'(?:\.{1,2}\/)+(?:components\/)?icons'/g)) {
        for (const part of m[1].split(',')) {
          const n = part.trim().replace(/^type\s+/, '');
          if (!n || /^type\s/.test(part.trim())) continue;
          const local = n.split(/\s+as\s+/).pop()!;
          if (/^[A-Z]/.test(local) && !/^ICON_/.test(local) && !/^Lucide/.test(local)) names.add(local);
        }
      }
      if (!names.size) continue;
      const tag = new RegExp(`<(${[...names].join('|')})(?=[\\s/>])`, 'g');
      for (const m of f.text.matchAll(tag)) {
        const start = m.index! + m[0].length;
        const attrs = f.text.slice(start, tagEnd(f.text, start));
        if (/(^|\s)size=/.test(attrs) || /\{\.\.\.\w+\}/.test(attrs)) continue;
        const line = f.text.slice(0, m.index).split('\n').length;
        offenders.push(`${f.rel}:${line} <${m[1]}>`);
      }
    }
    expect(offenders).toEqual([]);
  });
});
