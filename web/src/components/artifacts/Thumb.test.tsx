// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';

const asked: string[] = [];
let imageChars = 10;
vi.mock('../../config', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../config')>()),
  api: vi.fn(async (path: string) => {
    asked.push(path);
    return { type: 'image', mime: 'image/png', content: 'A'.repeat(imageChars) };
  }),
}));

import Thumb from './Thumb';
import type { ArtifactItem } from './artifactsModel';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const item = (path: string) =>
  ({ path, name: path, kind: 'image', size: 10, at: '2026-12-26T00:00:00Z', mtime: 1 }) as unknown as ArtifactItem;

let root: Root;
let box: HTMLDivElement;
beforeEach(() => {
  asked.length = 0;
  box = document.createElement('div');
  root = createRoot(box);
});
afterEach(() => act(() => root.unmount()));

/** Shows these cards (and no others) and waits until each is drawn. */
async function show(project: string, paths: string[]) {
  await act(async () => root.render(paths.map((p) => <Thumb key={p} projectId={project} item={item(p)} />)));
  await vi.waitFor(async () => {
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });
    expect(box.querySelectorAll('[data-drawn="img"]').length).toBe(paths.length);
  }, 20_000);
}
const names = (from: number, to: number) => Array.from({ length: to - from }, (_, i) => `f${from + i}.png`);

it('400 thumbnails are kept: the oldest is fetched again, a recent one is not', async () => {
  imageChars = 10;
  await show('count', names(0, 401));
  expect(asked.length).toBe(401);
  await show('count', []);
  await show('count', ['f400.png', 'f1.png']);
  expect(asked.length).toBe(401);
  await show('count', ['f0.png']);
  expect(asked.length).toBe(402);
}, 30_000);

it('large images are capped by size, and a card on screen stays drawn', async () => {
  imageChars = 30 * 1024 * 1024; // four fit in 128 MB
  await show('bytes', ['f0.png']);
  const first = box.querySelector('img');
  for (let n = 2; n <= 5; n++) await show('bytes', names(0, n));
  expect(asked.length).toBe(5);
  expect(box.querySelector('img')).toBe(first); // evicted, still on screen
  await show('bytes', []);
  await show('bytes', ['f4.png']);
  expect(asked.length).toBe(5);
  await show('bytes', ['f0.png']);
  expect(asked.length).toBe(6);
}, 30_000);
