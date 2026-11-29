// SPDX-License-Identifier: GPL-3.0-or-later
//
// The shared tests run under either host's runner with no import of it: the
// app's Vitest (its `it` is a global there) and the plugin's `node --test`
// (loaded here when there is no global `it`). The checks are plain throws, so
// neither runner's assertion library is needed.

type Reg = (name: string, fn: () => void | Promise<void>) => void;

const g = globalThis as { it?: Reg };
const nodeTest = 'node:' + 'test';   // a name the bundler leaves alone; only node reaches it
export const test: Reg = g.it ?? ((await import(/* @vite-ignore */ nodeTest)) as { test: Reg }).test;

const show = (v: unknown) => JSON.stringify(v);

export function eq(actual: unknown, expected: unknown, what = ''): void {
  if (show(actual) !== show(expected)) throw new Error(`${what ? what + ': ' : ''}expected ${show(expected)}, got ${show(actual)}`);
}

export function ok(cond: unknown, what: string): void {
  if (!cond) throw new Error(what);
}

export function near(actual: number, expected: number, digits = 2, what = ''): void {
  if (!(Math.abs(actual - expected) < 10 ** -digits / 2)) throw new Error(`${what ? what + ': ' : ''}expected ≈${expected}, got ${actual}`);
}
