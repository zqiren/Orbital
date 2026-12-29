#!/usr/bin/env node
// Orbital — fresh-install test: a made-up old-layout project memory
// (memory_seed/) and the check that an upgrade kept all of it.
//
// No model, no key, no app: plain files. scenario.mjs calls plant() before the
// new build is installed and check() after its first use of the project. By hand:
//
//   node memory-check.mjs plant <project folder>
//   node memory-check.mjs check <project folder>      (exit 1 when anything is wrong)
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { ARCHIVES, LIVE, parseNotes, topicsState } from './lib/memory.mjs';

export const SEED = path.join(path.dirname(fileURLToPath(import.meta.url)), 'memory_seed');
// Orbital's note that an old project went through the asks migration. The
// released app writes it at its first restart; without it the new build's start
// refreshes the header of PROJECT_STATE.md before the first use.
const ASKS_MARKER = '.asks-migrated.json';
const OLD = [...LIVE, ...ARCHIVES]; // the files whose notes go to topics

const words = (s) => s.split(/\s+/).filter(Boolean).join(' ');
const short = (n) => `"${n.first.slice(0, 80)}" (${n.from})`;

/** Every .md file under `root`, relative, with "/" on every system; hidden ones left out. */
function mdFiles(root, skip = () => false) {
  const out = [];
  const walk = (rel) => {
    for (const e of fs.readdirSync(path.join(root, rel), { withFileTypes: true })) {
      const r = rel ? `${rel}/${e.name}` : e.name;
      if (e.name.startsWith('.') || skip(r)) continue;
      if (e.isDirectory()) walk(r);
      else if (e.name.endsWith('.md')) out.push(r);
    }
  };
  walk('');
  return out.sort();
}

const notesOf = (root, rel) =>
  parseNotes(fs.readFileSync(path.join(root, rel), 'utf8')).map((n) => ({ from: rel, first: n.first, words: words(n.text), id: n.labels.id }));

/** Lines that point at notes and hold none: the index, and each topic's list and header. */
const isMap = (rel) => rel === 'INDEX.md' || /^topics\/[^/]+\/_(list|topic)\.md$/.test(rel);

export const seededNotes = (seed = SEED) => mdFiles(seed, isMap).flatMap((rel) => notesOf(seed, rel));

const backups = (orbital) => {
  const home = path.join(orbital, 'backups');
  return fs.existsSync(home) ? fs.readdirSync(home).filter((n) => n.startsWith('before-topics-')).sort() : [];
};

/** Put the seed in the project, over what is there. Returns the files written. */
export function plant(workspace, seed = SEED) {
  const orbital = path.join(workspace, 'orbital');
  if (backups(orbital).length || topicsState(orbital)) throw new Error(`${orbital} was already changed to topics; the seed has to come first`);
  const files = [...mdFiles(seed), ASKS_MARKER];
  for (const rel of files) {
    const to = path.join(orbital, rel);
    fs.mkdirSync(path.dirname(to), { recursive: true });
    fs.copyFileSync(path.join(seed, rel), to);
  }
  return files;
}

/** `{problems, summary}`: what is wrong with the project's memory after its first use. */
export function check(workspace, seed = SEED) {
  const orbital = path.join(workspace, 'orbital');
  const problems = [];

  const names = backups(orbital);
  if (names.length !== 1 || names[0].endsWith('.tmp')) problems.push(`backup: want one finished before-topics-* folder, found ${names.join(', ') || 'none'}`);
  const files = mdFiles(seed);
  for (const rel of names.length ? files : []) {
    const copy = path.join(orbital, 'backups', names[0], rel);
    if (!fs.existsSync(copy)) problems.push(`backup: ${rel} is missing`);
    else if (!fs.readFileSync(copy).equals(fs.readFileSync(path.join(seed, rel)))) problems.push(`backup: ${rel} is not byte-identical to the seed`);
  }

  const state = topicsState(orbital);
  if (!state?.adopted) problems.push('.topics.json does not say the project was changed to topics');
  else if (names.length && state.backup !== `backups/${names[0]}`) problems.push(`.topics.json names the backup ${state.backup}, not backups/${names[0]}`);

  const now = mdFiles(orbital, (rel) => rel === 'backups' || isMap(rel)).flatMap((rel) => notesOf(orbital, rel));
  const wanted = seededNotes(seed);
  const at = { 'its own file': 0, 'a topic': 0, 'the tray': 0 };
  let waiting = 0;
  for (const note of wanted) {
    const hits = now.filter((n) => n.words === note.words);
    if (!hits.length) {
      problems.push(`LOST: ${short(note)}`);
      continue;
    }
    if (hits.length > 1) {
      problems.push(`DOUBLED: ${short(note)} is in ${hits.map((h) => h.from).join(', ')}`);
      continue;
    }
    const [hit] = hits;
    if (note.id && hit.id !== note.id) problems.push(`id: ${short(note)} had ${note.id}, now ${hit.id}`);
    if (hit.from === note.from) {
      at['its own file'] += 1;
      if (!OLD.includes(note.from)) continue;
      if (hit.id && state?.pending?.[note.from]?.includes(hit.id)) waiting += 1;
      else problems.push(`not queued for sorting: ${short(note)}`);
    } else if (OLD.includes(note.from) && hit.from.startsWith('topics/')) {
      at[hit.from === 'topics/_tray.md' ? 'the tray' : 'a topic'] += 1;
    } else problems.push(`misplaced: ${short(note)} is in ${hit.from}`);
  }

  // A file keeps the line endings it had.
  for (const rel of files) {
    const f = path.join(orbital, rel);
    if (!fs.existsSync(f) || !fs.readFileSync(path.join(seed, rel), 'utf8').includes('\r\n')) continue;
    if (/(^|[^\r])\n/.test(fs.readFileSync(f, 'utf8'))) problems.push(`line endings: ${rel} had CRLF throughout and now has LF lines`);
  }

  const places = Object.entries(at).map(([k, v]) => `${v} in ${k}`).join(', ');
  return { problems, summary: `${wanted.length} seeded notes: ${places}; ${waiting} queued for sorting; backup ${names.join(', ') || 'none'} (${files.length} files compared)` };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [what, workspace] = process.argv.slice(2);
  if (!['plant', 'check'].includes(what) || !workspace) {
    console.error('usage: node memory-check.mjs plant|check <project folder>');
    process.exit(2);
  }
  if (what === 'plant') console.log(`planted ${plant(workspace).join(', ')}`);
  else {
    const { problems, summary } = check(workspace);
    console.log(summary);
    for (const p of problems) console.error(p);
    process.exit(problems.length ? 1 : 0);
  }
}
