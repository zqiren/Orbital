// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * A long text paste (2026-12): the composer shows it as a chip and the text
 * travels INSIDE the message, never as a file. One block per paste, after
 * everything else the composer writes (the typed words, then the annotation
 * quotes block), each on its own paragraph:
 *
 *   typed words
 *
 *   <pasted_text chars="5123">
 *   …the pasted text, verbatim…
 *   </pasted_text>
 *
 *   <pasted_text chars="88">
 *   …
 *   </pasted_text>
 *
 * Why a length and not escaping: the pasted text is usually code or logs, and
 * the agent must read it byte for byte (its edit tool matches exact text), so
 * nothing inside is rewritten. `chars` is the text's length in Unicode code
 * points (Python's `len`, so a daemon-side parser would count the same). The
 * parser jumps exactly that far and then requires `\n</pasted_text>`, so a
 * `</pasted_text>`, an `<attached_files>` block, a quotes heading or anything
 * else inside the text cannot end the block early or be read as markup. A
 * block whose count does not match is not a block (the text shows as typed).
 *
 * The blocks are recognised only as a run that reaches the end of the
 * message (a daemon turn note may follow), and they are split off before any
 * other parser runs, so none of those parsers ever sees the pasted text.
 */

/** A paste this long (characters) becomes a chip. */
export const PASTE_CHIP_MIN_CHARS = 2000;
/** A paste with this many lines becomes a chip. */
export const PASTE_CHIP_MIN_LINES = 40;

const OPEN_HEAD = '<pasted_text chars="';
const CLOSE = '\n</pasted_text>';
const SEP = '\n\n';
/** What may follow the last block: whitespace and daemon turn notes. */
const TRAILER_RE = /^(?:\s*<(orbital_turn_note|orbital_picked_step|orbital_supervisor)>[\s\S]*?<\/\1>)*\s*$/;

/** Line count as a person reads it: a final newline starts no new line. */
export function pastedLineCount(text: string): number {
  if (!text) return 0;
  let n = 1;
  for (let i = 0; i < text.length; i++) if (text.charCodeAt(i) === 10) n++;
  if (text.charCodeAt(text.length - 1) === 10) n--;
  return n;
}

/** The clipboard's text as it is kept: CRLF / CR become LF. */
export function normalizePastedText(text: string): string {
  return text.replace(/\r\n?/g, '\n');
}

/** Is this paste long enough to become a chip? */
export function isLongPaste(text: string): boolean {
  return text.length >= PASTE_CHIP_MIN_CHARS || pastedLineCount(text) >= PASTE_CHIP_MIN_LINES;
}

/** UTF-8 size in bytes (the chip's size line). */
export function pastedByteSize(text: string): number {
  return new TextEncoder().encode(text).length;
}

function codePointLength(s: string): number {
  let n = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdbff && i + 1 < s.length) {
      const d = s.charCodeAt(i + 1);
      if (d >= 0xdc00 && d <= 0xdfff) i++;
    }
    n++;
  }
  return n;
}

/** The index `count` code points after `start`, or -1 past the end. */
function advanceCodePoints(s: string, start: number, count: number): number {
  let i = start;
  for (let k = 0; k < count; k++) {
    if (i >= s.length) return -1;
    const c = s.charCodeAt(i);
    if (c >= 0xd800 && c <= 0xdbff && i + 1 < s.length) {
      const d = s.charCodeAt(i + 1);
      if (d >= 0xdc00 && d <= 0xdfff) i++;
    }
    i++;
  }
  return i;
}

/** One block, exactly as it goes on the wire (no separators around it). */
export function buildPastedBlock(text: string): string {
  return `${OPEN_HEAD}${codePointLength(text)}">\n${text}${CLOSE}`;
}

/** `content` with the pasted blocks after it, each on its own paragraph. */
export function appendPastedBlocks(content: string, texts: readonly string[]): string {
  if (texts.length === 0) return content;
  const blocks = texts.map(buildPastedBlock).join(SEP);
  return content ? `${content}${SEP}${blocks}` : blocks;
}

/** Parse one block at `at`: its text and the index after its closing tag. */
function blockAt(s: string, at: number): { text: string; end: number } | null {
  if (!s.startsWith(OPEN_HEAD, at)) return null;
  let i = at + OPEN_HEAD.length;
  const digitsStart = i;
  while (i < s.length && s.charCodeAt(i) >= 48 && s.charCodeAt(i) <= 57) i++;
  if (i === digitsStart || i - digitsStart > 9) return null;
  const count = Number(s.slice(digitsStart, i));
  if (!s.startsWith('">\n', i)) return null;
  const bodyStart = i + 3;
  const bodyEnd = advanceCodePoints(s, bodyStart, count);
  if (bodyEnd < 0 || !s.startsWith(CLOSE, bodyEnd)) return null;
  return { text: s.slice(bodyStart, bodyEnd), end: bodyEnd + CLOSE.length };
}

/** A run of blocks from `at` to the end of `s` (trailer allowed), or null. */
function runAt(s: string, at: number): string[] | null {
  const texts: string[] = [];
  let i = at;
  for (;;) {
    const b = blockAt(s, i);
    if (!b) return null;
    texts.push(b.text);
    i = b.end;
    if (s.startsWith(SEP + OPEN_HEAD, i) && blockAt(s, i + SEP.length)) {
      i += SEP.length;
      continue;
    }
    return TRAILER_RE.test(s.slice(i)) ? texts : null;
  }
}

export interface PastedSplit {
  /** Everything before the blocks, their separator excluded. */
  head: string;
  /** The separator before the first block: `\n\n`, or '' at the start. */
  sep: string;
  /** The pasted texts, in order (empty when there are none). */
  pasted: string[];
}

/**
 * Split the trailing pasted blocks off a message. The earliest position that
 * starts a valid run reaching the end wins, so a block-like string inside a
 * pasted text never shadows the real block that contains it.
 */
export function splitPastedBlocks(content: string): PastedSplit {
  if (!content.includes(OPEN_HEAD)) return { head: content, sep: '', pasted: [] };
  let from = 0;
  for (;;) {
    const at = content.indexOf(OPEN_HEAD, from);
    if (at < 0) return { head: content, sep: '', pasted: [] };
    const sep = at === 0 ? '' : content.startsWith(SEP, at - SEP.length) ? SEP : null;
    if (sep !== null) {
      const pasted = runAt(content, at);
      if (pasted) return { head: content.slice(0, at - sep.length), sep, pasted };
    }
    from = at + 1;
  }
}

/** `head + sep` without the separator when a prefix parser left it at the end. */
export function dropPasteSeparator(region: string, sep: string): string {
  return sep && region.endsWith(sep) ? region.slice(0, -sep.length) : region;
}

/**
 * A preview cut from the start of a message (a session name the daemon
 * derived from 50 characters, a dispatch preview): its block, if any, is
 * usually cut short, so the full parser cannot match. Cut at the opening tag,
 * or at a cut-short start of one at the very end.
 */
export function stripPastedPreview(text: string): { text: string; pasted: boolean } {
  const tag = '<pasted_text';
  let from = 0;
  for (;;) {
    const i = text.indexOf('<', from);
    if (i < 0) return { text, pasted: false };
    if (i === 0 || /\s/.test(text[i - 1])) {
      const rest = text.slice(i).replace(/…+$/, '');
      if (rest.startsWith(tag) || (rest.length > 1 && tag.startsWith(rest))) {
        return { text: text.slice(0, i).trimEnd(), pasted: true };
      }
    }
    from = i + 1;
  }
}

/**
 * A session name the daemon derived from a message that carries a paste
 * (its first 50 characters, so the block is cut short): the typed words
 * before the block, or for a paste-only message the start of the pasted
 * text's first line. Null when nothing readable is left. A name with no
 * block comes back as it is.
 */
export function pastedAwareName(name: string): string | null {
  const r = stripPastedPreview(name);
  if (!r.pasted) return name;
  if (r.text) return r.text;
  const m = /^<pasted_text chars="\d+">\n([\s\S]*)$/.exec(name);
  if (!m) return null;
  const line = m[1].split('\n').find((l) => l.trim()) ?? '';
  return line.trim() || null;
}
