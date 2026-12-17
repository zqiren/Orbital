// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Workspace-relative path detection for clickable chat links (spec 002).
 *
 * Given a candidate string (a markdown-link href or an inline-code span) and
 * the project's absolute `workspace`, decide whether it may name a file or
 * folder worth asking the daemon about: a workspace-relative path, an
 * absolute path under the workspace (stripped to its relative form), or
 * (2026-12-16) any other absolute or `~` path, sent as written: it may sit in
 * the session's worktree or outside the project, and only the daemon can
 * tell (it expands `~`; the browser never does).
 *
 * This is detection only, and deliberately loose: the daemon's batch check
 * (`pathCheckStore`, spec 213) is the gate, and nothing is a link until it
 * answers. The renderer decides card-vs-chip from `kind`.
 */

export type PathKind = 'card' | 'chip';

export interface DetectedPath {
  /**
   * What to hand to the daemon: a workspace-relative, forward-slash path, or
   * (with `absolute`) the absolute / `~` spelling as written, minus any
   * `:line` suffix.
   */
  relativePath: string;
  /** `card` for previewable artifacts; `chip` for source/other files and folders. */
  kind: PathKind;
  /** An absolute or `~` path the workspace prefix did not cover. */
  absolute?: true;
}

/**
 * Previewable artifact extensions → render as a card (§0.2). Everything else
 * workspace-pathy renders as an inline chip.
 */
const CARD_EXTENSIONS = new Set([
  'html',
  'htm',
  'png',
  'jpg',
  'jpeg',
  'gif',
  'svg',
  'webp',
  'csv',
  'md',
  'json',
]);

/** One path segment: letters and digits of any script, `_ . - ~ @ + , ( ) [ ]`, spaces. */
const SEGMENT_RE = /^[\p{L}\p{N}\p{M}_.\-~@+,()[\] ]+$/u;

/** A URL scheme with an authority (http://, https://, file://, …). */
const URL_SCHEME_RE = /^[a-z][a-z0-9+.-]*:\/\//i;

/** A Windows drive-absolute path after `\`→`/` normalization (e.g. `C:/...`). */
const WINDOWS_ABS_RE = /^[A-Za-z]:\//;

/** Never in a path a chat would name; always in a shell command. */
const SHELL_CHARS_RE = /[|&;<>$*?"`=\n\t]/;

/** Forward-slash-normalize for prefix comparison. */
function normalize(p: string): string {
  return p.replace(/\\/g, '/');
}

function stripTrailingSlash(p: string): string {
  return p.replace(/\/+$/, '');
}

/** Whether `raw` is spelled absolute or from `~` (either OS's separators). */
export function isAbsoluteSpelling(raw: string): boolean {
  const p = normalize(raw.trim());
  return (p.startsWith('/') && !p.startsWith('//')) || p === '~' || p.startsWith('~/') || WINDOWS_ABS_RE.test(p);
}

function extensionOf(name: string): string | null {
  const dot = name.lastIndexOf('.');
  if (dot <= 0 || dot === name.length - 1) return null;
  const ext = name.slice(dot + 1);
  return /^[A-Za-z0-9]{1,6}$/.test(ext) ? ext.toLowerCase() : null;
}

function kindOf(name: string): PathKind {
  const ext = extensionOf(name);
  return ext && CARD_EXTENSIONS.has(ext) ? 'card' : 'chip';
}

/**
 * The workspace-relative form of a markdown image `src`, before any shape
 * check: URLs, anchors, `mailto:` and protocol-relative values are rejected,
 * an absolute or `~` path is kept only inside `workspace` (prefix stripped),
 * and a relative one loses a leading `./`. `null` when it cannot be a
 * workspace path at all. Images only: an outside path is never drawn inline
 * (`detectWorkspacePath` decides whether it is a read-only link instead).
 */
function toWorkspaceRelative(raw: string, workspace: string): string | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;

  // Reject obvious non-paths up front (URLs, mailto:, anchors, protocol-relative).
  if (URL_SCHEME_RE.test(trimmed)) return null;
  if (trimmed.startsWith('#') || trimmed.toLowerCase().startsWith('mailto:')) return null;

  let candidate = normalize(trimmed);
  if (candidate.startsWith('//')) return null; // protocol-relative

  const ws = stripTrailingSlash(normalize(workspace));
  if (isAbsoluteSpelling(candidate)) {
    // Only absolute paths INSIDE the workspace are reachable; strip the prefix.
    // Compare case-insensitively (macOS/Windows are case-preserving but
    // case-insensitive) — mirrors chatTransform.ts's workspace check.
    if (!ws) return null;
    const lc = candidate.toLowerCase();
    const lcWs = ws.toLowerCase();
    if (!lc.startsWith(lcWs + '/')) return null; // outside, `~`, or the root itself
    candidate = candidate.slice(ws.length + 1);
  } else if (candidate.startsWith('./')) {
    // Relative path: drop a leading "./".
    candidate = candidate.slice(2);
  }
  return candidate;
}

/** The extensions the files API answers as `type: "image"` (files_v2.py). */
const IMAGE_EXTENSIONS = new Set(['png', 'jpg', 'jpeg', 'gif', 'svg', 'webp']);

/**
 * A markdown image `src` that names an image file in the workspace → its
 * workspace-relative path, else `null`. Looser than `detectWorkspacePath` on
 * purpose: react-markdown percent-encodes the src (`小橘.png` arrives as
 * `%E5%B0%8F%E6%A9%98.png`, `<my shot.png>` as `my%20shot.png`), so it is
 * decoded first, and any character but a control character may appear in a
 * segment. Traversal (`..`) and paths outside the workspace are still refused.
 */
export function detectWorkspaceImage(src: string, workspace: string): string | null {
  let decoded = src;
  try {
    decoded = decodeURIComponent(src);
  } catch {
    // A stray `%` that is not an escape: use the value as written.
  }
  const candidate = toWorkspaceRelative(decoded, workspace);
  if (!candidate) return null;
  // eslint-disable-next-line no-control-regex -- control characters are exactly what is refused
  if (/[\u0000-\u001f\u007f]/.test(candidate)) return null;
  const segments = candidate.split('/');
  if (segments.some((seg) => seg === '' || seg === '.' || seg === '..')) return null;
  const name = segments[segments.length - 1];
  const dot = name.lastIndexOf('.');
  if (dot <= 0) return null;
  return IMAGE_EXTENSIONS.has(name.slice(dot + 1).toLowerCase()) ? candidate : null;
}

/**
 * Decide whether `raw` may name a workspace file or folder (or an outside
 * one) and, if so, its kind. Returns `null` when it is not worth asking.
 */
export function detectWorkspacePath(raw: string, workspace: string): DetectedPath | null {
  const trimmed = raw.trim();
  if (!trimmed) return null;

  // Reject obvious non-paths up front (URLs, mailto:, anchors, protocol-relative).
  if (URL_SCHEME_RE.test(trimmed)) return null;
  if (trimmed.startsWith('#') || trimmed.toLowerCase().startsWith('mailto:')) return null;
  if (SHELL_CHARS_RE.test(trimmed)) return null;

  let candidate = normalize(trimmed);
  if (candidate.startsWith('//')) return null; // protocol-relative

  // Tolerate a trailing `:line` / `:line:col` reference suffix (the standard
  // codex / Claude Code `path.md:7` convention — spec 076). The drawer has no
  // line-jump, so the number is parsed away and discarded. After URL
  // rejection, so a `host:port` can never be touched here; a drive's `C:`
  // is followed by a separator, never only digits.
  const unsuffixed = trimmed.replace(/:\d+(?::\d+)?$/, '');
  candidate = candidate.replace(/:\d+(?::\d+)?$/, '');

  const ws = stripTrailingSlash(normalize(workspace));
  if (isAbsoluteSpelling(candidate)) {
    // Inside the workspace: strip it to the relative form, as before.
    // Compare case-insensitively (macOS/Windows are case-preserving but
    // case-insensitive) — mirrors chatTransform.ts's workspace check.
    const lc = candidate.toLowerCase();
    const lcWs = ws.toLowerCase();
    if (ws && lc.startsWith(lcWs + '/')) {
      candidate = candidate.slice(ws.length + 1);
    } else {
      // Anything else absolute is the daemon's to answer (a worktree, or a
      // path outside the project the chat named). Sent as written.
      if (ws && stripTrailingSlash(lc) === lcWs) return null; // the root itself
      const segments = candidate.split('/').filter(Boolean);
      if (segments.length === 0) return null; // `/`
      if (segments.length === 1 && (segments[0] === '~' || /^[A-Za-z]:$/.test(segments[0]))) return null;
      if (segments.slice(1).some((seg) => seg === '..' || seg === '.')) return null;
      if (!segments.every((seg, i) => SEGMENT_RE.test(seg) || (i === 0 && /^[A-Za-z]:$/.test(seg)))) return null;
      return { relativePath: unsuffixed, kind: kindOf(segments[segments.length - 1]), absolute: true };
    }
  } else if (candidate.startsWith('./')) {
    candidate = candidate.slice(2);
  }

  const folder = candidate.endsWith('/');
  candidate = stripTrailingSlash(candidate);
  if (!candidate) return null;
  const segments = candidate.split('/');
  // Reject traversal and anything that doesn't look like a path.
  if (segments.some((seg) => seg === '..' || seg === '.' || seg === '')) return null;
  if (segments.length > 9) return null;
  if (!segments.every((seg) => SEGMENT_RE.test(seg))) return null;
  if (segments.some((seg) => seg !== seg.trim())) return null;
  // Reject all-numeric "dotted number" candidates (`3.11`, `0.6.8`, `1.0`) —
  // agents write version/python strings in backticks constantly.
  if (/^[\d.]+$/.test(candidate)) return null;

  const name = segments[segments.length - 1];
  const ext = extensionOf(name);
  if (ext) {
    // Spec 213 §6.4: an extension with no letter is a version or a model
    // name (`v0.26.0`, `m2.7`, `release/v0.23.0`), never a file.
    if (!/[a-z]/.test(ext)) return null;
  } else if (!folder && segments.length === 1) {
    // A bare word (`useState`, `npm`) is prose, not a path. A folder says
    // so with a trailing slash (`docs/`) or a segment (`web/src`).
    return null;
  } else if (/\d\.\d/.test(name) && !folder) {
    return null; // `release/v0.23.0`-like: a version, not a folder
  }
  // A span with spaces is asked about only as a whole, and only when it
  // ends like a file or a folder (`My Notes/plan v2.md`, `Shots 2/`); the
  // daemon's existence check is what keeps `python3 scripts/x.py` plain.
  if (candidate.includes(' ') && !ext && !folder) return null;
  return { relativePath: candidate, kind: ext ? kindOf(name) : 'chip' };
}

/**
 * Absolute / `~` spellings named anywhere in a chat message (a bare token, a
 * backticked span, a markdown link target): the outside folders a relative
 * span of the same message may sit in (2026-12-16). The daemon re-checks
 * every join against the session's own transcript.
 */
export function namedAbsolutePaths(text: string, limit = 20): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  const add = (raw: string) => {
    const cleaned = raw.trim().replace(/[.,;:!?。，；：！？、)\]}>»」』"']+$/u, '').replace(/:\d+(?::\d+)?$/, '');
    if (!cleaned || !isAbsoluteSpelling(cleaned) || URL_SCHEME_RE.test(cleaned)) return;
    if (seen.has(cleaned) || out.length >= limit) return;
    seen.add(cleaned);
    out.push(cleaned);
  };
  for (const m of text.matchAll(/`([^`\n]+)`/g)) add(m[1]);
  for (const m of text.matchAll(/\]\(\s*<([^>\n]+)>/g)) add(m[1]);
  for (const m of text.matchAll(/\]\(\s*([^)\s<][^)\s]*)/g)) {
    let href = m[1];
    try {
      href = decodeURIComponent(href);
    } catch {
      /* keep it as written */
    }
    add(href);
  }
  for (const token of text.split(/[\s`'"<>()[\]{}|*“”‘’「」『』，；。]+/u)) add(token);
  return out;
}

/**
 * The absolute path a relative span names if it sits in `folder` (an exact
 * join, nothing searched), in the folder's own separator style.
 */
export function joinUnder(folder: string, relative: string): string {
  const win = /^[A-Za-z]:\\/.test(folder) || (folder.includes('\\') && !folder.includes('/'));
  const sep = win ? '\\' : '/';
  const base = folder.replace(/[\\/]+$/, '');
  return `${base}${sep}${win ? relative.replace(/\//g, '\\') : relative}`;
}

/**
 * A markdown link target as the path it names: `%20` and friends decoded
 * (react-markdown hands `[x](<my file.md>)` over percent-encoded).
 */
export function decodeHref(href: string): string {
  if (!href.includes('%')) return href;
  try {
    return decodeURIComponent(href);
  } catch {
    return href;
  }
}
