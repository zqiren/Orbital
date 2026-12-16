// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/** Which staged files the attachment preview can show as text. */

/** A text file is read up to this many bytes. */
export const PREVIEW_MAX_BYTES = 1024 * 1024;

const TEXT_MIMES = new Set([
  'application/json', 'application/x-ndjson', 'application/xml', 'application/javascript',
  'application/x-javascript', 'application/typescript', 'application/x-typescript',
  'application/yaml', 'application/x-yaml', 'application/toml', 'application/x-sh',
  'application/sql', 'application/x-sql', 'application/graphql', 'application/csv',
]);

const TEXT_EXTS = new Set([
  'txt', 'md', 'markdown', 'csv', 'tsv', 'log', 'json', 'jsonl', 'ndjson', 'xml', 'yaml', 'yml',
  'toml', 'ini', 'cfg', 'conf', 'env', 'sh', 'bash', 'zsh', 'fish', 'ps1', 'bat', 'py', 'rb',
  'js', 'mjs', 'cjs', 'jsx', 'ts', 'tsx', 'go', 'rs', 'java', 'kt', 'swift', 'c', 'h', 'cc',
  'cpp', 'hpp', 'cs', 'php', 'lua', 'sql', 'html', 'htm', 'css', 'scss', 'less', 'vue',
  'svelte', 'diff', 'patch', 'tex', 'rst', 'gitignore', 'dockerfile', 'makefile',
]);

/** Can the page show this file as text? */
export function isTextLike(mime: string, filename: string): boolean {
  const m = mime.toLowerCase();
  if (m.startsWith('text/') || TEXT_MIMES.has(m) || m.endsWith('+json') || m.endsWith('+xml')) {
    return true;
  }
  const base = filename.toLowerCase().split(/[\\/]/).pop() ?? '';
  const ext = base.includes('.') ? base.slice(base.lastIndexOf('.') + 1) : base;
  return TEXT_EXTS.has(ext);
}
