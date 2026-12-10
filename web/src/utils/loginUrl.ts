// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// The sign-in link to offer from a sub-agent CLI's login progress line.
// Loopback URLs are the CLI's own OAuth callback server (codex prints
// "Starting local login server on http://localhost:1455." before the real
// auth.openai.com link), and a sentence-final "." or ")" is not part of the URL.
// A URL also ends at a control byte: a raw terminal hyperlink (OSC-8) wraps it
// in ESC sequences, and the link the user copies must be the bare URL.
export function pickLoginUrl(line: string): string | null {
  // eslint-disable-next-line no-control-regex
  for (const match of line.match(/https?:\/\/[^\s\x00-\x1f\x7f]+/g) ?? []) {
    const url = match.replace(/[.,;:)\]'"]+$/, '');
    if (!/^https?:\/\/(localhost|127\.0\.0\.1|\[::1\])([:/]|$)/i.test(url)) return url;
  }
  return null;
}
