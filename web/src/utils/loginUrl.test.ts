// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect } from 'vitest';
import { pickLoginUrl } from './loginUrl';

describe('pickLoginUrl', () => {
  it('returns a plain sign-in URL', () => {
    expect(pickLoginUrl('visit: https://claude.com/cai/oauth/authorize?code=true'))
      .toBe('https://claude.com/cai/oauth/authorize?code=true');
  });

  it.each([
    'Starting local login server on http://localhost:1455.',
    'callback at http://127.0.0.1:8080/cb',
    'http://[::1]:1455/auth',
    'http://LOCALHOST/',
  ])('skips the loopback callback server: %s', line => {
    expect(pickLoginUrl(line)).toBeNull();
  });

  it('takes the first non-loopback URL on a line with both', () => {
    expect(pickLoginUrl('server http://localhost:1455 then https://auth.openai.com/x'))
      .toBe('https://auth.openai.com/x');
  });

  it('drops sentence punctuation after the URL', () => {
    expect(pickLoginUrl('Open (https://auth.openai.com/oauth?a=1).')).toBe('https://auth.openai.com/oauth?a=1');
  });

  it('keeps a host that only starts with "localhost"', () => {
    expect(pickLoginUrl('https://localhost.example.com/login')).toBe('https://localhost.example.com/login');
  });

  it('takes a clean URL out of a raw OSC-8 terminal hyperlink line', () => {
    // The claude CLI prints its login URL as ESC]8;;<url>ESC\\<label>ESC]8;;ESC\\.
    // The daemon strips these, but the copied link must be clean even if a raw
    // line ever reaches here: a parseable URL with no control bytes.
    const url = 'https://claude.ai/oauth/authorize?code=true&client_id=abc&state=xyz';
    const raw = `If the browser didn't open, visit: \x1b]8;;${url}\x1b\\${url}\x1b]8;;\x1b\\`;
    const picked = pickLoginUrl(raw);
    expect(picked).toBe(url);
    expect(() => new URL(picked!)).not.toThrow();
    // eslint-disable-next-line no-control-regex
    expect(picked).not.toMatch(/[\x00-\x1f\x7f]/);
  });

  it('returns null without a URL', () => {
    expect(pickLoginUrl('Waiting for authentication...')).toBeNull();
  });
});
