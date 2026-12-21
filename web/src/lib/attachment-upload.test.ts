// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { humanSize, timestampedName, uploadFile } from './attachment-upload';

describe('timestampedName', () => {
  it('prefixes with a YYYY-MM-DDTHHMMSS timestamp', () => {
    const out = timestampedName('screenshot.png');
    expect(out).toMatch(/^\d{4}-\d{2}-\d{2}T\d{6}-screenshot\.png$/);
  });

  it('sanitises whitespace, parentheses, and other special chars', () => {
    const out = timestampedName('My Photo (2).jpg');
    expect(out).not.toContain(' ');
    expect(out).not.toContain('(');
    expect(out).not.toContain(')');
    expect(out.endsWith('.jpg')).toBe(true);
    expect(out).toMatch(/-My-Photo-2\.jpg$/);
  });

  it('strips path-traversal components', () => {
    const out = timestampedName('..\\..\\evil.txt');
    expect(out).not.toContain('..');
    expect(out).not.toContain('\\');
    expect(out.endsWith('.txt')).toBe(true);
  });

  it('caps the filename at 200 chars and preserves the extension', () => {
    const long = 'a'.repeat(300) + '.txt';
    const out = timestampedName(long);
    expect(out.length).toBeLessThanOrEqual(200);
    expect(out.endsWith('.txt')).toBe(true);
  });

  it('falls back to "file" when sanitization removes everything', () => {
    const out = timestampedName('???');
    expect(out).toMatch(/^\d{4}-\d{2}-\d{2}T\d{6}-file$/);
  });

  // The five CSVs a user pasted together: the old ASCII-only scrub reduced
  // them to "-DAU.csv", ".csv", ".csv", "-30.csv", "-30.csv" and the server
  // silently overwrote the collisions.
  const stripTs = (s: string) => s.replace(/^\d{4}-\d{2}-\d{2}T\d{6}-/, '');
  const utf8Len = (s: string) => new TextEncoder().encode(s).length;

  it('keeps Chinese names, so files pasted together stay distinct', () => {
    const names = [
      '周度DAU与新增.csv',
      '周度手动与自动设置事件.csv',
      '小鹅设置事件分布探查.csv',
      '近30天设置事件来源分布.csv',
      '近30天设置事件来源分类占比.csv',
    ];
    const out = names.map((n) => stripTs(timestampedName(n)));
    expect(out).toEqual(names);
    expect(new Set(out).size).toBe(5);
  });

  it('keeps accented Latin and combining marks, composed to NFC', () => {
    expect(stripTs(timestampedName('résumé final.pdf'))).toBe('résumé-final.pdf');
    // macOS hands out decomposed (NFD) names: e + U+0301.
    expect(stripTs(timestampedName('cafe\u0301.txt'))).toBe('caf\u00e9.txt');
  });

  it('still strips separators, traversal, and characters illegal on Windows/macOS', () => {
    expect(stripTs(timestampedName('../../报告.txt'))).toBe('报告.txt');
    expect(stripTs(timestampedName('a\\b\\数据.csv'))).toBe('数据.csv');
    expect(stripTs(timestampedName('报<告>:"|?*\u0000\u0007名.csv'))).toBe('报-告-名.csv');
    expect(stripTs(timestampedName('..隐藏.txt'))).toBe('隐藏.txt');
    expect(stripTs(timestampedName('\u202Efdp.exe'))).toBe('fdp.exe');
    expect(stripTs(timestampedName('？？？'))).toBe('file');
  });

  it('replaces emoji with a separator and never leaves a lone surrogate', () => {
    const out = stripTs(timestampedName('🎉派对🎉 照片.png'));
    expect(out).toBe('派对-照片.png');
    expect(out).not.toMatch(/[\uD800-\uDFFF]/);
  });

  it('caps a long CJK name at 200 UTF-8 bytes and keeps the extension', () => {
    const out = timestampedName('数'.repeat(300) + '.csv');
    expect(utf8Len(out)).toBeLessThanOrEqual(200);
    expect(out.endsWith('.csv')).toBe(true);
    expect(stripTs(out)).toMatch(/^数+\.csv$/);
  });

  it('never cuts an astral letter in half when truncating', () => {
    // 𠮷 (U+20BB7) is a letter outside the BMP: a surrogate pair, 4 UTF-8 bytes.
    const out = timestampedName('𠮷'.repeat(100) + '.txt');
    expect(utf8Len(out)).toBeLessThanOrEqual(200);
    expect(out.endsWith('.txt')).toBe(true);
    expect(stripTs(out)).toMatch(/^(?:𠮷)+\.txt$/u);
    expect(out).not.toMatch(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/);
  });

  it('caps a name whose extension alone is too long', () => {
    const out = timestampedName('a.' + '扩'.repeat(200));
    expect(utf8Len(out)).toBeLessThanOrEqual(200);
  });

  it('keeps ASCII names byte-identical to the old behaviour', () => {
    expect(stripTs(timestampedName('My Photo (2).jpg'))).toBe('My-Photo-2.jpg');
    expect(stripTs(timestampedName('..\\..\\evil.txt'))).toBe('evil.txt');
    expect(stripTs(timestampedName('a..b...c.tar.gz'))).toBe('a-b-c.tar.gz');
    expect(stripTs(timestampedName('.env'))).toBe('env');
    expect(stripTs(timestampedName('report-.md'))).toBe('report.md');
    expect(stripTs(timestampedName('x_y-z.TXT'))).toBe('x_y-z.TXT');
    const long = timestampedName('a'.repeat(300) + '.txt');
    expect(long.length).toBe(200);
    expect(stripTs(long)).toBe('a'.repeat(200 - 18 - 4) + '.txt');
  });
});

describe('humanSize', () => {
  it.each([
    [0, '0 B'],
    [1, '1 B'],
    [1023, '1023 B'],
    [1024, '1.0 KB'],
    [1536, '1.5 KB'],
    [1024 * 1024, '1.0 MB'],
    [10 * 1024 * 1024, '10.0 MB'],
    [1024 * 1024 * 1024, '1.0 GB'],
  ])('humanSize(%i) -> %s', (input, expected) => {
    expect(humanSize(input)).toBe(expected);
  });
});

// ---------------------------------------------------------------------------
// uploadFile — uses a mock XHR
// ---------------------------------------------------------------------------

interface MockXhrEvent {
  url: string;
  method: string;
  headers: Record<string, string>;
  body: FormData | null;
  formFile: File | null;
  formFilename: string | null;
}

function installMockXhr(opts: {
  status: number;
  responseText: string;
  capture: MockXhrEvent;
}) {
  class MockXhr {
    upload = { onprogress: null as ((e: ProgressEvent) => void) | null };
    onload: (() => void) | null = null;
    onerror: (() => void) | null = null;
    onabort: (() => void) | null = null;
    status = 0;
    responseText = '';
    private _method = '';
    private _url = '';
    private _headers: Record<string, string> = {};
    open(method: string, url: string) {
      this._method = method;
      this._url = url;
    }
    setRequestHeader(name: string, value: string) {
      this._headers[name] = value;
    }
    send(body: FormData) {
      opts.capture.url = this._url;
      opts.capture.method = this._method;
      opts.capture.headers = this._headers;
      opts.capture.body = body;
      const file = body.get('file');
      if (file instanceof File) {
        opts.capture.formFile = file;
        opts.capture.formFilename = file.name;
      }
      // Fire load on next tick.
      setTimeout(() => {
        this.status = opts.status;
        this.responseText = opts.responseText;
        this.onload?.();
      }, 0);
    }
  }
  vi.stubGlobal('XMLHttpRequest', MockXhr as unknown as typeof XMLHttpRequest);
}

beforeEach(() => {
  // Quiet localStorage between tests.
  try {
    window.localStorage.clear();
  } catch {
    // ignore
  }
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('uploadFile', () => {
  it('POSTs multipart with the timestamped filename and resolves with the response body', async () => {
    const capture: MockXhrEvent = {
      url: '',
      method: '',
      headers: {},
      body: null,
      formFile: null,
      formFilename: null,
    };
    installMockXhr({
      status: 200,
      responseText: JSON.stringify({ path: 'uploads/x.txt', size: 5 }),
      capture,
    });

    const file = new File(['hello'], 'hello.txt', { type: 'text/plain' });
    const result = await uploadFile({
      projectId: 'proj_1',
      file,
      baseUrl: 'http://localhost:8000',
    });

    expect(result).toEqual({ path: 'uploads/x.txt', size: 5 });
    expect(capture.method).toBe('POST');
    // notify=false: composer attachments are delivered inline in the chat
    // message, so the upload must NOT spawn a standalone queue item.
    expect(capture.url).toBe(
      'http://localhost:8000/api/v2/projects/proj_1/files/upload?path=/uploads/&notify=false',
    );
    // FormData should carry a file with the timestamped name.
    expect(capture.formFilename).toMatch(/^\d{4}-\d{2}-\d{2}T\d{6}-hello\.txt$/);
    // No Authorization header: the cookie is the login.
    expect(capture.headers['Authorization']).toBeUndefined();
  });

  it('never sends a bearer token, even with a leftover relay_jwt in storage (spec 211)', async () => {
    window.localStorage.setItem('relay_jwt', 'fake.jwt.token');
    const capture: MockXhrEvent = {
      url: '',
      method: '',
      headers: {},
      body: null,
      formFile: null,
      formFilename: null,
    };
    installMockXhr({
      status: 200,
      responseText: JSON.stringify({ path: 'uploads/y.txt', size: 3 }),
      capture,
    });

    const file = new File(['hi!'], 'hi.txt', { type: 'text/plain' });
    await uploadFile({
      projectId: 'proj_2',
      file,
      baseUrl: 'https://k7q2.orbphone.net',
    });

    expect(capture.url.startsWith('https://k7q2.orbphone.net/api/v2/projects/proj_2/')).toBe(true);
    expect(capture.headers['Authorization']).toBeUndefined();
  });

  it('rejects with a useful message on a 413 response', async () => {
    const capture: MockXhrEvent = {
      url: '',
      method: '',
      headers: {},
      body: null,
      formFile: null,
      formFilename: null,
    };
    installMockXhr({
      status: 413,
      responseText: JSON.stringify({ detail: 'file too large' }),
      capture,
    });

    const file = new File(['x'.repeat(11 * 1024 * 1024)], 'big.bin', {
      type: 'application/octet-stream',
    });
    await expect(
      uploadFile({
        projectId: 'proj_3',
        file,
        baseUrl: 'http://localhost:8000',
        }),
    ).rejects.toThrowError(/413.*file too large/);
  });
});
