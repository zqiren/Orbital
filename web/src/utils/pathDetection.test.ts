// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { describe, it, expect } from 'vitest';
import { detectWorkspaceImage, detectWorkspacePath, joinUnder, namedAbsolutePaths } from './pathDetection';

const WS = '/Users/you/repo';

describe('detectWorkspacePath — relative workspace paths', () => {
  it('treats a relative source path as a chip-eligible workspace path', () => {
    expect(detectWorkspacePath('src/main.py', WS)).toEqual({
      relativePath: 'src/main.py',
      kind: 'chip',
    });
  });

  it('treats a bare filename with an extension as a chip path', () => {
    expect(detectWorkspacePath('package.json', WS)).toEqual({
      relativePath: 'package.json',
      kind: 'card', // .json is a previewable artifact
    });
  });

  it('strips a leading ./ from a relative path', () => {
    expect(detectWorkspacePath('./src/app.ts', WS)).toEqual({
      relativePath: 'src/app.ts',
      kind: 'chip',
    });
  });
});

describe('detectWorkspacePath — card kinds (previewable artifacts)', () => {
  it('marks an .html markdown-link target as card-eligible', () => {
    expect(detectWorkspacePath('reports/q3.html', WS)).toEqual({
      relativePath: 'reports/q3.html',
      kind: 'card',
    });
  });

  it.each(['png', 'jpg', 'jpeg', 'gif', 'svg', 'webp', 'csv', 'md', 'json', 'htm'])(
    'marks .%s as a card',
    (ext) => {
      const result = detectWorkspacePath(`out/file.${ext}`, WS);
      expect(result?.kind).toBe('card');
    },
  );

  it.each(['py', 'ts', 'tsx', 'js', 'go', 'rs', 'yaml', 'toml', 'txt', 'sh'])(
    'marks .%s as a chip',
    (ext) => {
      const result = detectWorkspacePath(`src/file.${ext}`, WS);
      expect(result?.kind).toBe('chip');
    },
  );
});

describe('detectWorkspacePath — absolute paths', () => {
  it('strips the workspace prefix from an absolute path inside the workspace', () => {
    expect(detectWorkspacePath('/Users/you/repo/reports/q3.html', WS)).toEqual({
      relativePath: 'reports/q3.html',
      kind: 'card',
    });
  });

  // 2026-12-16: an absolute path outside the workspace is the daemon's to
  // answer (a worktree, or a path the chat named), sent as written.
  it('hands an absolute path outside the workspace to the daemon as written', () => {
    expect(detectWorkspacePath('/etc/hosts', WS)).toEqual({ relativePath: '/etc/hosts', kind: 'chip', absolute: true });
  });

  it('does NOT link the workspace root itself (no file)', () => {
    expect(detectWorkspacePath('/Users/you/repo', WS)).toBeNull();
  });

  it('matches the workspace prefix case-insensitively (macOS)', () => {
    const result = detectWorkspacePath('/users/YOU/Repo/docs/notes.md', WS);
    expect(result).toEqual({ relativePath: 'docs/notes.md', kind: 'card' });
  });
});

describe('detectWorkspacePath — Windows separators', () => {
  it('normalizes a backslash relative path to forward slashes', () => {
    expect(detectWorkspacePath('src\\components\\App.tsx', WS)).toEqual({
      relativePath: 'src/components/App.tsx',
      kind: 'chip',
    });
  });

  it('strips a Windows absolute workspace prefix', () => {
    const result = detectWorkspacePath(
      'C:\\Users\\you\\repo\\reports\\q3.html',
      'C:\\Users\\you\\repo',
    );
    expect(result).toEqual({ relativePath: 'reports/q3.html', kind: 'card' });
  });

  it('hands a Windows absolute path outside the workspace to the daemon as written', () => {
    expect(
      detectWorkspacePath('C:\\Windows\\System32\\drivers\\etc\\hosts', 'C:\\Users\\you\\repo'),
    ).toEqual({ relativePath: 'C:\\Windows\\System32\\drivers\\etc\\hosts', kind: 'chip', absolute: true });
  });
});

describe('detectWorkspacePath — non-paths and false-positive guards', () => {
  it('does NOT match a plain-prose phrase', () => {
    expect(detectWorkspacePath('see the main file', WS)).toBeNull();
  });

  it('does NOT match a shell command in inline code', () => {
    expect(detectWorkspacePath('npm install', WS)).toBeNull();
  });

  it('does NOT match an identifier with no extension', () => {
    expect(detectWorkspacePath('useState', WS)).toBeNull();
  });

  // 2026-12-16: folders are asked about too (the daemon answers `dir`).
  it('asks about a folder: a segment path with no extension, or a trailing slash', () => {
    expect(detectWorkspacePath('src/components', WS)).toEqual({ relativePath: 'src/components', kind: 'chip' });
    expect(detectWorkspacePath('docs/', WS)).toEqual({ relativePath: 'docs', kind: 'chip' });
  });

  it('does NOT match an http(s) URL', () => {
    expect(detectWorkspacePath('https://example.com/a.html', WS)).toBeNull();
  });

  it('does NOT match a mailto: link', () => {
    expect(detectWorkspacePath('mailto:dev@example.com', WS)).toBeNull();
  });

  it('does NOT match an in-page anchor', () => {
    expect(detectWorkspacePath('#section', WS)).toBeNull();
  });

  it('rejects a path-traversal escape', () => {
    expect(detectWorkspacePath('../secret.txt', WS)).toBeNull();
  });

  it('never strips a sibling that only shares the workspace prefix', () => {
    // "/Users/you/repo-evil/x.md" shares a string prefix with the workspace
    // but is a sibling directory: it stays absolute (the daemon decides).
    expect(detectWorkspacePath('/Users/you/repo-evil/x.md', WS)).toEqual({
      relativePath: '/Users/you/repo-evil/x.md', kind: 'card', absolute: true,
    });
  });

  it('trims surrounding whitespace before matching', () => {
    expect(detectWorkspacePath('  docs/notes.md  ', WS)).toEqual({
      relativePath: 'docs/notes.md',
      kind: 'card',
    });
  });

  it('returns null for an empty string', () => {
    expect(detectWorkspacePath('', WS)).toBeNull();
  });

  it.each(['3.14', '0.6.8', '1.0', '3.11', '10.15.7'])(
    'does NOT linkify the dotted-number version/python string %s',
    (n) => {
      expect(detectWorkspacePath(n, WS)).toBeNull();
    },
  );

  it('still linkifies real files whose names contain digits and dots', () => {
    expect(detectWorkspacePath('q3.html', WS)).toEqual({
      relativePath: 'q3.html',
      kind: 'card',
    });
  });

  // Spec 213 §6.4: an extension with no letter is a version or a model name,
  // never a file — dropped before any server check.
  it.each(['v0.26.0', 'm2.7', 'release/v0.23.0', 'gpt-4.1', 'node-v20.11', 'deepseek-v4.1'])(
    'does NOT treat %s (an extension with no letter) as a path',
    (s) => {
      expect(detectWorkspacePath(s, WS)).toBeNull();
    },
  );

  it.each(['2024.csv', 'archive.7z', 'clip.mp4', 'src/v2.py', 'notes.md:12'])(
    'keeps %s (its extension has a letter)',
    (s) => {
      expect(detectWorkspacePath(s, WS)).not.toBeNull();
    },
  );
});

describe('detectWorkspacePath — :line / :line:col suffixes (spec 076)', () => {
  it('strips a trailing :line from a relative path', () => {
    expect(detectWorkspacePath('docs/notes.md:7', WS)).toEqual({
      relativePath: 'docs/notes.md',
      kind: 'card',
    });
  });

  it('strips a trailing :line:col from a relative path', () => {
    expect(detectWorkspacePath('src/main.py:7:12', WS)).toEqual({
      relativePath: 'src/main.py',
      kind: 'chip',
    });
  });

  it('strips a trailing :line from an absolute in-workspace path', () => {
    expect(detectWorkspacePath('/Users/you/repo/agent_output/README.md:7', WS)).toEqual({
      relativePath: 'agent_output/README.md',
      kind: 'card',
    });
  });

  it('does NOT strip a non-numeric suffix like :7x', () => {
    expect(detectWorkspacePath('docs/notes.md:7x', WS)).toBeNull();
  });

  it('still rejects a dotted-number string once the :line is stripped', () => {
    // `1.2:3` strips to `1.2`, which the all-numeric guard must still catch.
    expect(detectWorkspacePath('1.2:3', WS)).toBeNull();
  });

  it('does NOT turn a host:port into a path', () => {
    expect(detectWorkspacePath('localhost:8000', WS)).toBeNull();
  });

  it('leaves suffix-free paths untouched', () => {
    expect(detectWorkspacePath('q3.html', WS)).toEqual({
      relativePath: 'q3.html',
      kind: 'card',
    });
    expect(detectWorkspacePath('src/v2.py', WS)).toEqual({
      relativePath: 'src/v2.py',
      kind: 'chip',
    });
    expect(detectWorkspacePath('data/2024.csv', WS)).toEqual({
      relativePath: 'data/2024.csv',
      kind: 'card',
    });
    expect(detectWorkspacePath('2024.csv', WS)).toEqual({
      relativePath: '2024.csv',
      kind: 'card',
    });
  });
});

describe('detectWorkspacePath — outside paths, folders, looser shapes (2026-12-16)', () => {
  it('sends ~ paths as written (the daemon expands ~, never the browser)', () => {
    expect(detectWorkspacePath('~/orbital-wt/run/1209-nav/prototype.html', WS)).toEqual({
      relativePath: '~/orbital-wt/run/1209-nav/prototype.html', kind: 'card', absolute: true,
    });
    expect(detectWorkspacePath('~/Desktop/orbital-test-installer/', WS)).toEqual({
      relativePath: '~/Desktop/orbital-test-installer/', kind: 'chip', absolute: true,
    });
  });

  it('keeps the :line suffix handling on absolute paths, and the original spelling', () => {
    expect(detectWorkspacePath('/tmp/cred-smoke/suite.log:12:3', WS)?.relativePath).toBe('/tmp/cred-smoke/suite.log');
    expect(detectWorkspacePath('C:\\Users\\k\\out\\a.py:7', WS)?.relativePath).toBe('C:\\Users\\k\\out\\a.py');
  });

  it('an .app bundle is asked about (the daemon says it is a folder)', () => {
    expect(detectWorkspacePath('/Applications/Orbital.app', WS)).toEqual({
      relativePath: '/Applications/Orbital.app', kind: 'chip', absolute: true,
    });
  });

  it('never sends the bare root, ~ or a drive alone', () => {
    for (const p of ['/', '~', '~/', 'C:\\', 'C:/']) expect(detectWorkspacePath(p, WS)).toBeNull();
  });

  it('accepts Chinese and other non-ASCII names', () => {
    expect(detectWorkspacePath('调研/报告.md', WS)).toEqual({ relativePath: '调研/报告.md', kind: 'card' });
    expect(detectWorkspacePath('/Users/you/文档/计划.txt', WS)).toEqual({
      relativePath: '/Users/you/文档/计划.txt', kind: 'chip', absolute: true,
    });
  });

  it('accepts a span with spaces that ends like a file or folder, as a whole', () => {
    expect(detectWorkspacePath('My Notes/plan v2.md', WS)).toEqual({ relativePath: 'My Notes/plan v2.md', kind: 'card' });
    expect(detectWorkspacePath('Screenshot 2026-12-01 at 10.00.png', WS)?.relativePath).toBe(
      'Screenshot 2026-12-01 at 10.00.png',
    );
    expect(detectWorkspacePath('Shots 2/', WS)).toEqual({ relativePath: 'Shots 2', kind: 'chip' });
  });

  it('a multi-word command is only ever asked about whole (existence decides)', () => {
    // Never split into `scripts/x.py`; the whole span is sent and the daemon
    // answers none unless a file with that whole name exists.
    expect(detectWorkspacePath('python3 scripts/x.py', WS)?.relativePath).toBe('python3 scripts/x.py');
    expect(detectWorkspacePath('npm run build', WS)).toBeNull();
    expect(detectWorkspacePath('ls -la | grep x.py', WS)).toBeNull();
    expect(detectWorkspacePath('FOO=1 node a.js', WS)).toBeNull();
  });

  it('still rejects URLs, versions and bare words', () => {
    for (const p of ['https://x.io/a.md', 'file:///tmp/a.md', '//cdn/x.js', '3.11', 'v0.26.0', 'useState', 'src']) {
      expect(detectWorkspacePath(p, WS)).toBeNull();
    }
  });

  it('rejects a climb inside an absolute path', () => {
    expect(detectWorkspacePath('/tmp/run/../etc/passwd', WS)).toBeNull();
  });
});

describe('namedAbsolutePaths / joinUnder (a bare name beside an outside folder)', () => {
  it('collects absolute and ~ spellings from tokens, code spans and link targets', () => {
    const text = 'Shots in ~/run/1209-nav/shots/, log at `/tmp/a b/suite.log:3`; see [x](/tmp/My%20Dir/) and C:\\out\\.';
    expect(namedAbsolutePaths(text)).toEqual(expect.arrayContaining([
      '~/run/1209-nav/shots/', '/tmp/a b/suite.log', '/tmp/My Dir/', 'C:\\out\\',
    ]));
  });

  it('ignores URLs and relative names', () => {
    expect(namedAbsolutePaths('https://x.io/a and `docs/a.md` and //cdn/x')).toEqual([]);
  });

  it('joins in the folder\'s own separator style', () => {
    expect(joinUnder('~/run/shots/', '1-row.png')).toBe('~/run/shots/1-row.png');
    expect(joinUnder('/tmp/run', 'shots/1.png')).toBe('/tmp/run/shots/1.png');
    expect(joinUnder('C:\\out\\', 'shots/1.png')).toBe('C:\\out\\shots\\1.png');
  });
});

describe('detectWorkspaceImage — markdown image src', () => {
  it('accepts a relative image path, dropping a leading ./', () => {
    expect(detectWorkspaceImage('docs/design/shot.png', WS)).toBe('docs/design/shot.png');
    expect(detectWorkspaceImage('./docs/shot.JPG', WS)).toBe('docs/shot.JPG');
  });

  it('strips the workspace prefix from an absolute path inside it', () => {
    expect(detectWorkspaceImage('/Users/you/repo/assets/a.webp', WS)).toBe('assets/a.webp');
  });

  it('decodes the percent-encoding react-markdown applies (CJK, spaces)', () => {
    expect(detectWorkspaceImage('prototypes/%E5%B0%8F%E6%A9%98.png', WS)).toBe('prototypes/小橘.png');
    expect(detectWorkspaceImage('my%20shots/a%20b.svg', WS)).toBe('my shots/a b.svg');
  });

  it('refuses paths outside the workspace, URLs, traversal and non-images', () => {
    expect(detectWorkspaceImage('/tmp/x.png', WS)).toBeNull();
    expect(detectWorkspaceImage('~/shots/x.png', WS)).toBeNull();
    expect(detectWorkspaceImage('file:///Users/you/repo/x.png', WS)).toBeNull();
    expect(detectWorkspaceImage('https://example.com/x.png', WS)).toBeNull();
    expect(detectWorkspaceImage('//example.com/x.png', WS)).toBeNull();
    expect(detectWorkspaceImage('../x.png', WS)).toBeNull();
    expect(detectWorkspaceImage('a/%2E%2E/x.png', WS)).toBeNull();
    expect(detectWorkspaceImage('docs/report.pdf', WS)).toBeNull();
    expect(detectWorkspaceImage('docs/.png', WS)).toBeNull();
    expect(detectWorkspaceImage('', WS)).toBeNull();
  });

  it('leaves link detection as it was (no decoding there)', () => {
    expect(detectWorkspacePath('prototypes/%E5%B0%8F.png', WS)).toBeNull();
  });
});
