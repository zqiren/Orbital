// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import type { ReactElement } from 'react';
import { act, render, screen, fireEvent, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import MarkdownContent from './MarkdownContent';
import { PathProjectContext, PathSessionContext } from './filePreviewContext';
import { FilesSessionContext } from '../hooks/filesSession';
import type { PathCheckAnswer } from '../utils/pathCheckStore';

// Spec 213: a span is a link only after the daemon's batch check confirms a
// file. The check is answered here from `onDisk` (path -> answer); anything
// not in it is `none`. Every call is recorded.
let onDisk: Record<string, PathCheckAnswer> = {};
const checkCalls: Array<{ url: string; paths: string[]; session_id: string | null; chat_session_id?: string }> = [];
// Reveal calls (2026-12-16): url + body.
const revealCalls: Array<{ url: string; body: Record<string, unknown> }> = [];
// Whether this client can reveal (jsdom has no platform; tests choose).
const platform = vi.hoisted(() => ({ canReveal: true }));
vi.mock('../utils/clientPlatform', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../utils/clientPlatform')>();
  return { ...actual, canRevealInFileManager: () => platform.canReveal };
});
vi.mock('../config', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../config')>();
  return {
    ...actual,
    api: vi.fn(async (url: string, opts?: { body?: string }) => {
      if (url.endsWith('/reveal')) {
        revealCalls.push({ url, body: JSON.parse(opts?.body ?? '{}') });
        return { revealed: true };
      }
      if (url.endsWith('/files/check-paths')) {
        const body = JSON.parse(opts?.body ?? '{}') as {
          paths: string[]; session_id: string | null; chat_session_id?: string;
        };
        checkCalls.push({ url, ...body });
        return {
          results: Object.fromEntries(
            body.paths.map((p) => [p, onDisk[p] ?? { status: 'none', matches: [] }]),
          ),
        };
      }
      return [];
    }),
  };
});

const WS = '/Users/you/repo';
const exact = (p: string): PathCheckAnswer => ({ status: 'exact', matches: [p] });

// The store keeps answers for the page's lifetime, so every render gets its
// own project id: no test sees another's answers.
let projectSeq = 0;
function inProject(ui: ReactElement, filesSession?: string) {
  const projectId = `proj-${++projectSeq}`;
  const view = render(
    <PathProjectContext.Provider value={projectId}>
      <FilesSessionContext.Provider value={filesSession}>{ui}</FilesSessionContext.Provider>
    </PathProjectContext.Provider>,
  );
  return { ...view, projectId };
}

/** Let the 50 ms batch window pass and the answer land. */
async function checked() {
  await act(async () => {
    await new Promise((r) => setTimeout(r, 80));
  });
}

beforeEach(() => {
  onDisk = {};
  checkCalls.length = 0;
  revealCalls.length = 0;
  platform.canReveal = true;
});

describe('MarkdownContent — kind-aware clickable paths (spec 002)', () => {
  it('renders a previewable-artifact markdown link as a card that opens the relative path', async () => {
    onDisk = { 'reports/q3.html': exact('reports/q3.html') };
    const onOpenPath = vi.fn();
    inProject(
      <MarkdownContent
        content="See the [Q3 Dashboard](reports/q3.html) for details."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    await checked();
    const card = screen.getByRole('button', {
      name: 'Open reports/q3.html in the preview panel',
    });
    // Card shows the link label, the filename subtitle, and an "Open" affordance.
    expect(card.textContent).toContain('Q3 Dashboard');
    expect(card.textContent).toContain('q3.html');
    expect(card.textContent).toContain('Open');

    fireEvent.click(card);
    expect(onOpenPath).toHaveBeenCalledWith('reports/q3.html');
  });

  it('the file card sits on the chat as a nested Float layer: near shadow only, no stroke', async () => {
    // The message body clips horizontally (overflow-x for wide tables), so a
    // card as wide as the column must carry a shadow that fits the bleed the
    // body leaves for it, or its sides are cut flat (owner bug, 2026-11-04).
    onDisk = { 'about.html': exact('about.html') };
    inProject(<MarkdownContent content="See [about](about.html)." workspace={WS} onOpenPath={vi.fn()} />);
    await checked();
    const card = screen.getByRole('button', { name: 'Open about.html in the preview panel' });
    const cls = card.className.split(/\s+/);
    expect(cls).toContain('surface-float');
    expect(cls).toContain('surface-float-nested');
    expect(card.className).not.toMatch(/(^|\s)border(-|\s|$)/);
  });

  it('renders a source-file markdown link as an inline chip (not a card)', async () => {
    onDisk = { 'src/main.py': exact('src/main.py') };
    const onOpenPath = vi.fn();
    inProject(
      <MarkdownContent
        content="Edited [the script](src/main.py) just now."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    await checked();
    const chip = screen.getByRole('button', {
      name: 'Open src/main.py in the preview panel',
    });
    // A chip is just the label — no "Open" affordance text, no filename subtitle.
    expect(chip.textContent).toBe('the script');

    fireEvent.click(chip);
    expect(onOpenPath).toHaveBeenCalledWith('src/main.py');
  });

  it('strips the workspace prefix from an absolute path in a markdown link', async () => {
    onDisk = { 'out/report.csv': exact('out/report.csv') };
    const onOpenPath = vi.fn();
    inProject(
      <MarkdownContent
        content="Wrote [report](/Users/you/repo/out/report.csv)."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    await checked();
    expect(checkCalls[0].paths).toEqual(['out/report.csv']);
    const card = screen.getByRole('button', {
      name: 'Open out/report.csv in the preview panel',
    });
    fireEvent.click(card);
    expect(onOpenPath).toHaveBeenCalledWith('out/report.csv');
  });

  it('renders a workspace path inside an inline-code span as a clickable chip', async () => {
    onDisk = { 'src/utils/helpers.ts': exact('src/utils/helpers.ts') };
    const onOpenPath = vi.fn();
    inProject(
      <MarkdownContent
        content="Check `src/utils/helpers.ts` for the helper."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    await checked();
    const chip = screen.getByRole('button', {
      name: 'Open src/utils/helpers.ts in the preview panel',
    });
    fireEvent.click(chip);
    expect(onOpenPath).toHaveBeenCalledWith('src/utils/helpers.ts');
  });

  it('does NOT linkify inline code that is not a path (and asks nothing)', async () => {
    const onOpenPath = vi.fn();
    inProject(
      <MarkdownContent content="Run `npm install` first, then `v0.26.0` with `m2.7`." workspace={WS} onOpenPath={onOpenPath} />,
    );
    await checked();
    expect(screen.queryByRole('button')).toBeNull();
    expect(checkCalls).toEqual([]);
  });

  it('does NOT ask about a path outside the workspace with no chat session', async () => {
    const onOpenPath = vi.fn();
    inProject(
      <MarkdownContent
        content="See [hosts](/etc/hosts)."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    await checked();
    expect(screen.queryByRole('button')).toBeNull();
    expect(checkCalls).toEqual([]);
  });

  it('does NOT linkify a path inside a fenced code block', async () => {
    onDisk = { 'src/main.py': exact('src/main.py') };
    const onOpenPath = vi.fn();
    inProject(
      <MarkdownContent
        content={'```\nsrc/main.py\n```'}
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    await checked();
    expect(screen.queryByRole('button', { name: /preview panel/ })).toBeNull();
  });

  it('renders bare (no linkification) when workspace/onOpenPath are omitted', () => {
    const { container } = render(
      <MarkdownContent content="See [Q3 Dashboard](reports/q3.html) and `src/main.py`." />,
    );
    expect(screen.queryByRole('button')).toBeNull();
    // Without a workspace the relative link cannot be verified → inert text
    // (spec 076: never a live same-window anchor); inline code stays <code>.
    expect(container.querySelector('a')).toBeNull();
    expect(screen.getByText('Q3 Dashboard')).not.toBeNull();
    expect(container.querySelector('code')).not.toBeNull();
  });
});

describe('MarkdownContent — a path is a link only once a file is confirmed (spec 213)', () => {
  it('draws plain code before the answer, and a link after it', async () => {
    onDisk = { 'src/main.py': exact('src/main.py') };
    const { container } = inProject(
      <MarkdownContent content="See `src/main.py`." workspace={WS} onOpenPath={vi.fn()} />,
    );
    // Before the check answers: the same <code> any code span is.
    expect(screen.queryByRole('button')).toBeNull();
    expect(container.querySelector('code')?.textContent).toBe('src/main.py');
    await checked();
    expect(screen.getByRole('button', { name: 'Open src/main.py in the preview panel' })).toBeInTheDocument();
    expect(container.querySelector('code')).toBeNull();
  });

  it('a span the check answers "none" stays plain code', async () => {
    const { container } = inProject(
      <MarkdownContent
        content="Bumped `latest.json` and see [the notes](missing/notes.html)."
        workspace={WS}
        onOpenPath={vi.fn()}
      />,
    );
    await checked();
    expect(checkCalls).toHaveLength(1);
    expect(checkCalls[0].paths.sort()).toEqual(['latest.json', 'missing/notes.html']);
    expect(screen.queryByRole('button')).toBeNull();
    expect(container.querySelector('code')?.textContent).toBe('latest.json');
    // The markdown link stays inert text keeping its href (spec 076).
    expect(container.querySelector('a')).toBeNull();
    expect(screen.getByText('the notes').getAttribute('title')).toBe('missing/notes.html');
  });

  it('a unique suffix match is a link that opens the path as written', async () => {
    onDisk = { 'DECISIONS.md': { status: 'unique', matches: ['orbital/DECISIONS.md'] } };
    const onOpenPath = vi.fn();
    inProject(<MarkdownContent content="Logged in `DECISIONS.md`." workspace={WS} onOpenPath={onOpenPath} />);
    await checked();
    fireEvent.click(screen.getByRole('button', { name: 'Open DECISIONS.md in the preview panel' }));
    // The click keeps today's on-click resolve (it covers a file moved since).
    expect(onOpenPath).toHaveBeenCalledWith('DECISIONS.md');
  });

  it('one check for every span in a message, and none again on re-render', async () => {
    onDisk = { 'a.py': exact('a.py') };
    const props = { workspace: WS, onOpenPath: vi.fn() };
    const { rerender, projectId } = inProject(
      <MarkdownContent content="`a.py` `b.py` `a.py`" {...props} />,
    );
    await checked();
    // A streaming-style rewrite of the same message: the same spans again.
    for (const extra of [' and', ' and more', ' and more text']) {
      rerender(
        <PathProjectContext.Provider value={projectId}>
          <MarkdownContent content={`\`a.py\` \`b.py\` \`a.py\`${extra}`} {...props} />
        </PathProjectContext.Provider>,
      );
    }
    await checked();
    expect(checkCalls).toHaveLength(1);
    expect(checkCalls[0].paths.sort()).toEqual(['a.py', 'b.py']);
  });

  it('with no project, nothing is linked and nothing is asked', async () => {
    onDisk = { 'src/main.py': exact('src/main.py') };
    render(<MarkdownContent content="See `src/main.py`." workspace={WS} onOpenPath={vi.fn()} />);
    await checked();
    expect(screen.queryByRole('button')).toBeNull();
    expect(checkCalls).toEqual([]);
  });

  it('a worktree session checks against its worktree', async () => {
    onDisk = { 'src/main.py': exact('src/main.py') };
    inProject(<MarkdownContent content="See `src/main.py`." workspace={WS} onOpenPath={vi.fn()} />, 'wt-sess');
    await checked();
    expect(checkCalls[0].session_id).toBe('wt-sess');
  });
});

describe('MarkdownContent — several matches offer a menu (spec 213 §6.3)', () => {
  const AMBIGUOUS: PathCheckAnswer = { status: 'ambiguous', matches: ['content/todo.md', 'orbital/todo.md'] };

  it('the chip opens a menu of the matches; choosing one opens it', async () => {
    onDisk = { 'todo.md': AMBIGUOUS };
    const onOpenPath = vi.fn();
    inProject(<MarkdownContent content="Updated `todo.md`." workspace={WS} onOpenPath={onOpenPath} />);
    await checked();
    const chip = screen.getByRole('button', { name: 'Open todo.md in the preview panel' });
    expect(chip).toHaveAttribute('aria-haspopup', 'menu');
    expect(screen.queryByRole('menu')).toBeNull();
    fireEvent.click(chip);
    // No toast and no open yet: the user picks.
    expect(onOpenPath).not.toHaveBeenCalled();
    expect(chip).toHaveAttribute('aria-expanded', 'true');
    const menu = screen.getByRole('menu', { name: 'Files named todo.md' });
    const items = within(menu).getAllByRole('menuitem');
    // The server's sorted order.
    expect(items.map((i) => i.textContent)).toEqual(['content/todo.md', 'orbital/todo.md']);
    expect(document.activeElement).toBe(items[0]);
    fireEvent.click(items[1]);
    expect(onOpenPath).toHaveBeenCalledWith('orbital/todo.md');
    expect(screen.queryByRole('menu')).toBeNull();
  });

  it('a card with several matches offers the same menu', async () => {
    onDisk = { 'report.html': { status: 'ambiguous', matches: ['a/report.html', 'b/report.html'] } };
    const onOpenPath = vi.fn();
    inProject(<MarkdownContent content="See [the report](report.html)." workspace={WS} onOpenPath={onOpenPath} />);
    await checked();
    fireEvent.click(screen.getByRole('button', { name: 'Open report.html in the preview panel' }));
    fireEvent.click(within(screen.getByRole('menu')).getAllByRole('menuitem')[0]);
    expect(onOpenPath).toHaveBeenCalledWith('a/report.html');
  });

  it('Escape closes the menu and returns focus to the chip; arrows move between matches', async () => {
    onDisk = { 'todo.md': AMBIGUOUS };
    inProject(<MarkdownContent content="Updated `todo.md`." workspace={WS} onOpenPath={vi.fn()} />);
    await checked();
    const chip = screen.getByRole('button', { name: 'Open todo.md in the preview panel' });
    fireEvent.click(chip);
    const menu = screen.getByRole('menu');
    const items = within(menu).getAllByRole('menuitem');
    fireEvent.keyDown(menu, { key: 'ArrowDown' });
    expect(document.activeElement).toBe(items[1]);
    fireEvent.keyDown(menu, { key: 'ArrowDown' });
    expect(document.activeElement).toBe(items[0]);
    fireEvent.keyDown(menu, { key: 'Escape' });
    expect(screen.queryByRole('menu')).toBeNull();
    expect(document.activeElement).toBe(chip);
  });

  it('a press outside closes the menu', async () => {
    onDisk = { 'todo.md': AMBIGUOUS };
    inProject(<MarkdownContent content="Updated `todo.md`." workspace={WS} onOpenPath={vi.fn()} />);
    await checked();
    fireEvent.click(screen.getByRole('button', { name: 'Open todo.md in the preview panel' }));
    expect(screen.getByRole('menu')).toBeInTheDocument();
    fireEvent.mouseDown(document.body);
    expect(screen.queryByRole('menu')).toBeNull();
  });
});

describe('MarkdownContent — external links open outside the app window (task 3)', () => {
  it('adds target=_blank and rel=noopener noreferrer to an http link (kind-aware mode)', () => {
    const onOpenPath = vi.fn();
    const { container } = render(
      <MarkdownContent
        content="See [the site](http://example.com/page)."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    const link = container.querySelector('a[href="http://example.com/page"]');
    expect(link).not.toBeNull();
    expect(link?.getAttribute('target')).toBe('_blank');
    expect(link?.getAttribute('rel')).toContain('noopener');
    expect(link?.getAttribute('rel')).toContain('noreferrer');
  });

  it('adds target=_blank to an uppercase-scheme HTTP link (case-insensitive match)', () => {
    const onOpenPath = vi.fn();
    const { container } = render(
      <MarkdownContent
        content="See [the site](HTTP://EXAMPLE.COM/page)."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    const link = container.querySelector('a');
    expect(link).not.toBeNull();
    expect(link?.getAttribute('target')).toBe('_blank');
    expect(link?.getAttribute('rel')).toContain('noopener');
  });

  it('adds target=_blank and rel=noopener noreferrer to an https link (kind-aware mode)', () => {
    const onOpenPath = vi.fn();
    const { container } = render(
      <MarkdownContent
        content="See [the site](https://example.com/page)."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    const link = container.querySelector('a[href="https://example.com/page"]');
    expect(link?.getAttribute('target')).toBe('_blank');
    expect(link?.getAttribute('rel')).toContain('noopener');
    expect(link?.getAttribute('rel')).toContain('noreferrer');
  });

  it('adds target=_blank to a protocol-relative link (kind-aware mode)', () => {
    const onOpenPath = vi.fn();
    const { container } = render(
      <MarkdownContent
        content="See [the site](//example.com/page)."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    const link = container.querySelector('a[href="//example.com/page"]');
    expect(link?.getAttribute('target')).toBe('_blank');
  });

  it('does NOT add target to a same-page fragment link (kind-aware mode)', () => {
    const onOpenPath = vi.fn();
    const { container } = render(
      <MarkdownContent content="See [section](#intro)." workspace={WS} onOpenPath={onOpenPath} />,
    );
    const link = container.querySelector('a[href="#intro"]');
    expect(link).not.toBeNull();
    expect(link?.getAttribute('target')).toBeNull();
  });

  it('does NOT add target to a mailto link (kind-aware mode)', () => {
    const onOpenPath = vi.fn();
    const { container } = render(
      <MarkdownContent
        content="Email [me](mailto:a@b.com)."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    const link = container.querySelector('a[href="mailto:a@b.com"]');
    expect(link).not.toBeNull();
    expect(link?.getAttribute('target')).toBeNull();
  });

  it('renders a non-workspace relative link as inert text (kind-aware mode)', () => {
    const onOpenPath = vi.fn();
    const { container } = render(
      <MarkdownContent content="See [it](just-a-word)." workspace={WS} onOpenPath={onOpenPath} />,
    );
    expect(container.querySelector('a')).toBeNull();
    const span = screen.getByText('it');
    expect(span.getAttribute('title')).toBe('just-a-word');
  });

  it('still renders a workspace-path link as a card, unaffected by the external-link change', async () => {
    onDisk = { 'reports/q3.html': exact('reports/q3.html') };
    const onOpenPath = vi.fn();
    inProject(
      <MarkdownContent
        content="See the [Q3 Dashboard](reports/q3.html) for details."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    await checked();
    expect(
      screen.getByRole('button', { name: 'Open reports/q3.html in the preview panel' }),
    ).not.toBeNull();
  });

  it('adds target=_blank and rel=noopener noreferrer to an https link when workspace/onOpenPath are omitted', () => {
    const { container } = render(
      <MarkdownContent content="See [the site](https://example.com/page)." />,
    );
    const link = container.querySelector('a[href="https://example.com/page"]');
    expect(link).not.toBeNull();
    expect(link?.getAttribute('target')).toBe('_blank');
    expect(link?.getAttribute('rel')).toContain('noopener');
    expect(link?.getAttribute('rel')).toContain('noreferrer');
  });

  it('does NOT add target to a fragment link when workspace/onOpenPath are omitted', () => {
    const { container } = render(<MarkdownContent content="See [section](#intro)." />);
    const link = container.querySelector('a[href="#intro"]');
    expect(link).not.toBeNull();
    expect(link?.getAttribute('target')).toBeNull();
  });

  it('renders a relative link as inert text when workspace/onOpenPath are omitted', () => {
    const { container } = render(<MarkdownContent content="See [it](just-a-word)." />);
    expect(container.querySelector('a')).toBeNull();
    expect(screen.getByText('it').getAttribute('title')).toBe('just-a-word');
  });
});

// ---------------------------------------------------------------------------
// Undetected links must never navigate the app window (BACKLOG spec 076)
// ---------------------------------------------------------------------------

describe('MarkdownContent — undetected links are inert (spec 076)', () => {
  it('renders an outside-workspace absolute-path link as inert text, keeping the href as title', () => {
    const onOpenPath = vi.fn();
    const { container } = render(
      <MarkdownContent
        content="Wrote [README.md](/Users/other/place/README.md:7)."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    expect(container.querySelector('a')).toBeNull();
    expect(screen.queryByRole('button')).toBeNull();
    const span = screen.getByText('README.md');
    expect(span.tagName).toBe('SPAN');
    expect(span.getAttribute('title')).toBe('/Users/other/place/README.md:7');
  });

  it('renders a file:// link as inert text (never handed to the webview)', () => {
    const onOpenPath = vi.fn();
    const { container } = render(
      <MarkdownContent
        content="See [the file](file:///etc/hosts)."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    expect(container.querySelector('a')).toBeNull();
    // react-markdown's defaultUrlTransform blanks foreign-scheme hrefs before
    // our renderer sees them, so the span carries no title here — the point of
    // this test is only that no live anchor reaches the webview.
    expect(screen.getByText('the file').tagName).toBe('SPAN');
  });

  it('renders an in-workspace absolute link with a :line suffix as a card opening the stripped path', async () => {
    onDisk = { 'agent_output/README.md': exact('agent_output/README.md') };
    const onOpenPath = vi.fn();
    inProject(
      <MarkdownContent
        content="Wrote [README.md](/Users/you/repo/agent_output/README.md:7)."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    await checked();
    const card = screen.getByRole('button', {
      name: 'Open agent_output/README.md in the preview panel',
    });
    fireEvent.click(card);
    expect(onOpenPath).toHaveBeenCalledWith('agent_output/README.md');
  });

  it('renders an inline-code path with a :line suffix as a chip opening the stripped path', async () => {
    onDisk = { 'src/main.py': exact('src/main.py') };
    const onOpenPath = vi.fn();
    inProject(
      <MarkdownContent
        content="Check `src/main.py:42` for the bug."
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    await checked();
    const chip = screen.getByRole('button', {
      name: 'Open src/main.py in the preview panel',
    });
    fireEvent.click(chip);
    expect(onOpenPath).toHaveBeenCalledWith('src/main.py');
  });
});

// ---------------------------------------------------------------------------
// Per-code-block copy (BACKLOG spec 068)
// ---------------------------------------------------------------------------

describe('MarkdownContent — fenced code block copy', () => {
  const writeText = vi.fn(async () => undefined);

  beforeEach(() => {
    writeText.mockClear();
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText }, configurable: true, writable: true,
    });
  });

  const FENCE = '```python\nimport os\nprint(os.getcwd())\n```';

  it('copies the fence body verbatim — no language tag, no backticks', () => {
    render(<MarkdownContent content={FENCE} />);
    fireEvent.click(screen.getByTestId('code-block-copy'));
    expect(writeText).toHaveBeenCalledWith('import os\nprint(os.getcwd())\n');
  });

  it('gives every fence its own button, each copying its own body', () => {
    render(
      <MarkdownContent content={'```\nfirst\n```\n\ntext between\n\n```\nsecond\n```'} />,
    );
    const buttons = screen.getAllByTestId('code-block-copy');
    expect(buttons).toHaveLength(2);
    fireEvent.click(buttons[1]);
    expect(writeText).toHaveBeenCalledWith('second\n');
  });

  it('works in the chat mode too (workspace + onOpenPath installed)', () => {
    render(
      <MarkdownContent content={FENCE} workspace={WS} onOpenPath={vi.fn()} />,
    );
    fireEvent.click(screen.getByTestId('code-block-copy'));
    expect(writeText).toHaveBeenCalledWith('import os\nprint(os.getcwd())\n');
  });

  it('does not put a copy button on INLINE code', () => {
    render(<MarkdownContent content={'use `os.getcwd()` for that'} />);
    expect(screen.queryByTestId('code-block-copy')).toBeNull();
  });

  it('the button sits OUTSIDE the overflow-x <pre> so wide code cannot scroll it away', () => {
    const { container } = render(<MarkdownContent content={'```\nx\n```'} />);
    const btn = screen.getByTestId('code-block-copy');
    expect(container.querySelector('pre')?.contains(btn)).toBe(false);
    expect(btn.closest('.group.relative')?.querySelector('pre')).not.toBeNull();
  });
});

// ---------------------------------------------------------------------------
// 2026-12-16: outside-project paths, folders, looser shapes
// ---------------------------------------------------------------------------

const outside = (p: string): PathCheckAnswer => ({ status: 'outside', matches: [p] });
const outsideDir = (p: string): PathCheckAnswer => ({ status: 'outside_dir', matches: [p] });

function inChat(ui: ReactElement, chatSession = 'sess-1', filesSession?: string) {
  return inProject(<PathSessionContext.Provider value={chatSession}>{ui}</PathSessionContext.Provider>, filesSession);
}

describe('MarkdownContent — paths outside the project (2026-12-16)', () => {
  it('an outside file the daemon confirms is a link that opens its absolute path', async () => {
    onDisk = { '/tmp/cred-smoke/suite.log': outside('/tmp/cred-smoke/suite.log') };
    const onOpenPath = vi.fn();
    inChat(<MarkdownContent content="Log: `/tmp/cred-smoke/suite.log`." workspace={WS} onOpenPath={onOpenPath} />);
    await checked();
    expect(checkCalls[0].chat_session_id).toBe('sess-1');
    fireEvent.click(screen.getByRole('button', { name: 'Open /tmp/cred-smoke/suite.log in the preview panel' }));
    expect(onOpenPath).toHaveBeenCalledWith('/tmp/cred-smoke/suite.log');
  });

  it('a ~ path is sent as written and opens the path the daemon expanded', async () => {
    onDisk = { '~/orbital-wt/run/x.html': outside('/Users/me/orbital-wt/run/x.html') };
    const onOpenPath = vi.fn();
    inChat(<MarkdownContent content="See [the prototype](~/orbital-wt/run/x.html)." workspace={WS} onOpenPath={onOpenPath} />);
    await checked();
    expect(checkCalls[0].paths).toEqual(['~/orbital-wt/run/x.html']);
    fireEvent.click(screen.getByRole('button', { name: /Open ~\/orbital-wt\/run\/x\.html/ }));
    expect(onOpenPath).toHaveBeenCalledWith('/Users/me/orbital-wt/run/x.html');
  });

  it('an outside path the daemon does not confirm stays plain code', async () => {
    inChat(<MarkdownContent content="Not here: `/etc/hosts`." workspace={WS} onOpenPath={vi.fn()} />);
    await checked();
    expect(checkCalls[0].paths).toEqual(['/etc/hosts']);
    expect(screen.queryByRole('button')).toBeNull();
    expect(screen.getByText('/etc/hosts').tagName).toBe('CODE');
  });

  it('an outside folder (an .app too) reveals it, never opens it', async () => {
    onDisk = { '/Applications/Orbital.app': outsideDir('/Applications/Orbital.app') };
    const onOpenPath = vi.fn();
    inChat(<MarkdownContent content="Installed to `/Applications/Orbital.app`." workspace={WS} onOpenPath={onOpenPath} />);
    await checked();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Reveal /Applications/Orbital.app in Finder' }));
    });
    expect(onOpenPath).not.toHaveBeenCalled();
    expect(revealCalls).toEqual([{
      url: expect.stringMatching(/\/files\/outside\/reveal$/),
      body: { path: '/Applications/Orbital.app', session_id: 'sess-1' },
    }]);
  });

  it('a folder stays plain where reveal cannot work (a phone)', async () => {
    platform.canReveal = false;
    onDisk = { '/tmp/run/': outsideDir('/tmp/run'), 'docs/': { status: 'dir', matches: ['docs'] } };
    inChat(<MarkdownContent content="In `/tmp/run/` and `docs/`." workspace={WS} onOpenPath={vi.fn()} />);
    await checked();
    expect(screen.queryByRole('button')).toBeNull();
  });

  it('a project folder reveals through the project route', async () => {
    onDisk = { 'web/src': { status: 'dir', matches: ['web/src'] } };
    inChat(<MarkdownContent content="Look in `web/src`." workspace={WS} onOpenPath={vi.fn()} />);
    await checked();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Reveal web/src in Finder' }));
    });
    expect(revealCalls[0].url).toMatch(/\/files\/reveal$/);
    expect(revealCalls[0].body).toEqual({ path: 'web/src' });
  });

  it('a bare name the project lacks is found in the outside folder its message names', async () => {
    onDisk = { '/tmp/run/1209-nav/390-dark.png': outside('/tmp/run/1209-nav/390-dark.png') };
    const onOpenPath = vi.fn();
    inChat(
      <MarkdownContent
        content={'Shots are in `/tmp/run/1209-nav/`: `390-dark.png` and `missing.png`.'}
        workspace={WS}
        onOpenPath={onOpenPath}
      />,
    );
    await checked(); // the project answers none
    await checked(); // then the joins are asked
    const asked = checkCalls.flatMap((c) => c.paths);
    expect(asked).toContain('/tmp/run/1209-nav/390-dark.png');
    expect(asked).toContain('/tmp/run/1209-nav/missing.png');
    fireEvent.click(screen.getByRole('button', { name: /Open 390-dark\.png/ }));
    expect(onOpenPath).toHaveBeenCalledWith('/tmp/run/1209-nav/390-dark.png');
    expect(screen.getByText('missing.png').tagName).toBe('CODE');
  });

  it('a bare name found in two named folders stays plain', async () => {
    onDisk = { '/tmp/a/x.png': outside('/tmp/a/x.png'), '/tmp/b/x.png': outside('/tmp/b/x.png') };
    inChat(<MarkdownContent content="`/tmp/a/` and `/tmp/b/` both have `x.png`." workspace={WS} onOpenPath={vi.fn()} />);
    await checked();
    await checked();
    expect(screen.queryByRole('button', { name: /x\.png/ })).toBeNull();
  });

  it('a project file never asks the outside folders', async () => {
    onDisk = { 'x.png': exact('x.png') };
    inChat(<MarkdownContent content="`/tmp/a/` and `x.png`." workspace={WS} onOpenPath={vi.fn()} />);
    await checked();
    await checked();
    expect(checkCalls.flatMap((c) => c.paths)).not.toContain('/tmp/a/x.png');
  });

  it('an absolute path the daemon places in the worktree opens its relative file', async () => {
    onDisk = { '/Users/you/orbital-wt/wt/src/a.ts': exact('src/a.ts') };
    const onOpenPath = vi.fn();
    inChat(<MarkdownContent content="`/Users/you/orbital-wt/wt/src/a.ts`" workspace={WS} onOpenPath={onOpenPath} />, 'wt', 'wt');
    await checked();
    fireEvent.click(screen.getByRole('button'));
    expect(onOpenPath).toHaveBeenCalledWith('src/a.ts');
  });
});

describe('MarkdownContent — looser shapes, existence is the gate (2026-12-16)', () => {
  it('a Chinese name is asked about and linked when it exists', async () => {
    onDisk = { '调研/报告.md': exact('调研/报告.md') };
    const onOpenPath = vi.fn();
    inChat(<MarkdownContent content="见 `调研/报告.md`。" workspace={WS} onOpenPath={onOpenPath} />);
    await checked();
    fireEvent.click(screen.getByRole('button'));
    expect(onOpenPath).toHaveBeenCalledWith('调研/报告.md');
  });

  it('a name with spaces links only as a whole span that exists', async () => {
    onDisk = { 'My Notes/plan v2.md': exact('My Notes/plan v2.md') };
    inChat(
      <MarkdownContent content="Open `My Notes/plan v2.md`, then run `python3 scripts/x.py`." workspace={WS} onOpenPath={vi.fn()} />,
    );
    await checked();
    expect(screen.getAllByRole('button')).toHaveLength(1);
    expect(screen.getByText('python3 scripts/x.py').tagName).toBe('CODE');
  });

  it('a link target with %20 or <…> is asked about decoded', async () => {
    inChat(
      <MarkdownContent content="[a](My%20Notes/a.md) and [b](<My Notes/b.md>)" workspace={WS} onOpenPath={vi.fn()} />,
    );
    await checked();
    expect(checkCalls[0].paths.sort()).toEqual(['My Notes/a.md', 'My Notes/b.md']);
  });

  it('URLs, versions and bare words are still never asked about', async () => {
    inChat(<MarkdownContent content="`https://x.io/a.md` `3.11` `v0.26.0` `useState` `npm install`" workspace={WS} onOpenPath={vi.fn()} />);
    await checked();
    expect(checkCalls).toEqual([]);
  });
});
