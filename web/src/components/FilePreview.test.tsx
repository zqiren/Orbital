// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import FilePreview from './FilePreview';
import type { FileContent } from '../types';

const HTML_BODY =
  '<!doctype html><html><body><h1>Dashboard</h1><script>1+1</script></body></html>';

function htmlContent(overrides: Partial<FileContent> = {}): FileContent {
  return {
    path: 'report.html',
    content: HTML_BODY,
    size: HTML_BODY.length,
    truncated: false,
    type: 'html',
    mime: 'text/html',
    ...overrides,
  };
}

describe('FilePreview — html branch (spec 003)', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders a sandboxed iframe with scripts but NO same-origin', () => {
    const { container } = render(
      <FilePreview fileContent={htmlContent()} loading={false} selectedPath="report.html" />,
    );
    const iframe = container.querySelector('iframe');
    expect(iframe).not.toBeNull();
    // Scripts enabled (Option A), but opaque origin: same-origin must be absent.
    const sandbox = iframe!.getAttribute('sandbox') ?? '';
    expect(sandbox.split(/\s+/)).toContain('allow-scripts');
    expect(sandbox).not.toContain('allow-same-origin');
    // srcDoc carries the HTML; we never use dangerouslySetInnerHTML — so the
    // markup lives in the attribute string, NOT as live nodes in the parent DOM.
    expect(iframe!.getAttribute('srcdoc')).toBe(HTML_BODY);
    expect(container.querySelector('h1')).toBeNull();
    expect(container.querySelector('script')).toBeNull();
  });

  it('defaults to Rendered and switches to a <pre> source view on toggle', () => {
    const { container } = render(
      <FilePreview fileContent={htmlContent()} loading={false} selectedPath="report.html" />,
    );
    // Default = Rendered: iframe present, no <pre>.
    expect(container.querySelector('iframe')).not.toBeNull();
    expect(container.querySelector('pre')).toBeNull();

    // Toggle to Source.
    fireEvent.click(screen.getByRole('button', { name: 'Source' }));
    const pre = container.querySelector('pre');
    expect(pre).not.toBeNull();
    expect(pre!.textContent).toBe(HTML_BODY);
    expect(container.querySelector('iframe')).toBeNull();
  });

  it('Download saves the file via a download anchor — NOT a same-origin navigation', () => {
    // blob: URLs are SAME-ORIGIN with the app, so window.open of one would run
    // agent <script> with access to the app's localStorage relay JWT. The
    // escape hatch must be a download (writes a file, never executes), never a
    // window.open. Guard both: the anchor carries `download`, and window.open
    // is never called.
    const openSpy = vi.spyOn(window, 'open').mockImplementation(() => null);
    const createUrlSpy = vi
      .spyOn(URL, 'createObjectURL')
      .mockReturnValue('blob:mock-url');
    vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});

    render(
      <FilePreview fileContent={htmlContent()} loading={false} selectedPath="report.html" />,
    );
    expect(screen.queryByRole('button', { name: 'Open in new tab' })).toBeNull();

    // Capture the anchor the download handler creates (spy set up AFTER render
    // so only the handler's createElement('a') is intercepted).
    const realCreate = document.createElement.bind(document);
    let anchor: HTMLAnchorElement | undefined;
    vi.spyOn(document, 'createElement').mockImplementation(((tag: string) => {
      const el = realCreate(tag);
      if (tag === 'a') {
        anchor = el as HTMLAnchorElement;
        anchor.click = vi.fn(); // don't let jsdom attempt a navigation
      }
      return el;
    }) as typeof document.createElement);

    fireEvent.click(screen.getByRole('button', { name: 'Download' }));

    expect(anchor).toBeDefined();
    expect(anchor!.getAttribute('download')).toBe('report.html');
    expect(anchor!.click).toHaveBeenCalledTimes(1);
    // The downloaded Blob is typed text/html, and we never window.open it.
    const blobArg = createUrlSpy.mock.calls[0][0] as Blob;
    expect(blobArg.type).toBe('text/html');
    expect(openSpy).not.toHaveBeenCalled();
  });

  it('does NOT render an iframe for non-html types (svg stays an image)', () => {
    const svg: FileContent = {
      path: 'logo.svg',
      content: 'PHN2Zz48L3N2Zz4=', // base64, image branch
      size: 10,
      truncated: false,
      type: 'image',
      mime: 'image/svg+xml',
    };
    const { container } = render(
      <FilePreview fileContent={svg} loading={false} selectedPath="logo.svg" />,
    );
    expect(container.querySelector('iframe')).toBeNull();
    expect(container.querySelector('img')).not.toBeNull();
  });

  it('shows the truncation banner for oversized html', () => {
    render(
      <FilePreview
        fileContent={htmlContent({ truncated: true })}
        loading={false}
        selectedPath="report.html"
      />,
    );
    expect(screen.getByText(/truncated/i)).toBeInTheDocument();
  });

  // 2026-12-18: the page renders from its real place, so its relative
  // pictures, styles and scripts load (they failed from srcdoc).
  const PAGE_URL = '/api/v2/projects/p1/files/page/deliverables/index.html?v=abc-12';

  it('renders from the page route when the daemon gives one', () => {
    const { container } = render(
      <FilePreview
        fileContent={htmlContent({ page_url: PAGE_URL, revision: 'abc-12' })}
        loading={false}
        selectedPath="report.html"
      />,
    );
    const iframe = container.querySelector('iframe')!;
    expect(iframe.getAttribute('src')).toBe(`${window.location.origin}${PAGE_URL}`);
    expect(iframe.hasAttribute('srcdoc')).toBe(false);
    // The attribute holds as well as the route's sandbox header.
    expect(iframe.getAttribute('sandbox')).toBe('allow-scripts');
    expect(iframe.hasAttribute('csp')).toBe(false);
  });

  it('a changed file is a new page URL, so the frame reloads', () => {
    const { container, rerender } = render(
      <FilePreview fileContent={htmlContent({ page_url: PAGE_URL })} loading={false} selectedPath="report.html" />,
    );
    const next = '/api/v2/projects/p1/files/page/deliverables/index.html?v=abd-13';
    rerender(
      <FilePreview fileContent={htmlContent({ page_url: next })} loading={false} selectedPath="report.html" />,
    );
    expect(container.querySelector('iframe')!.getAttribute('src')).toBe(`${window.location.origin}${next}`);
  });

  it('without a page route (a phone, an older daemon) it renders the text as before', () => {
    const { container } = render(
      <FilePreview fileContent={htmlContent()} loading={false} selectedPath="report.html" />,
    );
    const iframe = container.querySelector('iframe')!;
    expect(iframe.getAttribute('srcdoc')).toBe(HTML_BODY);
    expect(iframe.hasAttribute('src')).toBe(false);
    expect(iframe.getAttribute('sandbox')).toBe('allow-scripts');
    expect(iframe.hasAttribute('csp')).toBe(false);
  });

  it('has no "untrusted" line above the page', () => {
    for (const fc of [htmlContent(), htmlContent({ page_url: PAGE_URL })]) {
      const { unmount } = render(<FilePreview fileContent={fc} loading={false} selectedPath="report.html" />);
      expect(screen.queryByText(/untrusted|sandboxed/i)).toBeNull();
      unmount();
    }
  });

  it('a truncated page that renders whole shows the banner only in Source', () => {
    render(
      <FilePreview
        fileContent={htmlContent({ truncated: true, page_url: PAGE_URL })}
        loading={false}
        selectedPath="report.html"
      />,
    );
    expect(screen.queryByText(/truncated/i)).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Source' }));
    expect(screen.getByText(/truncated/i)).toBeInTheDocument();
  });
});

const MD_BODY = '# Notes\n\nsome original body\n';

function mdContent(overrides: Partial<FileContent> = {}): FileContent {
  return {
    path: 'notes.md',
    content: MD_BODY,
    size: MD_BODY.length,
    truncated: false,
    type: 'text',
    ...overrides,
  };
}

describe('FilePreview — markdown editing (spec: editable .md)', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('shows an Edit button for a .md text file when onSave is provided', () => {
    render(
      <FilePreview
        fileContent={mdContent()}
        loading={false}
        selectedPath="notes.md"
        onSave={vi.fn()}
      />,
    );
    expect(screen.getByRole('button', { name: 'Edit' })).toBeInTheDocument();
  });

  it('shows NO Edit button when onSave is omitted', () => {
    render(
      <FilePreview fileContent={mdContent()} loading={false} selectedPath="notes.md" />,
    );
    expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull();
  });

  it('hides Edit and shows a too-large hint for a truncated markdown file', () => {
    render(
      <FilePreview
        fileContent={mdContent({ truncated: true })}
        loading={false}
        selectedPath="notes.md"
        onSave={vi.fn()}
      />,
    );
    expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull();
    expect(screen.getByText(/too large to edit/i)).toBeInTheDocument();
  });

  it('shows no Edit button for a non-.md text file even with onSave', () => {
    render(
      <FilePreview
        fileContent={mdContent({ path: 'notes.txt' })}
        loading={false}
        selectedPath="notes.txt"
        onSave={vi.fn()}
      />,
    );
    expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull();
  });

  it('clicking Edit reveals a textarea bound to the file content', () => {
    render(
      <FilePreview
        fileContent={mdContent()}
        loading={false}
        selectedPath="notes.md"
        onSave={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Edit' }));
    const textarea = screen.getByRole('textbox');
    expect(textarea).toBeInTheDocument();
    expect((textarea as HTMLTextAreaElement).value).toBe(MD_BODY);
  });

  it('Save calls onSave with the edited text and the pane then shows the new content', async () => {
    const onSave = vi.fn().mockResolvedValue(true);
    render(
      <FilePreview
        fileContent={mdContent()}
        loading={false}
        selectedPath="notes.md"
        onSave={onSave}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Edit' }));
    const textarea = screen.getByRole('textbox');
    fireEvent.change(textarea, { target: { value: 'edited-body-marker' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));

    await waitFor(() =>
      expect(onSave).toHaveBeenCalledWith('notes.md', 'edited-body-marker'),
    );
    // Back in view mode: the just-saved draft renders through MarkdownContent,
    // even though `fileContent` (a prop) still carries the old body.
    await screen.findByText('edited-body-marker');
    expect(screen.queryByRole('textbox')).toBeNull();
  });

  it('keeps the draft and surfaces a failure message when onSave returns false', async () => {
    const onSave = vi.fn().mockResolvedValue(false);
    render(
      <FilePreview
        fileContent={mdContent()}
        loading={false}
        selectedPath="notes.md"
        onSave={onSave}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Edit' }));
    fireEvent.change(screen.getByRole('textbox'), {
      target: { value: 'unsaved-draft-marker' },
    });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));

    await screen.findByText(/couldn't save/i);
    // Still editing, draft intact — edits are not lost on failure.
    expect((screen.getByRole('textbox') as HTMLTextAreaElement).value).toBe(
      'unsaved-draft-marker',
    );
  });
});

// ---------------------------------------------------------------------------
// Spec 078 §5.4 — quoting. `quoting` is opt-in: the panel's Files view passes
// it, the full-width Files tab does not, and with it off this pane must behave
// exactly as the tests above already assert.
// ---------------------------------------------------------------------------

/** The first text node under `root` whose content includes `needle`. */
function findTextNode(root: Node, needle: string): Text {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  let cur: Node | null;
  while ((cur = walker.nextNode()) !== null) {
    if ((cur.textContent ?? '').includes(needle)) return cur as Text;
  }
  throw new Error(`no text node containing ${JSON.stringify(needle)}`);
}

/** Select `[start, end)` of a text node, the way a drag-select would. */
function selectRange(node: Text, start: number, end: number) {
  const range = document.createRange();
  range.setStart(node, start);
  range.setEnd(node, end);
  const sel = window.getSelection()!;
  sel.removeAllRanges();
  sel.addRange(range);
}

const SOURCE = 'line one\nline two\nline three\nline four\n';

function txtContent(overrides: Partial<FileContent> = {}): FileContent {
  return {
    path: 'notes.txt',
    content: SOURCE,
    size: SOURCE.length,
    truncated: false,
    type: 'text',
    ...overrides,
  };
}

describe('FilePreview — quoting off (spec 078 §5.4)', () => {
  it('renders no quote affordances and no wrapper when `quoting` is absent', () => {
    const { container } = render(
      <FilePreview fileContent={txtContent()} loading={false} selectedPath="notes.txt" />,
    );
    expect(screen.queryByTestId('quote-region')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Quote' })).toBeNull();
    expect(container.querySelector('pre')!.textContent).toBe(SOURCE);
  });

  it('shows no Quote pill on selection when `quoting` is false', () => {
    render(
      <FilePreview
        fileContent={txtContent()}
        loading={false}
        selectedPath="notes.txt"
        quoting={false}
        onQuote={vi.fn()}
      />,
    );
    expect(screen.queryByTestId('quote-region')).toBeNull();
  });

  it('offers no whole-file quote on a binary preview when quoting is off', () => {
    render(
      <FilePreview
        fileContent={{
          path: 'handbook.pdf',
          content: '',
          size: 4096,
          truncated: false,
          type: 'binary',
          mime: 'application/pdf',
        }}
        loading={false}
        selectedPath="handbook.pdf"
      />,
    );
    expect(screen.queryByRole('button', { name: 'Quote this file' })).toBeNull();
  });
});

describe('FilePreview — text-span quoting (source view)', () => {
  afterEach(() => {
    window.getSelection()?.removeAllRanges();
  });

  it('shows a Quote pill on a selection and quotes the verbatim text with its line range', () => {
    const onQuote = vi.fn();
    render(
      <FilePreview
        fileContent={txtContent()}
        loading={false}
        selectedPath="notes.txt"
        quoting
        onQuote={onQuote}
      />,
    );
    const region = screen.getByTestId('quote-region');
    expect(screen.queryByRole('button', { name: 'Quote' })).toBeNull();

    // "line two\nline three" — offsets 9..28 of the source.
    selectRange(findTextNode(region, 'line one'), 9, 28);
    fireEvent.mouseUp(region);

    fireEvent.click(screen.getByRole('button', { name: 'Quote' }));
    expect(onQuote).toHaveBeenCalledWith({
      path: 'notes.txt',
      text: 'line two\nline three',
      lines: [2, 3],
    });
  });

  it('does not count the following line when the selection stops at a newline', () => {
    const onQuote = vi.fn();
    render(
      <FilePreview
        fileContent={txtContent()}
        loading={false}
        selectedPath="notes.txt"
        quoting
        onQuote={onQuote}
      />,
    );
    const region = screen.getByTestId('quote-region');
    // "line two\n" — the trailing newline must not claim line 3.
    selectRange(findTextNode(region, 'line one'), 9, 18);
    fireEvent.mouseUp(region);
    fireEvent.click(screen.getByRole('button', { name: 'Quote' }));
    expect(onQuote.mock.calls[0][0].lines).toEqual([2, 2]);
  });

  it('hides the pill again when the selection is emptied', () => {
    render(
      <FilePreview
        fileContent={txtContent()}
        loading={false}
        selectedPath="notes.txt"
        quoting
        onQuote={vi.fn()}
      />,
    );
    const region = screen.getByTestId('quote-region');
    selectRange(findTextNode(region, 'line one'), 0, 8);
    fireEvent.mouseUp(region);
    expect(screen.getByRole('button', { name: 'Quote' })).toBeInTheDocument();

    window.getSelection()!.removeAllRanges();
    fireEvent.mouseUp(region);
    expect(screen.queryByRole('button', { name: 'Quote' })).toBeNull();
  });

  it('ignores a whitespace-only selection', () => {
    render(
      <FilePreview
        fileContent={txtContent()}
        loading={false}
        selectedPath="notes.txt"
        quoting
        onQuote={vi.fn()}
      />,
    );
    const region = screen.getByTestId('quote-region');
    selectRange(findTextNode(region, 'line one'), 8, 9); // just the newline
    fireEvent.mouseUp(region);
    expect(screen.queryByRole('button', { name: 'Quote' })).toBeNull();
  });

  it('quotes from the html Source view too', () => {
    const onQuote = vi.fn();
    render(
      <FilePreview
        fileContent={htmlContent()}
        loading={false}
        selectedPath="report.html"
        quoting
        onQuote={onQuote}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Source' }));
    const region = screen.getByTestId('quote-region');
    const idx = HTML_BODY.indexOf('<h1>Dashboard</h1>');
    selectRange(findTextNode(region, '<h1>'), idx, idx + '<h1>Dashboard</h1>'.length);
    fireEvent.mouseUp(region);
    fireEvent.click(screen.getByRole('button', { name: 'Quote' }));
    expect(onQuote).toHaveBeenCalledWith({
      path: 'report.html',
      text: '<h1>Dashboard</h1>',
      lines: [1, 1],
    });
  });
});

const MD_QUOTE_SOURCE = '# Notes\n\nalpha unique line\n\nbeta and beta again\n';

describe('FilePreview — text-span quoting (rendered markdown)', () => {
  afterEach(() => {
    window.getSelection()?.removeAllRanges();
  });

  it('resolves the line range when the selected text occurs exactly once', () => {
    const onQuote = vi.fn();
    render(
      <FilePreview
        fileContent={mdContent({ content: MD_QUOTE_SOURCE })}
        loading={false}
        selectedPath="notes.md"
        quoting
        onQuote={onQuote}
      />,
    );
    const region = screen.getByTestId('quote-region');
    const node = findTextNode(region, 'alpha unique line');
    const at = node.textContent!.indexOf('unique line');
    selectRange(node, at, at + 'unique line'.length);
    fireEvent.mouseUp(region);
    fireEvent.click(screen.getByRole('button', { name: 'Quote' }));
    expect(onQuote).toHaveBeenCalledWith({
      path: 'notes.md',
      text: 'unique line',
      lines: [3, 3],
    });
  });

  it('omits the line range when the selected text is ambiguous in the source', () => {
    const onQuote = vi.fn();
    render(
      <FilePreview
        fileContent={mdContent({ content: MD_QUOTE_SOURCE })}
        loading={false}
        selectedPath="notes.md"
        quoting
        onQuote={onQuote}
      />,
    );
    const region = screen.getByTestId('quote-region');
    const node = findTextNode(region, 'beta and beta again');
    selectRange(node, 0, 4); // "beta" — twice in the source
    fireEvent.mouseUp(region);
    fireEvent.click(screen.getByRole('button', { name: 'Quote' }));
    // Verbatim text always; lines only when unique (spec §13 Q4).
    expect(onQuote).toHaveBeenCalledWith({ path: 'notes.md', text: 'beta' });
  });
});

// ---------------------------------------------------------------------------
// Spec 088 §7a.6 — HTML comments are bookkeeping, not prose: the rendered
// preview drops them, the editor keeps the raw file.
// ---------------------------------------------------------------------------

const MD_WITH_COMMENTS = [
  '<!--format PROJECT_STATE is what is true NOW-->',
  '',
  '# State',
  '',
  '- Card 18 pending user go. <!--mem id:773e25 touched:2026-09-09-->',
  '',
  '```html',
  '<!-- fenced comment stays -->',
  '```',
  '',
].join('\n');

describe('FilePreview — Markdown HTML comments (spec 088)', () => {
  it('drops HTML comments from the rendered preview but not code', () => {
    const { container } = render(
      <FilePreview
        fileContent={mdContent({ content: MD_WITH_COMMENTS })}
        loading={false}
        selectedPath="notes.md"
      />,
    );
    const rendered = container.querySelector('.markdown-content')!;
    expect(rendered.textContent).toContain('Card 18 pending user go.');
    expect(rendered.textContent).not.toContain('format PROJECT_STATE');
    expect(rendered.textContent).not.toContain('mem id:773e25');
    // Inside a fence it is code, not HTML, and stays visible.
    expect(rendered.textContent).toContain('<!-- fenced comment stays -->');
  });

  it('keeps every comment in the editor, and hides them again in the edit Preview', () => {
    render(
      <FilePreview
        fileContent={mdContent({ content: MD_WITH_COMMENTS })}
        loading={false}
        selectedPath="notes.md"
        onSave={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Edit' }));
    const textarea = screen.getByRole('textbox') as HTMLTextAreaElement;
    expect(textarea.value).toContain('<!--format PROJECT_STATE is what is true NOW-->');
    expect(textarea.value).toContain('<!--mem id:773e25 touched:2026-09-09-->');

    fireEvent.click(screen.getByRole('button', { name: 'Preview' }));
    expect(screen.queryByText(/mem id:773e25/)).toBeNull();
    expect(screen.getByText(/Card 18 pending user go\./)).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// Spec 088 — the docked panel's contextual header. Opt-in via `panelHeader`;
// without it every header above renders exactly as the Files tab has it.
// ---------------------------------------------------------------------------

function panelHeaderProps() {
  return { onBack: vi.fn(), onOpenInFiles: vi.fn() };
}

describe('FilePreview — default (Files tab) header is unchanged', () => {
  it('keeps Edit and Copy as visible buttons, with no Back and no More', () => {
    render(
      <FilePreview fileContent={mdContent()} loading={false} selectedPath="notes.md" onSave={vi.fn()} />,
    );
    expect(screen.getByRole('button', { name: 'Edit' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Copy' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Back to files' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'More actions' })).toBeNull();
    expect(screen.queryByTestId('file-preview-panel-header')).toBeNull();
  });

  it('keeps Download visible on the html header', () => {
    render(<FilePreview fileContent={htmlContent()} loading={false} selectedPath="report.html" />);
    expect(screen.getByRole('button', { name: 'Download' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'More actions' })).toBeNull();
  });
});

describe('FilePreview — panel header (spec 088)', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('is ONE row: icon Back · filename · Edit · More — Copy is not a visible button', () => {
    const header = panelHeaderProps();
    render(
      <FilePreview
        fileContent={mdContent({ path: 'docs/notes.md' })}
        loading={false}
        selectedPath="docs/notes.md"
        onSave={vi.fn()}
        panelHeader={header}
      />,
    );
    expect(screen.getAllByTestId('file-preview-panel-header')).toHaveLength(1);
    const row = screen.getByTestId('file-preview-panel-header');
    const back = within(row).getByRole('button', { name: 'Back to files' });
    expect(back).toHaveAttribute('data-tip', 'Back to files');
    expect(back).not.toHaveAttribute('title');
    expect(back.textContent).toBe(''); // icon-only
    expect(within(row).getByRole('heading', { name: 'notes.md' })).toBeInTheDocument();
    expect(within(row).getByRole('button', { name: 'Edit' })).toBeInTheDocument();
    expect(within(row).getByRole('button', { name: 'More actions' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Copy' })).toBeNull();

    fireEvent.click(back);
    expect(header.onBack).toHaveBeenCalledTimes(1);
  });

  it('Back can carry another label (the Workbench pane: back to the chat, not to files)', () => {
    render(
      <FilePreview
        fileContent={mdContent({ path: 'docs/notes.md' })}
        loading={false}
        selectedPath="docs/notes.md"
        panelHeader={{ onBack: vi.fn(), backLabel: 'Back' }}
      />,
    );
    const row = screen.getByTestId('file-preview-panel-header');
    const back = within(row).getByRole('button', { name: 'Back' });
    expect(back).toHaveAttribute('data-tip', 'Back');
    expect(within(row).queryByRole('button', { name: 'Back to files' })).toBeNull();
  });

  it('More holds Copy and Open full width', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
    const header = panelHeaderProps();
    render(
      <FilePreview
        fileContent={mdContent()}
        loading={false}
        selectedPath="notes.md"
        onSave={vi.fn()}
        panelHeader={header}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'More actions' }));
    expect(screen.getAllByRole('menuitem').map((i) => i.textContent)).toEqual(['Copy', 'Open full width']);
    fireEvent.click(screen.getByRole('menuitem', { name: 'Copy' }));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(MD_BODY));
    await screen.findByText('Copied');

    fireEvent.click(screen.getByRole('button', { name: 'More actions' }));
    fireEvent.click(screen.getByRole('menuitem', { name: 'Open full width' }));
    expect(header.onOpenInFiles).toHaveBeenCalledTimes(1);
  });

  it('edit mode swaps Edit/More for Write|Preview · Cancel · Save in the same row', () => {
    render(
      <FilePreview
        fileContent={mdContent()}
        loading={false}
        selectedPath="notes.md"
        onSave={vi.fn()}
        panelHeader={panelHeaderProps()}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Edit' }));
    const row = screen.getByTestId('file-preview-panel-header');
    expect(within(row).getByRole('button', { name: 'Back to files' })).toBeInTheDocument();
    expect(within(row).getByRole('button', { name: 'Write' })).toBeInTheDocument();
    expect(within(row).getByRole('button', { name: 'Preview' })).toBeInTheDocument();
    expect(within(row).getByRole('button', { name: 'Cancel' })).toBeInTheDocument();
    expect(within(row).getByRole('button', { name: 'Save' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull();

    fireEvent.click(within(row).getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByRole('textbox')).toBeNull();
    expect(screen.getByRole('button', { name: 'Edit' })).toBeInTheDocument();
  });

  it('edit mode’s narrow-width overflow offers only Write / Preview — never Cancel or Save', () => {
    render(
      <FilePreview
        fileContent={mdContent()}
        loading={false}
        selectedPath="notes.md"
        onSave={vi.fn()}
        panelHeader={panelHeaderProps()}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Edit' }));
    // The overflow trigger is CSS-hidden above the narrow container width;
    // jsdom has no container queries, so it is always reachable here.
    fireEvent.click(screen.getByRole('button', { name: 'More actions' }));
    expect(screen.getAllByRole('menuitemradio').map((i) => i.textContent)).toEqual(['Write', 'Preview']);
    expect(screen.queryByRole('menuitem')).toBeNull();
    fireEvent.click(screen.getByRole('menuitemradio', { name: 'Preview' }));
    expect(screen.queryByRole('textbox')).toBeNull(); // now showing the draft preview
    expect(screen.getByRole('button', { name: 'Save' })).toBeInTheDocument();
  });

  it('keeps Back while loading and when the file cannot be loaded', () => {
    const header = panelHeaderProps();
    const { rerender } = render(
      <FilePreview fileContent={null} loading selectedPath="docs/notes.md" panelHeader={header} />,
    );
    expect(screen.getByRole('button', { name: 'Back to files' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'notes.md' })).toBeInTheDocument();

    rerender(
      <FilePreview fileContent={null} loading={false} selectedPath="docs/notes.md" panelHeader={header} />,
    );
    expect(screen.getByText('Unable to load file')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Back to files' }));
    expect(header.onBack).toHaveBeenCalledTimes(1);
  });

  it('html: Rendered|Source stays visible, Download moves into More', () => {
    render(
      <FilePreview
        fileContent={htmlContent()}
        loading={false}
        selectedPath="report.html"
        panelHeader={panelHeaderProps()}
      />,
    );
    expect(screen.getByRole('button', { name: 'Source' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Download' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'More actions' }));
    expect(screen.getAllByRole('menuitem').map((i) => i.textContent)).toEqual(['Download', 'Open full width']);
  });

  it('image and binary previews get the same one-row header', () => {
    const header = panelHeaderProps();
    const { rerender } = render(
      <FilePreview
        fileContent={{ path: 'shots/a.png', content: 'AAAA', size: 4, truncated: false, type: 'image', mime: 'image/png' }}
        loading={false}
        selectedPath="shots/a.png"
        panelHeader={header}
      />,
    );
    expect(screen.getAllByTestId('file-preview-panel-header')).toHaveLength(1);
    expect(screen.getByRole('button', { name: 'Back to files' })).toBeInTheDocument();

    rerender(
      <FilePreview
        fileContent={{ path: 'a.pdf', content: '', size: 9, truncated: false, type: 'binary', mime: 'application/pdf' }}
        loading={false}
        selectedPath="a.pdf"
        panelHeader={header}
      />,
    );
    expect(screen.getAllByTestId('file-preview-panel-header')).toHaveLength(1);
    fireEvent.click(screen.getByRole('button', { name: 'More actions' }));
    fireEvent.click(screen.getByRole('menuitem', { name: 'Open full width' }));
    expect(header.onOpenInFiles).toHaveBeenCalledTimes(1);
  });

  it('hosts `headerExtras` in the row, before More (the spec 090 slot)', () => {
    render(
      <FilePreview
        fileContent={mdContent()}
        loading={false}
        selectedPath="notes.md"
        panelHeader={panelHeaderProps()}
        headerExtras={<span data-testid="doc-nav">page 1 / 3</span>}
      />,
    );
    const row = screen.getByTestId('file-preview-panel-header');
    const extras = within(row).getByTestId('doc-nav');
    const more = within(row).getByRole('button', { name: 'More actions' });
    expect(extras.compareDocumentPosition(more) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });
});

describe('FilePreview — image and binary quoting', () => {
  const image: FileContent = {
    path: 'shots/queue.png',
    content: 'AAAA',
    size: 4,
    truncated: false,
    type: 'image',
    mime: 'image/png',
  };

  it('mounts the annotate overlay over the image and quotes a dragged box', () => {
    const onQuote = vi.fn();
    render(
      <FilePreview
        fileContent={image}
        loading={false}
        selectedPath="shots/queue.png"
        quoting
        onQuote={onQuote}
      />,
    );
    const overlay = screen.getByTestId('annotate-overlay');
    expect(overlay).toHaveAttribute('data-active', 'true');

    fireEvent.pointerDown(overlay, { clientX: 10, clientY: 20, pointerId: 1 });
    fireEvent.pointerMove(overlay, { clientX: 70, clientY: 80, pointerId: 1 });
    fireEvent.pointerUp(overlay, { clientX: 70, clientY: 80, pointerId: 1 });
    fireEvent.change(screen.getByTestId('annotate-note'), { target: { value: 'this button' } });
    fireEvent.keyDown(screen.getByTestId('annotate-note'), { key: 'Enter' });

    expect(onQuote).toHaveBeenCalledWith({
      path: 'shots/queue.png',
      box: { x: 10, y: 20, w: 60, h: 60 },
      imageDataUrl: 'data:image/png;base64,AAAA',
    });
  });

  it('mounts no overlay when quoting is off', () => {
    render(
      <FilePreview fileContent={image} loading={false} selectedPath="shots/queue.png" />,
    );
    expect(screen.queryByTestId('annotate-overlay')).toBeNull();
  });

  it('offers a whole-file quote for a preview with no renderer', () => {
    const onQuote = vi.fn();
    render(
      <FilePreview
        fileContent={{
          path: 'docs/handbook.pdf',
          content: '',
          size: 4096,
          truncated: false,
          type: 'binary',
          mime: 'application/pdf',
        }}
        loading={false}
        selectedPath="docs/handbook.pdf"
        quoting
        onQuote={onQuote}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Quote this file' }));
    expect(onQuote).toHaveBeenCalledWith({ path: 'docs/handbook.pdf' });
  });
});

// ---------------------------------------------------------------------------
// Spec 093 — "Reveal in Finder" / "Show in File Explorer". Opt-in via
// `onReveal`; the parents pass it only where the reveal can work.
// ---------------------------------------------------------------------------

describe('FilePreview — reveal in the file manager (spec 093)', () => {
  function setPlatform(platform: string) {
    Object.defineProperty(window.navigator, 'platform', { value: platform, configurable: true });
  }
  afterEach(() => {
    delete (window.navigator as unknown as { platform?: string }).platform;
    vi.restoreAllMocks();
  });

  const image: FileContent = { path: 'shots/a.png', content: 'AAAA', size: 4, truncated: false, type: 'image', mime: 'image/png' };
  const binary: FileContent = { path: 'bin/a.dat', content: '', size: 9, truncated: false, type: 'binary', mime: 'application/octet-stream' };

  it('Files tab: every type header gets the action, and it reveals the previewed path', () => {
    setPlatform('MacIntel');
    const cases: [FileContent, string][] = [
      [mdContent({ path: 'docs/notes.md' }), 'docs/notes.md'],
      [htmlContent({ path: 'site/report.html' }), 'site/report.html'],
      [image, 'shots/a.png'],
      [binary, 'bin/a.dat'],
    ];
    for (const [content, path] of cases) {
      const onReveal = vi.fn();
      const { unmount } = render(
        <FilePreview fileContent={content} loading={false} selectedPath={path} onReveal={onReveal} />,
      );
      fireEvent.click(screen.getByRole('button', { name: 'Reveal in Finder' }));
      expect(onReveal).toHaveBeenCalledWith(path);
      unmount();
    }
  });

  it('is labelled for File Explorer on Windows', () => {
    setPlatform('Win32');
    render(<FilePreview fileContent={mdContent()} loading={false} selectedPath="notes.md" onReveal={vi.fn()} />);
    expect(screen.getByRole('button', { name: 'Show in File Explorer' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Reveal in Finder' })).toBeNull();
  });

  it('renders nothing without onReveal', () => {
    setPlatform('MacIntel');
    render(<FilePreview fileContent={mdContent()} loading={false} selectedPath="notes.md" />);
    expect(screen.queryByRole('button', { name: 'Reveal in Finder' })).toBeNull();
  });

  it('is hidden while editing, like Copy', () => {
    setPlatform('MacIntel');
    render(
      <FilePreview fileContent={mdContent()} loading={false} selectedPath="notes.md" onSave={vi.fn()} onReveal={vi.fn()} />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Edit' }));
    expect(screen.queryByRole('button', { name: 'Reveal in Finder' })).toBeNull();
  });

  it('panel: a More-menu item after Open full width, never a header button', () => {
    setPlatform('MacIntel');
    const onReveal = vi.fn();
    render(
      <FilePreview
        fileContent={mdContent({ path: 'docs/notes.md' })}
        loading={false}
        selectedPath="docs/notes.md"
        onSave={vi.fn()}
        panelHeader={panelHeaderProps()}
        onReveal={onReveal}
      />,
    );
    expect(screen.queryByRole('button', { name: 'Reveal in Finder' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'More actions' }));
    expect(screen.getAllByRole('menuitem').map((i) => i.textContent)).toEqual([
      'Copy',
      'Open full width',
      'Reveal in Finder',
    ]);
    fireEvent.click(screen.getByRole('menuitem', { name: 'Reveal in Finder' }));
    expect(onReveal).toHaveBeenCalledWith('docs/notes.md');
  });

  it('panel: html, image and binary menus carry it too', () => {
    setPlatform('Win32');
    for (const [content, path] of [
      [htmlContent(), 'report.html'],
      [image, 'shots/a.png'],
      [binary, 'bin/a.dat'],
    ] as [FileContent, string][]) {
      const onReveal = vi.fn();
      const { unmount } = render(
        <FilePreview
          fileContent={content}
          loading={false}
          selectedPath={path}
          panelHeader={panelHeaderProps()}
          onReveal={onReveal}
        />,
      );
      fireEvent.click(screen.getByRole('button', { name: 'More actions' }));
      fireEvent.click(screen.getByRole('menuitem', { name: 'Show in File Explorer' }));
      expect(onReveal).toHaveBeenCalledWith(path);
      unmount();
    }
  });

  it('panel: not offered before the file has loaded (the path may still be abbreviated)', () => {
    setPlatform('MacIntel');
    render(
      <FilePreview
        fileContent={null}
        loading
        selectedPath="notes.md"
        panelHeader={panelHeaderProps()}
        onReveal={vi.fn()}
      />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'More actions' }));
    expect(screen.getAllByRole('menuitem').map((i) => i.textContent)).toEqual(['Open full width']);
  });
});

// ---------------------------------------------------------------------------
// Open an HTML file in the browser, beside the reveal action. Opt-in via
// `onOpenInBrowser` (the parents pass it where the reveal is offered); only
// an HTML file's preview carries it.
// ---------------------------------------------------------------------------

describe('FilePreview — open an HTML file in the browser', () => {
  function setPlatform(platform: string) {
    Object.defineProperty(window.navigator, 'platform', { value: platform, configurable: true });
  }
  beforeEach(() => setPlatform('MacIntel'));
  afterEach(() => {
    delete (window.navigator as unknown as { platform?: string }).platform;
  });

  it('Files tab: an icon button beside the reveal, labelled by title and aria only', () => {
    const onOpenInBrowser = vi.fn();
    render(
      <FilePreview
        fileContent={htmlContent({ path: 'site/首页 v2.html' })}
        loading={false}
        selectedPath="site/首页 v2.html"
        onReveal={vi.fn()}
        onOpenInBrowser={onOpenInBrowser}
      />,
    );
    const button = screen.getByRole('button', { name: 'Open in browser' });
    expect(button).toHaveAttribute('data-tip', 'Open in browser');
    expect(button.textContent).toBe('');
    // Right after the reveal action.
    const reveal = screen.getByRole('button', { name: 'Reveal in Finder' });
    expect(reveal.nextElementSibling).toBe(button);
    fireEvent.click(button);
    expect(onOpenInBrowser).toHaveBeenCalledWith('site/首页 v2.html');
  });

  it('panel: a More-menu item right after the reveal', () => {
    const onOpenInBrowser = vi.fn();
    render(
      <FilePreview
        fileContent={htmlContent({ path: 'report.html' })}
        loading={false}
        selectedPath="report.html"
        panelHeader={panelHeaderProps()}
        onReveal={vi.fn()}
        onOpenInBrowser={onOpenInBrowser}
      />,
    );
    expect(screen.queryByRole('button', { name: 'Open in browser' })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'More actions' }));
    const labels = screen.getAllByRole('menuitem').map((i) => i.textContent);
    expect(labels.slice(-2)).toEqual(['Reveal in Finder', 'Open in browser']);
    fireEvent.click(screen.getByRole('menuitem', { name: 'Open in browser' }));
    expect(onOpenInBrowser).toHaveBeenCalledWith('report.html');
  });

  it('is never offered on a file that is not HTML', () => {
    const image: FileContent = { path: 'a.png', content: 'AAAA', size: 4, truncated: false, type: 'image', mime: 'image/png' };
    for (const [content, path] of [
      [mdContent({ path: 'notes.md' }), 'notes.md'],
      [image, 'a.png'],
    ] as [FileContent, string][]) {
      const { unmount } = render(
        <FilePreview
          fileContent={content}
          loading={false}
          selectedPath={path}
          onReveal={vi.fn()}
          onOpenInBrowser={vi.fn()}
        />,
      );
      expect(screen.getByRole('button', { name: 'Reveal in Finder' })).toBeInTheDocument();
      expect(screen.queryByRole('button', { name: 'Open in browser' })).toBeNull();
      unmount();
    }
  });

  it('renders nothing without onOpenInBrowser', () => {
    render(
      <FilePreview fileContent={htmlContent()} loading={false} selectedPath="report.html" onReveal={vi.fn()} />,
    );
    expect(screen.queryByRole('button', { name: 'Open in browser' })).toBeNull();
  });
});

// ---------------------------------------------------------------------------
// Spec 105 — no percent min-height on the text views. A percent `min-height`
// on the file `<pre>` makes WebKit re-wrap and re-measure the whole file on
// every composer height change (87 ms per keystroke on a 10 KB file). The
// scroller owns the background instead, so a short file still paints the
// sidebar colour to the bottom. jsdom can't measure layout; these pin the
// class contract and the quoting geometry, the WebKit numbers live in
// evidence/105-…/.
// ---------------------------------------------------------------------------

describe('FilePreview — text views carry no percent min-height (spec 105)', () => {
  const PERCENT_HEIGHT = /(^|\s)(min-h-full|h-full)(\s|$)/;

  function expectScrollerOwnsBackground(scroller: Element | null) {
    expect(scroller).not.toBeNull();
    expect(scroller!.className).toMatch(/(^|\s)overflow-auto(\s|$)/);
    expect(scroller!.className).toMatch(/(^|\s)bg-sidebar(\s|$)/);
    expect(scroller!.className).not.toMatch(PERCENT_HEIGHT);
  }

  it('text file, quoting off: the <pre> sizes to content and its scroller paints the background', () => {
    const { container } = render(
      <FilePreview fileContent={txtContent()} loading={false} selectedPath="notes.txt" />,
    );
    const pre = container.querySelector('pre')!;
    expect(pre.className).not.toMatch(PERCENT_HEIGHT);
    expectScrollerOwnsBackground(pre.parentElement);
    expect(container.querySelectorAll('.min-h-full')).toHaveLength(0);
  });

  it('text file, quoting on: the quote region IS the scroller, so a mouse-up below a short file still lands in it', () => {
    const { container } = render(
      <FilePreview
        fileContent={txtContent()}
        loading={false}
        selectedPath="notes.txt"
        quoting
        onQuote={vi.fn()}
      />,
    );
    const region = screen.getByTestId('quote-region');
    expectScrollerOwnsBackground(region);
    const pre = container.querySelector('pre')!;
    expect(pre.parentElement).toBe(region);
    expect(pre.className).not.toMatch(PERCENT_HEIGHT);
    expect(container.querySelectorAll('.min-h-full')).toHaveLength(0);
  });

  it('rendered markdown: the wrapper sizes to content and the scroller paints the background', () => {
    const md = '# Title\n\nbody text\n';
    for (const quoting of [false, true]) {
      const { container, unmount } = render(
        <FilePreview
          fileContent={{ path: 'notes.md', content: md, size: md.length, truncated: false, type: 'text' }}
          loading={false}
          selectedPath="notes.md"
          quoting={quoting}
          onQuote={vi.fn()}
        />,
      );
      const body = container.querySelector('.markdown-content')!;
      expect(body.parentElement!.className).not.toMatch(PERCENT_HEIGHT);
      expectScrollerOwnsBackground(body.parentElement!.parentElement);
      expect(container.querySelectorAll('.min-h-full')).toHaveLength(0);
      unmount();
    }
  });

  it('html source view: same contract as a text file', () => {
    for (const quoting of [false, true]) {
      const { container, unmount } = render(
        <FilePreview
          fileContent={htmlContent()}
          loading={false}
          selectedPath="report.html"
          quoting={quoting}
          onQuote={vi.fn()}
        />,
      );
      fireEvent.click(screen.getByRole('button', { name: 'Source' }));
      const pre = container.querySelector('pre')!;
      expect(pre.className).not.toMatch(PERCENT_HEIGHT);
      expectScrollerOwnsBackground(pre.parentElement);
      if (quoting) expect(pre.parentElement).toBe(screen.getByTestId('quote-region'));
      expect(container.querySelectorAll('.min-h-full')).toHaveLength(0);
      unmount();
    }
  });

  it('the Quote pill is anchored in scrolled content: the region\'s own scroll offset is added', () => {
    const onQuote = vi.fn();
    render(
      <FilePreview
        fileContent={txtContent()}
        loading={false}
        selectedPath="notes.txt"
        quoting
        onQuote={onQuote}
      />,
    );
    const region = screen.getByTestId('quote-region');
    // The region is the scroll container now, so an absolutely positioned
    // pill moves with the content: viewport-relative offsets must be shifted
    // by the scroll position or the pill lands one screen above the selection.
    Object.defineProperty(region, 'scrollTop', { value: 300, configurable: true });
    Object.defineProperty(region, 'scrollLeft', { value: 0, configurable: true });
    vi.spyOn(region, 'getBoundingClientRect').mockReturnValue({
      left: 10, top: 20, right: 400, bottom: 700, width: 390, height: 680, x: 10, y: 20, toJSON() {},
    } as DOMRect);
    // jsdom's Range has no getBoundingClientRect at all; define one for the test.
    Object.defineProperty(Range.prototype, 'getBoundingClientRect', {
      configurable: true,
      value: () => ({
        left: 50, top: 100, right: 120, bottom: 116, width: 70, height: 16, x: 50, y: 100, toJSON() {},
      }),
    });
    try {
      selectRange(findTextNode(region, 'line one'), 9, 28);
      fireEvent.mouseUp(region);
      const pill = screen.getByRole('button', { name: 'Quote' });
      expect(pill.style.left).toBe('40px'); // 50 - 10 + scrollLeft 0
      expect(pill.style.top).toBe('400px'); // 116 - 20 + 4 + scrollTop 300
      fireEvent.click(pill);
      expect(onQuote).toHaveBeenCalledWith({ path: 'notes.txt', text: 'line two\nline three', lines: [2, 3] });
    } finally {
      delete (Range.prototype as unknown as Record<string, unknown>).getBoundingClientRect;
      window.getSelection()?.removeAllRanges();
    }
  });
});

// 2026-12-16: a file outside the project the chat named is read-only, even
// when a parent hands it a save handler.
describe('FilePreview — an outside file is read-only', () => {
  it('shows no Edit button even with onSave', () => {
    render(
      <FilePreview
        fileContent={mdContent({ path: '/tmp/run/notes.md', outside: true })}
        loading={false}
        selectedPath="/tmp/run/notes.md"
        onSave={vi.fn()}
      />,
    );
    expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull();
    // The name shown is the file's, not the whole absolute path.
    expect(screen.getAllByText('notes.md').length).toBeGreaterThan(0);
  });

  it('a Windows path shows its file name', () => {
    render(
      <FilePreview
        fileContent={mdContent({ path: 'C:\\Users\\k\\out\\notes.md', outside: true })}
        loading={false}
        selectedPath={'C:\\Users\\k\\out\\notes.md'}
      />,
    );
    expect(screen.getAllByText('notes.md').length).toBeGreaterThan(0);
  });
});
