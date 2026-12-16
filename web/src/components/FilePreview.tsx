// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import {
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type IframeHTMLAttributes,
  type ReactNode,
} from 'react';
import {
  File,
  Download,
  Copy,
  Check,
  Pencil,
  ChevronLeft,
  FolderOpen,
  Globe,
  Info,
  SquareArrowOutUpRight,
} from 'lucide-react';
import type { FileContent } from '../types';
import MarkdownContent from './MarkdownContent';
import { OpenPathContext } from './filePreviewContext';
import AnnotateOverlay from './panel/AnnotateOverlay';
import PanelMoreMenu, { type PanelMenuItem } from './panel/PanelMoreMenu';
import DocumentPreview from './preview/DocumentPreview';
import DocumentNav from './preview/DocumentNav';
import { useDocumentController } from './preview/documentController';
import type { AnnotationBox } from '../utils/annotations';
import { revealLabelKey } from '../utils/clientPlatform';
import { useT } from '../i18n/useT';
import { api } from '../config';
import { fileContentPath } from '../hooks/useFiles';
import { useHistoryPanel } from './history/useHistoryPanel';
import { useParentScrollHairline } from '../hooks/useScrollHairline';
import { bumpFileHistory, SETTLE_MS } from '../hooks/useFileHistory';

/**
 * Spec 153: the workspace path a relative markdown link in the file at
 * `fromPath` (workspace-relative) points at, or null for anything that is not
 * a plain relative file link: external / `#` / `mailto:` / any scheme, an
 * absolute path, or one that climbs out of the workspace.
 */
export function resolveRelativeLink(fromPath: string, href: string): string | null {
  const raw = href.trim();
  if (!raw || raw.startsWith('#') || raw.startsWith('/') || raw.startsWith('\\')) return null;
  if (/^[a-z][a-z0-9+.-]*:/i.test(raw)) return null; // http:, mailto:, file:, C: …
  let target = raw.split('#', 1)[0].split('?', 1)[0];
  try {
    target = decodeURIComponent(target);
  } catch {
    /* keep the raw text */
  }
  if (!target) return null;
  const parts = fromPath.replace(/\\/g, '/').split('/').filter(Boolean);
  parts.pop(); // the file itself
  for (const seg of target.replace(/\\/g, '/').split('/')) {
    if (!seg || seg === '.') continue;
    if (seg === '..') {
      if (parts.length === 0) return null;
      parts.pop();
    } else {
      parts.push(seg);
    }
  }
  return parts.length ? parts.join('/') : null;
}

export interface FilePreviewProps {
  fileContent: FileContent | null;
  loading: boolean;
  selectedPath: string | null;
  /**
   * Persist edited content for a `.md` file (last-write-wins). Resolves `true`
   * on success, `false` on failure. Its presence is what makes markdown
   * EDITABLE — omit it and the pane stays read-only (chat/Files both pass it,
   * threading the project id). Never wired for a truncated file (see `editable`).
   */
  onSave?: (path: string, content: string) => Promise<boolean>;
  /**
   * Spec 078 §5.4 (workstream E): when true, selecting text shows a "Quote"
   * affordance and `onQuote` receives {path, text, lines?}. Optional; the
   * panel's FilesView passes them, the Files tab does not.
   */
  quoting?: boolean;
  /**
   * text present → a text-span quote; box present → an image-region quote
   * (imageDataUrl = the rendered image for the annotated PNG); neither → a
   * whole-file quote (binary previews). FilesView maps this to AnnotationDraft.
   */
  onQuote?: (quote: {
    path: string;
    text?: string;
    lines?: [number, number];
    box?: { x: number; y: number; w: number; h: number };
    imageDataUrl?: string;
  }) => void;
  /**
   * Spec 088 — opt-in compact header for the docked workspace panel: ONE row
   * of icon Back · filename · `headerExtras` · the file's mode actions (Edit,
   * or Write|Preview · Cancel · Save) · More (Copy / Download, Open full width).
   * Loading and error states keep the row, so Back is never lost. Omit it (the
   * Files tab) and every header renders exactly as before.
   */
  panelHeader?: {
    onBack: () => void;
    /** Back's label when it does not go back to the file list (the
     *  Workbench pane's back returns to the chat). Default 返回文件列表. */
    backLabel?: string;
    /** Spec 137: "Open full width" — maximize the panel on this file.
     *  Absent where the panel cannot maximize (the phone's bottom sheet). */
    onOpenInFiles?: () => void;
  };
  /**
   * Spec 088/090 extension point: navigation a document renderer places in the
   * panel header row, after the filename and before More (PDF page x/y + zoom,
   * sheet tabs). Only rendered with `panelHeader`.
   */
  headerExtras?: ReactNode;
  /**
   * Spec 093 — show the previewed file in Finder / File Explorer. The parent
   * owns the call and passes this only where it can work (never through the
   * relay). The Files tab gets a header button, the panel a More-menu item;
   * omit it and nothing renders.
   */
  onReveal?: (path: string) => void;
  /**
   * Open the previewed HTML file in the browser on the machine running
   * Orbital. Offered beside `onReveal` (same gating by the parent), and only
   * by an HTML file's preview; omit it and nothing renders.
   */
  onOpenInBrowser?: (path: string) => void;
  /**
   * Spec 065 — per-file version history. With it, once the project has a
   * recorded change, the header carries the 历史 glyph and the body can show
   * the history column and a version's tinted view (a third mode beside
   * rendered/source and edit). Without it, or before the first change (D10),
   * the pane renders exactly as before. `onChanged` is told after a restore
   * rewrote the file so the parent re-reads it.
   */
  history?: { projectId: string; onChanged?: () => void };
}

// Defense-in-depth CSP for the HTML preview iframe (spec 003 §0.1). The
// load-bearing control is the OPAQUE ORIGIN from omitting `allow-same-origin`;
// this string is belt-and-suspenders only. Note the iframe `csp` attribute is
// not broadly enforced (it was dropped from Blink), so treat it as a hint, not
// a guarantee — it can only ever further restrict, never weaken the sandbox.
const HTML_IFRAME_CSP =
  "default-src 'none'; script-src 'unsafe-inline' https:; " +
  "style-src 'unsafe-inline'; img-src data: https:; font-src data:";

type QuoteFn = NonNullable<FilePreviewProps['onQuote']>;

/** 1-based line number of a character offset in `source`. */
function lineAt(source: string, offset: number): number {
  let n = 1;
  for (let i = 0; i < offset && i < source.length; i++) {
    if (source.charCodeAt(i) === 10) n++;
  }
  return n;
}

/**
 * Inclusive 1-based line range for a half-open character range. The end line
 * is taken from the LAST selected character, so a selection that stops right
 * after a newline does not claim the following line.
 */
function linesFromOffsets(
  source: string,
  start: number,
  end: number,
): [number, number] | undefined {
  if (start < 0 || end <= start || end > source.length) return undefined;
  return [lineAt(source, start), lineAt(source, Math.max(start, end - 1))];
}

/**
 * Line range for a rendered view, where DOM offsets do not map to the source:
 * resolved only when the selected text occurs EXACTLY ONCE (spec §13 Q4 —
 * "text always; lines when unique"). Ambiguous text keeps the verbatim quote
 * and drops the line numbers rather than guessing.
 */
function linesFromUniqueMatch(source: string, text: string): [number, number] | undefined {
  const first = source.indexOf(text);
  if (first < 0) return undefined;
  if (source.indexOf(text, first + 1) !== -1) return undefined;
  return linesFromOffsets(source, first, first + text.length);
}

/** Character offset of (node, offset) within `host`'s concatenated text. */
function textOffsetWithin(host: Node, node: Node, offset: number): number | null {
  if (node.nodeType !== Node.TEXT_NODE) return null;
  const walker = document.createTreeWalker(host, NodeFilter.SHOW_TEXT);
  let total = 0;
  let cur: Node | null;
  while ((cur = walker.nextNode()) !== null) {
    if (cur === node) return total + offset;
    total += (cur.textContent ?? '').length;
  }
  return null;
}

/**
 * Spec 105 — the text views' scroll container paints the sidebar background
 * so a short file still fills the panel, and the text block itself sizes to
 * its content. It used to carry `min-h-full` for that fill, but a percent
 * `min-height` makes WebKit treat the whole file as height-dependent on its
 * ancestors: every composer auto-resize (two layouts per keystroke) re-wrapped
 * and re-measured all of it — ~87 ms per key on a 10 KB file in the desktop
 * app, invisible in Chromium. The scroller is the element that owns the
 * visible area, so the background moves there at no layout cost.
 */
const TEXT_SCROLLER_CLASS = 'doc-sheet flex-1 overflow-auto bg-sidebar';
const SOURCE_PRE_CLASS = 'font-mono text-body text-primary p-4 whitespace-pre-wrap break-words';

/**
 * Spec 078 §5.4 — a text-like preview you can quote from. Wraps the existing
 * body untouched and adds a "Quote" pill on mouse-up over a non-empty
 * selection. Only mounted when `quoting` is on, so the non-panel Files tab
 * renders byte-identically to before.
 *
 * `exact` marks the source views (`<pre>`), where the DOM text IS the file
 * text and selection offsets translate straight to line numbers. The rendered
 * markdown view is not exact and falls back to the unique-match rule.
 */
function QuoteRegion({
  source,
  exact,
  path,
  onQuote,
  className,
  children,
}: {
  source: string;
  exact: boolean;
  path: string;
  onQuote: QuoteFn;
  className?: string;
  children: ReactNode;
}) {
  const t = useT();
  const hostRef = useRef<HTMLDivElement | null>(null);
  const [pill, setPill] = useState<
    { text: string; lines?: [number, number]; left: number; top: number } | null
  >(null);

  const handleMouseUp = () => {
    const host = hostRef.current;
    const sel = typeof window !== 'undefined' ? window.getSelection() : null;
    if (!host || !sel || sel.rangeCount === 0) {
      setPill(null);
      return;
    }
    const text = sel.toString();
    if (!text.trim()) {
      setPill(null);
      return;
    }
    const range = sel.getRangeAt(0);
    if (!host.contains(range.commonAncestorContainer)) {
      setPill(null);
      return;
    }

    let lines: [number, number] | undefined;
    if (exact) {
      const start = textOffsetWithin(host, range.startContainer, range.startOffset);
      const end = textOffsetWithin(host, range.endContainer, range.endOffset);
      lines =
        start !== null && end !== null
          ? linesFromOffsets(source, start, end)
          : linesFromUniqueMatch(source, text);
    } else {
      lines = linesFromUniqueMatch(source, text);
    }

    // Anchor the pill under the selection. jsdom has no Range rect, and a
    // missing rect just parks the pill at the region's top-left. The host is
    // the scroll container for the text views (spec 105), and an absolutely
    // positioned pill scrolls with the content, so the viewport-relative
    // offsets are shifted by the host's own scroll position.
    const rect =
      typeof range.getBoundingClientRect === 'function'
        ? range.getBoundingClientRect()
        : null;
    const hostRect = host.getBoundingClientRect();
    setPill({
      text,
      lines,
      left: rect ? Math.max(0, rect.left - hostRect.left + host.scrollLeft) : 0,
      top: rect ? Math.max(0, rect.bottom - hostRect.top + 4 + host.scrollTop) : 0,
    });
  };

  return (
    <div
      ref={hostRef}
      className={`relative ${className ?? ''}`}
      onMouseUp={handleMouseUp}
      data-testid="quote-region"
    >
      {children}
      {pill && (
        <button
          type="button"
          // mousedown would collapse the selection before the click lands.
          onMouseDown={(e) => e.preventDefault()}
          onClick={() => {
            onQuote({ path, text: pill.text, ...(pill.lines ? { lines: pill.lines } : {}) });
            setPill(null);
            try {
              window.getSelection()?.removeAllRanges();
            } catch {
              // ignore
            }
          }}
          style={{ position: 'absolute', left: pill.left, top: pill.top, zIndex: 10 }}
          className="text-micro font-medium px-2 py-1 rounded-md bg-accent text-white shadow-sm"
        >
          {t('panel.files.quote')}
        </button>
      )}
    </div>
  );
}

/** The slice of an mdast node the comment filter reads. */
interface MdNode {
  type: string;
  value?: string;
  children?: MdNode[];
}

const HTML_COMMENT_RE = /<!--[\s\S]*?-->/g;

/**
 * Spec 088 §7a.6 — a remark plugin that drops HTML comments from a rendered
 * Markdown preview. react-markdown shows raw HTML as literal text, so memory
 * bookkeeping such as `<!--mem id:… -->` read as prose. Only `html` nodes are
 * touched: a comment inside a code span or fence is code and stays, and text
 * that shares an HTML block with a comment survives.
 */
function remarkHideHtmlComments() {
  const prune = (node: MdNode) => {
    if (!node.children) return;
    node.children = node.children.filter((child) => {
      if (child.type !== 'html') {
        prune(child);
        return true;
      }
      child.value = (child.value ?? '').replace(HTML_COMMENT_RE, '');
      return child.value.trim() !== '';
    });
  };
  return prune;
}

const PREVIEW_REMARK_PLUGINS = [remarkHideHtmlComments];

/**
 * Spec 088 — the panel's contextual file header: one row for what the Files
 * tab spreads over a navigation bar and a file bar. The row is a size
 * container, so a narrow panel can hide secondary pieces (`@max-[24rem]:`)
 * while Back, Cancel and Save stay and only the filename truncates. Sticky, so
 * Back stays reachable in states that scroll as a whole.
 */
function PanelFileHeader({
  fileName,
  onBack,
  backLabel,
  extras,
  actions,
  menuItems,
}: {
  fileName: string;
  onBack: () => void;
  backLabel?: string;
  extras?: ReactNode;
  actions?: ReactNode;
  menuItems: PanelMenuItem[];
}) {
  const t = useT();
  // Design pass D: on the panel tone, no line at rest; a hairline while the
  // file under it is scrolled.
  const rowRef = useRef<HTMLDivElement>(null);
  const scrolled = useParentScrollHairline(rowRef, fileName);
  return (
    <div
      ref={rowRef}
      data-testid="file-preview-panel-header"
      data-scrolled={scrolled ? 'true' : 'false'}
      className="@container sticky top-0 z-20 flex shrink-0 min-w-0 items-center gap-1.5 bg-dock py-1.5 pl-1.5 pr-2"
    >
      <button
        type="button"
        onClick={onBack}
        aria-label={backLabel ?? t('panel.files.back')}
        title={backLabel ?? t('panel.files.back')}
        className="flex items-center justify-center w-7 h-7 shrink-0 rounded-md text-secondary hover:text-primary hover:bg-card-hover transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
      >
        <ChevronLeft size={16} aria-hidden />
      </button>
      <h3 title={fileName} className="min-w-0 flex-1 truncate text-title font-semibold text-primary">
        {fileName}
      </h3>
      {extras}
      {actions}
      {menuItems.length > 0 && <PanelMoreMenu items={menuItems} />}
    </div>
  );
}

/**
 * Read-only file preview pane (spec 002 §3.3). Lifted verbatim out of
 * `FileExplorer.tsx` into its own module so both the Files-tab explorer and the
 * `FilePreviewDrawer` (clickable chat paths) share one renderer. Behavior is
 * unchanged: image / binary / text(+markdown) variants, copy + download.
 *
 * Spec 078 §5.4 adds an opt-in quoting layer (`quoting` + `onQuote`): text
 * selection in the text-like views, a drag box over images, and a whole-file
 * action for previews with no renderer. With `quoting` off nothing about the
 * pane changes.
 */
export default function FilePreview({
  fileContent,
  loading,
  selectedPath,
  onSave,
  quoting,
  onQuote,
  panelHeader,
  headerExtras,
  onReveal,
  onOpenInBrowser,
  history,
}: FilePreviewProps) {
  const t = useT();
  const [copied, setCopied] = useState(false);
  // Spec 153: a relative link in a markdown file opens the file it names
  // through the same opener chat paths use (the panel, or the drawer).
  const openPath = useContext(OpenPathContext);
  // 2026-12-16: a file outside the project has no project-relative links.
  const outside = !!fileContent?.outside;
  const relativeLink = useMemo(() => {
    if (!openPath || !selectedPath || outside) return undefined;
    return (href: string) => {
      const target = resolveRelativeLink(selectedPath, href);
      return target ? () => openPath(target) : null;
    };
  }, [openPath, selectedPath, outside]);
  // HTML preview view mode. Ephemeral + shared across files (spec 003 §3.6):
  // defaults to "rendered", a toggle drops back to the source <pre>.
  const [htmlViewMode, setHtmlViewMode] = useState<'rendered' | 'source'>('rendered');
  // Markdown editing state (all hooks live ABOVE the early returns — rules of
  // hooks). `draft` is the textarea buffer; `override` holds the just-saved
  // draft so the view pane reflects the save even though `fileContent` is a
  // prop the parent hasn't re-fetched. `editView` toggles the textarea vs. a
  // live MarkdownContent preview of the draft.
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState('');
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState(false);
  const [editView, setEditView] = useState<'write' | 'preview'>('write');
  // The override stands in for a parent that has NOT re-fetched, so it is
  // remembered together with the fetched content it was saved over. Once the
  // parent does re-fetch — the panel re-reads the open file after every tool
  // result — and the content differs, the fetch is the newer truth: a lingering
  // override would hide the agent's next edit behind the user's last save.
  const [savedOverride, setSavedOverride] = useState<{ over: string; text: string } | null>(null);
  const override =
    savedOverride !== null && savedOverride.over === fileContent?.content
      ? savedOverride.text
      : null;
  // Spec 078: the rendered <img>, so a drag box measured in on-screen pixels
  // can be reported to the agent in IMAGE pixels (§5.4 "box in image pixels").
  const imgRef = useRef<HTMLImageElement | null>(null);
  const toImagePixels = useCallback((box: AnnotationBox): AnnotationBox => {
    const el = imgRef.current;
    const cw = el?.clientWidth ?? 0;
    const ch = el?.clientHeight ?? 0;
    const nw = el?.naturalWidth ?? 0;
    const nh = el?.naturalHeight ?? 0;
    if (cw <= 0 || ch <= 0 || nw <= 0 || nh <= 0) return box;
    const sx = nw / cw;
    const sy = nh / ch;
    return {
      x: Math.round(box.x * sx),
      y: Math.round(box.y * sy),
      w: Math.round(box.w * sx),
      h: Math.round(box.h * sy),
    };
  }, []);
  // Selecting a different file discards any in-flight edit + saved override so
  // one file's draft never bleeds into the next.
  useEffect(() => {
    setEditing(false);
    setDraft('');
    setSaving(false);
    setSaveError(false);
    setEditView('write');
    setSavedOverride(null);
  }, [selectedPath]);
  // Save raw text/HTML to disk. A `download` anchor writes a file and never
  // renders/executes in the app origin — safe even though blob: URLs are
  // SAME-ORIGIN with the app (which is exactly why we must NOT window.open one:
  // a top-level blob: document would run agent <script> with access to the
  // app's localStorage relay JWT). Mirrors `handleDownload` minus the base64
  // decode, since HTML content arrives as a raw string.
  const handleDownloadRaw = useCallback((content: string, mime: string, filename: string) => {
    const blob = new Blob([content], { type: mime || 'application/octet-stream' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, []);
  const handleDownload = useCallback((content: string, mime: string, filename: string) => {
    const bytes = Uint8Array.from(atob(content), c => c.charCodeAt(0));
    const blob = new Blob([bytes], { type: mime || 'application/octet-stream' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, []);
  // Spec 090 x 088: a document engine's navigation + download, lifted so the
  // panel header row can host them. A hook, so it sits before the early returns.
  const docController = useDocumentController();

  // Spec 065: the history mode. After a restore the parent re-reads the file
  // when it can; otherwise the text view re-reads it here and shows it through
  // the same override a save uses, so no surface keeps the replaced text.
  const fileContentRef = useRef(fileContent);
  useEffect(() => {
    fileContentRef.current = fileContent;
  });
  const historyProjectId = history?.projectId;
  const historyOnChanged = history?.onChanged;
  const historyOpts = useMemo(
    () =>
      historyProjectId
        ? {
            projectId: historyProjectId,
            onChanged: () => {
              if (historyOnChanged) {
                historyOnChanged();
                return;
              }
              const held = fileContentRef.current;
              if (!held) return;
              void api<FileContent>(fileContentPath(historyProjectId, held.path)).then(
                (next) => {
                  if (next && typeof next.content === 'string' && fileContentRef.current === held) {
                    setSavedOverride({ over: held.content, text: next.content });
                  }
                },
                () => {},
              );
            },
          }
        : undefined,
    [historyProjectId, historyOnChanged],
  );
  // An outside file (2026-12-16) has no history: read-only, nothing to undo.
  const hist = useHistoryPanel(outside ? undefined : historyOpts, selectedPath);

  // Spec 088: in the docked panel every state below, loading and error
  // included, leads with the one contextual header row. Nothing in the Files tab.
  const renderPanelHeader = (name: string, actions: ReactNode, menuItems: PanelMenuItem[]) =>
    panelHeader && (
      <PanelFileHeader
        fileName={name}
        onBack={panelHeader.onBack}
        backLabel={panelHeader.backLabel}
        extras={headerExtras}
        actions={actions}
        menuItems={menuItems}
      />
    );
  const openInFilesItems: PanelMenuItem[] = panelHeader?.onOpenInFiles
    ? [
        {
          id: 'open-in-files',
          label: t('panel.openInFiles'),
          icon: <FolderOpen size={14} aria-hidden />,
          onSelect: () => panelHeader?.onOpenInFiles?.(),
        },
      ]
    : [];

  if (!selectedPath) {
    return (
      <div className="flex items-center justify-center h-full min-h-[200px]">
        <p className="text-body text-secondary">{t('fileExplorer.selectFile')}</p>
      </div>
    );
  }

  const requestedName = selectedPath.split(/[\\/]/).pop() || selectedPath;

  if (loading) {
    const skeleton = (
      <div className="p-4">
        <div className="h-5 w-48 bg-sidebar rounded animate-pulse mb-4" />
        <div className="space-y-2">
          <div className="h-4 w-full bg-sidebar rounded animate-pulse" />
          <div className="h-4 w-3/4 bg-sidebar rounded animate-pulse" />
          <div className="h-4 w-5/6 bg-sidebar rounded animate-pulse" />
          <div className="h-4 w-2/3 bg-sidebar rounded animate-pulse" />
          <div className="h-4 w-4/5 bg-sidebar rounded animate-pulse" />
          <div className="h-4 w-1/2 bg-sidebar rounded animate-pulse" />
        </div>
      </div>
    );
    if (!panelHeader) return skeleton;
    return (
      <div className="flex flex-col h-full">
        {renderPanelHeader(requestedName, null, openInFilesItems)}
        {skeleton}
      </div>
    );
  }

  if (!fileContent) {
    const unableToLoad = (
      <div className="flex items-center justify-center h-full min-h-[200px]">
        <p className="text-body text-secondary">{t('fileExplorer.unableToLoad')}</p>
      </div>
    );
    if (!panelHeader) return unableToLoad;
    return (
      <div className="flex flex-col h-full">
        {renderPanelHeader(requestedName, null, openInFilesItems)}
        <div className="flex-1 min-h-0">{unableToLoad}</div>
      </div>
    );
  }

  const fileName = fileContent.path.split(/[\\/]/).pop() || fileContent.path;
  const fileType = fileContent.type ?? 'text';
  // What a quote names. `selectedPath` is the path the caller asked for (and
  // is non-null past the guard above); `fileContent.path` is the fallback.
  const quotePath = selectedPath || fileContent.path;
  // Spec 093: offered only once the file has loaded, so the path is a real one
  // (the panel may have asked for an abbreviated path it then resolved).
  const revealLabel = t(revealLabelKey());
  const revealItems: PanelMenuItem[] = onReveal
    ? [
        {
          id: 'reveal',
          label: revealLabel,
          icon: <SquareArrowOutUpRight size={14} aria-hidden />,
          onSelect: () => onReveal(quotePath),
        },
      ]
    : [];
  const revealButton = onReveal && (
    <button
      type="button"
      onClick={() => onReveal(quotePath)}
      className="flex items-center gap-1 shrink-0 whitespace-nowrap text-caption text-secondary hover:text-primary transition-colors"
    >
      <SquareArrowOutUpRight size={14} aria-hidden />
      {revealLabel}
    </button>
  );

  const handleCopy = async () => {
    try {
      // Copy the currently-shown content — the saved override when present, so
      // Copy after an edit yields the new text, not the stale prop.
      await navigator.clipboard.writeText(override ?? fileContent.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // clipboard API may fail in insecure contexts
    }
  };

  // Image preview
  if (fileType === 'image') {
    const imageDataUrl = `data:${fileContent.mime ?? 'image/png'};base64,${fileContent.content}`;
    const img = (
      <img
        ref={imgRef}
        src={imageDataUrl}
        alt={fileName}
        style={{ maxWidth: '100%', maxHeight: '100%', objectFit: 'contain' }}
      />
    );
    return (
      <div className="flex flex-col h-full">
        {panelHeader ? (
          renderPanelHeader(
            fileName,
            <span className="text-caption text-secondary shrink-0 @max-[24rem]:hidden">
              {formatSize(fileContent.size)}
            </span>,
            [...openInFilesItems, ...revealItems],
          )
        ) : (
          <div className="px-4 py-3 border-b border-border flex items-center justify-between">
            <h3 className="font-semibold text-title text-primary truncate">{fileName}</h3>
            <div className="flex items-center gap-2 ml-2 shrink-0">
              <span className="text-caption text-secondary">{formatSize(fileContent.size)}</span>
              {revealButton}
            </div>
          </div>
        )}
        <div className="doc-desk flex-1 overflow-auto flex items-center justify-center p-4 bg-sidebar">
          {quoting && onQuote ? (
            // The wrapper shrink-wraps the <img>, so the overlay's coordinate
            // space IS the displayed image (no letterboxing to correct for).
            <div className="relative inline-block max-w-full max-h-full leading-none">
              {img}
              <AnnotateOverlay
                active
                boxes={[]}
                onAdd={(box) =>
                  onQuote({
                    path: quotePath,
                    box: toImagePixels(box),
                    imageDataUrl,
                  })
                }
              />
            </div>
          ) : (
            img
          )}
        </div>
      </div>
    );
  }

  // Binary file info card
  if (fileType === 'binary') {
    return (
      <div className="flex flex-col h-full">
        {panelHeader ? (
          renderPanelHeader(fileName, null, [...openInFilesItems, ...revealItems])
        ) : (
          <div className="px-4 py-3 border-b border-border flex items-center justify-between gap-2">
            <h3 className="font-semibold text-title text-primary truncate">{fileName}</h3>
            {revealButton}
          </div>
        )}
        <div className="flex-1 flex items-center justify-center p-8">
          <div className="surface-float-static p-6 max-w-sm w-full text-center">
            <File size={48} className="mx-auto text-secondary mb-4" />
            <p className="font-semibold text-title text-primary mb-1">{fileName}</p>
            <p className="text-caption text-secondary mb-1">{formatSize(fileContent.size)}</p>
            {fileContent.mime && (
              <p className="text-caption text-secondary mb-4">{fileContent.mime}</p>
            )}
            {fileContent.content && (
              <button
                onClick={() => handleDownload(fileContent.content, fileContent.mime || 'application/octet-stream', fileName)}
                className="inline-flex items-center gap-1.5 bg-accent text-white text-body font-medium rounded-lg px-4 py-2 hover:bg-accent/90 transition-all duration-150"
              >
                <Download size={14} />
                {t('fileExplorer.download')}
              </button>
            )}
            {/* Spec 078 §5.4: a preview with no renderer still has one thing
                worth quoting — the file itself. */}
            {quoting && onQuote && (
              <button
                onClick={() => onQuote({ path: quotePath })}
                className="mt-3 inline-flex items-center gap-1.5 border border-border text-primary text-body font-medium rounded-lg px-4 py-2 hover:bg-card transition-all duration-150"
              >
                {t('panel.files.quoteFile')}
              </button>
            )}
          </div>
        </div>
      </div>
    );
  }

  // Spec 090: PDF / Word / Excel / CSV render client-side from raw bytes.
  // DocumentPreview owns loading, failure + download fallback and the
  // navigation state; text selected in its body (PDF text layer, sheet cells)
  // quotes through the same QuoteRegion as the text views. In the docked panel
  // (spec 088) the navigation joins the one contextual header row, the "may
  // differ" note becomes an info icon, and Download / Quote this file / Open
  // in Files move into More, so no toolbar or note row stacks above the page.
  if (fileType === 'document') {
    const quoteFile = quoting && onQuote ? () => onQuote({ path: quotePath }) : undefined;
    const documentBody = (
      <DocumentPreview
        key={fileContent.path}
        fileContent={fileContent}
        controller={docController}
        showToolbar={!panelHeader}
        showNote={!panelHeader}
        onQuoteFile={quoteFile}
      />
    );
    const documentMenuItems: PanelMenuItem[] = [];
    if (docController.download) {
      documentMenuItems.push({
        id: 'download',
        label: t('fileExplorer.download'),
        icon: <Download size={14} aria-hidden />,
        onSelect: docController.download,
      });
    }
    if (quoteFile) {
      documentMenuItems.push({ id: 'quote-file', label: t('panel.files.quoteFile'), onSelect: quoteFile });
    }
    documentMenuItems.push(...openInFilesItems, ...revealItems);
    return (
      <div className="flex flex-col h-full">
        {panelHeader ? (
          renderPanelHeader(
            fileName,
            <>
              {hist.glyph}
              <DocumentNav nav={docController.nav} compact />
              <span
                role="img"
                aria-label={t('filePreview.doc.mayDiffer')}
                title={t('filePreview.doc.mayDiffer')}
                data-testid="document-may-differ"
                className="shrink-0 text-secondary @max-[20rem]:hidden"
              >
                <Info size={14} aria-hidden />
              </span>
            </>,
            documentMenuItems,
          )
        ) : (
          <div className="px-4 py-3 border-b border-border flex items-center justify-between">
            <h3 className="font-semibold text-title text-primary truncate">{fileName}</h3>
            <div className="flex items-center gap-2 ml-2 shrink-0">
              {hist.glyph}
              <span className="text-caption text-secondary">{formatSize(fileContent.size)}</span>
              {revealButton}
            </div>
          </div>
        )}
        {hist.wrap(
          <div className="flex-1 min-h-0">
            {quoting && onQuote ? (
              <QuoteRegion source="" exact={false} path={quotePath} onQuote={onQuote} className="h-full">
                {documentBody}
              </QuoteRegion>
            ) : (
              documentBody
            )}
          </div>,
          false,
        )}
      </div>
    );
  }

  // HTML preview: render visually in a sandboxed iframe (spec 003), with a
  // "Rendered | Source" toggle and an "Open in new tab" escape hatch.
  if (fileType === 'html') {
    const showSource = htmlViewMode === 'source';
    // Beside the reveal: the same gating (the parent passes it only where
    // the reveal can work), an icon with no words in the Files tab header.
    const openInBrowserLabel = t('fileExplorer.openInBrowser');
    const openInBrowserItems: PanelMenuItem[] = onOpenInBrowser
      ? [
          {
            id: 'open-in-browser',
            label: openInBrowserLabel,
            icon: <Globe size={14} aria-hidden />,
            onSelect: () => onOpenInBrowser(quotePath),
          },
        ]
      : [];
    const openInBrowserButton = onOpenInBrowser && (
      <button
        type="button"
        onClick={() => onOpenInBrowser(quotePath)}
        aria-label={openInBrowserLabel}
        title={openInBrowserLabel}
        className="flex items-center shrink-0 text-secondary hover:text-primary transition-colors"
      >
        <Globe size={14} aria-hidden />
      </button>
    );
    const renderedSourceToggle = (className: string) => (
      <div className={className}>
        <button
          onClick={() => setHtmlViewMode('rendered')}
          aria-pressed={!showSource}
          className={`text-caption px-2 py-1 transition-colors ${
            showSource ? 'text-secondary hover:text-primary' : 'bg-accent text-white'
          }`}
        >
          {t('fileExplorer.rendered')}
        </button>
        <button
          onClick={() => setHtmlViewMode('source')}
          aria-pressed={showSource}
          className={`text-caption px-2 py-1 transition-colors ${
            showSource ? 'bg-accent text-white' : 'text-secondary hover:text-primary'
          }`}
        >
          {t('fileExplorer.source')}
        </button>
      </div>
    );
    return (
      <div className="flex flex-col h-full">
        {panelHeader ? (
          renderPanelHeader(
            fileName,
            <>
              {hist.glyph}
              <span className="text-caption text-secondary shrink-0 @max-[24rem]:hidden">
                {formatSize(fileContent.size)}
              </span>
              {renderedSourceToggle('flex shrink-0 items-center rounded-md border border-border overflow-hidden')}
            </>,
            [
              {
                id: 'download',
                label: t('fileExplorer.download'),
                icon: <Download size={14} aria-hidden />,
                onSelect: () => handleDownloadRaw(fileContent.content, 'text/html', fileName),
              },
              ...openInFilesItems,
              ...revealItems,
              ...openInBrowserItems,
            ],
          )
        ) : (
          <div className="px-4 py-3 border-b border-border flex items-center justify-between gap-2">
            <h3 className="font-semibold text-title text-primary truncate">{fileName}</h3>
            <div className="flex items-center gap-2 shrink-0">
              {hist.glyph}
              <span className="text-caption text-secondary">{formatSize(fileContent.size)}</span>
              {renderedSourceToggle('flex items-center rounded-md border border-border overflow-hidden')}
              <button
                onClick={() => handleDownloadRaw(fileContent.content, 'text/html', fileName)}
                className="flex items-center gap-1 text-caption text-secondary hover:text-primary transition-colors"
              >
                <Download size={14} />
                {t('fileExplorer.download')}
              </button>
              {revealButton}
              {openInBrowserButton}
            </div>
          </div>
        )}
        {fileContent.truncated && (
          <div className="px-4 py-2 bg-sidebar border-b border-border">
            <p className="text-caption text-secondary">{t('fileExplorer.truncated')}</p>
          </div>
        )}
        {hist.wrap(showSource ? (
          // Spec 105: the scroller owns the background; the <pre> sizes to
          // its content (see TEXT_SCROLLER_CLASS).
          quoting && onQuote ? (
            <QuoteRegion
              source={fileContent.content}
              exact
              path={quotePath}
              onQuote={onQuote}
              className={TEXT_SCROLLER_CLASS}
            >
              <pre className={SOURCE_PRE_CLASS}>{fileContent.content}</pre>
            </QuoteRegion>
          ) : (
            <div className={TEXT_SCROLLER_CLASS}>
              <pre className={SOURCE_PRE_CLASS}>{fileContent.content}</pre>
            </div>
          )
        ) : (
          <div className="flex-1 flex flex-col min-h-0">
            <p className="px-4 py-1.5 text-caption text-secondary bg-sidebar border-b border-border shrink-0">
              {t('fileExplorer.sandboxedHint')}
            </p>
            <iframe
              key={fileContent.path}
              title={fileName}
              srcDoc={fileContent.content}
              sandbox="allow-scripts"
              referrerPolicy="no-referrer"
              className="flex-1 w-full border-0 bg-white"
              // `csp` is a non-standard, inconsistently-enforced iframe
              // attribute that can only further restrict (never weaken) — the
              // opaque-origin sandbox is the real control. Not in React's TS
              // types, so bridge it as an extra prop.
              {...({ csp: HTML_IFRAME_CSP } as unknown as IframeHTMLAttributes<HTMLIFrameElement>)}
            />
          </div>
        ), false)}
      </div>
    );
  }

  // Text preview (default, backward compatible). Markdown (`.md`) is
  // additionally EDITABLE when an `onSave` handler is supplied and the file was
  // not truncated (editing a partial draft would clobber the tail on save).
  const isMarkdown = fileName.toLowerCase().endsWith('.md');
  // Never for a file outside the project (2026-12-16): those are read-only.
  const editable = isMarkdown && !!onSave && !fileContent.truncated && !fileContent.outside;
  // View-mode content: the saved override wins over the fetched prop.
  const viewContent = override ?? fileContent.content;

  const handleStartEdit = () => {
    hist.close();
    setDraft(viewContent);
    setSaveError(false);
    setEditView('write');
    setEditing(true);
  };
  const handleCancelEdit = () => {
    setEditing(false);
    setDraft('');
    setSaveError(false);
  };
  const handleSave = async () => {
    if (!onSave) return;
    setSaving(true);
    setSaveError(false);
    const ok = await onSave(fileContent.path, draft);
    // Spec 065: a Files panel save is a version (attributed to the user).
    if (ok && historyProjectId) bumpFileHistory(historyProjectId, { again: SETTLE_MS });
    if (ok) {
      // Reflect the save locally (parent doesn't re-fetch) and exit edit mode.
      setSavedOverride({ over: fileContent.content, text: draft });
      setEditing(false);
    } else {
      // Keep the draft so the user doesn't lose edits; surface the failure.
      setSaveError(true);
    }
    setSaving(false);
  };

  // Header pieces shared by the Files-tab header and the panel header.
  const writePreviewToggle = (className: string) => (
    <div className={className}>
      <button
        onClick={() => setEditView('write')}
        aria-pressed={editView === 'write'}
        className={`text-caption px-2 py-1 transition-colors ${
          editView === 'write' ? 'bg-accent text-white' : 'text-secondary hover:text-primary'
        }`}
      >
        {t('fileExplorer.editWrite')}
      </button>
      <button
        onClick={() => setEditView('preview')}
        aria-pressed={editView === 'preview'}
        className={`text-caption px-2 py-1 transition-colors ${
          editView === 'preview' ? 'bg-accent text-white' : 'text-secondary hover:text-primary'
        }`}
      >
        {t('fileExplorer.editPreview')}
      </button>
    </div>
  );
  const cancelButton = (
    <button
      onClick={handleCancelEdit}
      disabled={saving}
      className="text-caption text-secondary hover:text-primary transition-colors disabled:opacity-50"
    >
      {t('fileExplorer.cancel')}
    </button>
  );
  const saveButton = (
    <button
      onClick={handleSave}
      disabled={saving}
      className="bg-accent text-white text-caption font-medium rounded-md px-2.5 py-1 hover:bg-accent/90 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
    >
      {saving ? t('fileExplorer.saving') : t('fileExplorer.save')}
    </button>
  );
  const editButton = editable && (
    <button
      onClick={handleStartEdit}
      className="flex items-center gap-1 text-caption text-secondary hover:text-primary transition-colors"
    >
      <Pencil size={14} />
      {t('fileExplorer.edit')}
    </button>
  );
  const tooLargeHint = (className: string) =>
    isMarkdown &&
    fileContent.truncated && (
      <span className={className} aria-disabled="true">
        {t('fileExplorer.editTooLarge')}
      </span>
    );

  // Spec 088 panel row. Viewing: Edit visible, Copy + Open in Files in More.
  // Editing: Write|Preview · Cancel · Save; below a 24rem row Write|Preview
  // folds into its own More, while Cancel and Save never move.
  const panelActions = editing ? (
    <>
      {writePreviewToggle('flex shrink-0 items-center rounded-md border border-border overflow-hidden @max-[24rem]:hidden')}
      {cancelButton}
      {saveButton}
      <PanelMoreMenu
        className="hidden @max-[24rem]:block"
        items={[
          {
            id: 'write',
            label: t('fileExplorer.editWrite'),
            checked: editView === 'write',
            onSelect: () => setEditView('write'),
          },
          {
            id: 'preview',
            label: t('fileExplorer.editPreview'),
            checked: editView === 'preview',
            onSelect: () => setEditView('preview'),
          },
        ]}
      />
    </>
  ) : (
    <>
      {hist.glyph}
      {editButton}
      {tooLargeHint('shrink-0 text-caption text-secondary opacity-70 @max-[24rem]:hidden')}
      <span role="status" className="shrink-0 text-caption text-secondary empty:hidden">
        {copied ? t('fileExplorer.copied') : ''}
      </span>
    </>
  );
  const copyItem: PanelMenuItem = {
    id: 'copy',
    label: t('fileExplorer.copy'),
    icon: <Copy size={14} aria-hidden />,
    onSelect: () => void handleCopy(),
  };

  return (
    <div className="flex flex-col h-full">
      {panelHeader ? (
        renderPanelHeader(fileName, panelActions, editing ? [] : [copyItem, ...openInFilesItems, ...revealItems])
      ) : (
        <div className="px-4 py-3 border-b border-border flex items-center justify-between gap-2">
          <h3 className="font-semibold text-title text-primary truncate">{fileName}</h3>
          <div className="flex items-center gap-2 shrink-0">
            {editing ? (
              <>
                {/* Write | Preview segmented toggle (mirrors the html Rendered|Source control). */}
                {writePreviewToggle('flex items-center rounded-md border border-border overflow-hidden')}
                {cancelButton}
                {saveButton}
              </>
            ) : (
              <>
                {hist.glyph}
                {editButton}
                {tooLargeHint('text-caption text-secondary opacity-70')}
                <button
                  onClick={handleCopy}
                  className="flex items-center gap-1 text-caption text-secondary hover:text-primary transition-colors"
                >
                  {copied ? <Check size={14} /> : <Copy size={14} />}
                  {copied ? t('fileExplorer.copied') : t('fileExplorer.copy')}
                </button>
                {revealButton}
              </>
            )}
          </div>
        </div>
      )}
      {fileContent.truncated && (
        <div className="px-4 py-2 bg-sidebar border-b border-border">
          <p className="text-caption text-secondary">
            {t('fileExplorer.truncated')}
          </p>
        </div>
      )}
      {saveError && (
        <div className="px-4 py-2 bg-error/10 border-b border-error/30">
          <p className="text-caption text-error">{t('fileExplorer.saveFailed')}</p>
        </div>
      )}
      {editing ? (
        editView === 'preview' ? (
          <div className="doc-sheet flex-1 overflow-auto bg-sidebar p-4 min-h-0">
            <MarkdownContent content={draft} remarkPlugins={PREVIEW_REMARK_PLUGINS} relativeLink={relativeLink} />
          </div>
        ) : (
          <textarea
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            spellCheck={false}
            aria-label={t('fileExplorer.edit')}
            className="flex-1 w-full min-h-0 resize-none font-mono text-body text-primary bg-sidebar p-4 outline-none border-0"
          />
        )
      ) : (
        hist.wrap((() => {
          const body = isMarkdown ? (
            <div className="p-4">
              <MarkdownContent content={viewContent} remarkPlugins={PREVIEW_REMARK_PLUGINS} relativeLink={relativeLink} />
            </div>
          ) : (
            <pre className={SOURCE_PRE_CLASS}>{viewContent}</pre>
          );
          // Spec 105: the scroller owns the background and, when quoting, IS
          // the quote region, so a mouse-up below a short file still lands in
          // it (the text block no longer stretches to the bottom).
          if (!quoting || !onQuote) return <div className={TEXT_SCROLLER_CLASS}>{body}</div>;
          // The <pre> renders the file text verbatim, so selection offsets
          // ARE source offsets. The rendered markdown view is not exact and
          // falls back to the unique-match rule for line numbers.
          return (
            <QuoteRegion
              source={viewContent}
              exact={!isMarkdown}
              path={quotePath}
              onQuote={onQuote}
              className={TEXT_SCROLLER_CLASS}
            >
              {body}
            </QuoteRegion>
          );
        })(), isMarkdown, PREVIEW_REMARK_PLUGINS)
      )}
    </div>
  );
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}
