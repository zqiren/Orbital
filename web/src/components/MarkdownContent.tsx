// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import type { KeyboardEvent, MouseEvent as ReactMouseEvent, ReactNode } from 'react';
import {
  createContext, isValidElement, memo, useCallback, useContext, useEffect, useId, useLayoutEffect, useMemo,
  useRef, useState, useSyncExternalStore,
} from 'react';
import { createPortal } from 'react-dom';
import ReactMarkdown, { type Components, type Options } from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { FileText, PanelRightOpen } from 'lucide-react';
import {
  decodeHref, detectWorkspaceImage, detectWorkspacePath, joinUnder, namedAbsolutePaths, type DetectedPath, type PathKind,
} from '../utils/pathDetection';
import { pathCheckKey, pathCheckStore, type PathCheckAnswer } from '../utils/pathCheckStore';
import { useFilesSession } from '../hooks/filesSession';
import { revealOutsidePath, revealPath } from '../hooks/useFiles';
import { canRevealInFileManager, isWindowsClient } from '../utils/clientPlatform';
import { useT } from '../i18n/useT';
import { useWorkspaceImage } from '../hooks/useWorkspaceImage';
import CopyButton from './CopyButton';
import { ChatProjectContext, PathProjectContext, PathSessionContext } from './filePreviewContext';

interface MarkdownContentProps {
  content: string;
  /**
   * Absolute project workspace. Together with `onOpenPath`, enables clickable
   * workspace-relative paths (spec 002): markdown links to previewable
   * artifacts render as cards, source-file links + inline-code paths render as
   * chips, both opening the FilePreviewDrawer. When either is omitted (e.g. the
   * Files-tab FilePreview rendering a markdown file), no linkification happens.
   */
  workspace?: string;
  onOpenPath?: (path: string) => void;
  /** Extra remark plugins, run after GFM (FilePreview hides HTML comments — spec 088). */
  remarkPlugins?: Options['remarkPlugins'];
  /**
   * Spec 153: a markdown FILE's relative links (`notes.md`, `../a/b.md`).
   * Returns the opener for `href`, or null to keep it inert. Only consulted
   * where workspace linkification is off (FilePreview), which knows the
   * file's own folder.
   */
  relativeLink?: (href: string) => (() => void) | null;
}

/** http(s):// or protocol-relative `//` — anything that would leave the app. */
const EXTERNAL_HREF_RE = /^(?:https?:)?\/\//i;

/**
 * Render an anchor with exactly three live cases (spec 076): external
 * http(s)/protocol-relative links (externalized so they open in the system
 * browser instead of navigating the desktop shell's single webview frame —
 * see agent_os/desktop/main.py's origin guard for the backstop), in-page `#`
 * anchors, and `mailto:`. Everything else — absolute file paths, undetected
 * relative paths, foreign schemes like file:// — renders as an inert span
 * keeping the raw href as `title`: any other same-origin href hits the SPA
 * catch-all and reloads the whole app.
 */
// eslint-disable-next-line react-refresh/only-export-components -- shared with InlineMarkdown
export function renderAnchor(href: string | undefined, children: ReactNode) {
  if (href && EXTERNAL_HREF_RE.test(href)) {
    return (
      <a href={href} target="_blank" rel="noopener noreferrer">
        {children}
      </a>
    );
  }
  if (href && (href.startsWith('#') || href.toLowerCase().startsWith('mailto:'))) {
    return <a href={href}>{children}</a>;
  }
  return <span title={href}>{children}</span>;
}

/** What a path link's button needs beyond its look: the click, and the menu it may own. */
interface PathButtonProps {
  path: string;
  label: ReactNode;
  onClick: (event: ReactMouseEvent<HTMLButtonElement>) => void;
  /** Set when the click opens a menu of matches (spec 213 §6.3). */
  menu?: { open: boolean; id: string };
  /** A folder: the click shows it in Finder / File Explorer. */
  reveal?: boolean;
}

function menuAttrs(menu: PathButtonProps['menu']) {
  if (!menu) return {};
  return {
    'aria-haspopup': 'menu' as const,
    'aria-expanded': menu.open,
    'aria-controls': menu.open ? menu.id : undefined,
  };
}

/**
 * Inline clickable chip for a workspace path (source files + inline-code
 * spans). It replaces a plain code span once the check answers (spec 213), so
 * its box matches one: `leading-[1.3]` keeps the button (an inline-block) from
 * growing the line by ~2px, which moved the text when the span became a link
 * (measured in WebKit and Chromium).
 */
function PathChip({ path, label, onClick, menu, reveal }: PathButtonProps) {
  const t = useT();
  const aria = reveal
    ? t(isWindowsClient() ? 'chat.path.revealAria.explorer' : 'chat.path.revealAria.finder', { path })
    : t('chat.path.openAria', { path });
  return (
    <button
      type="button"
      onClick={onClick}
      title={aria}
      aria-label={aria}
      {...menuAttrs(menu)}
      className="text-left font-mono text-[0.85em] leading-[1.3] text-accent bg-sidebar rounded px-[0.35em] py-[0.15em] hover:underline cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
    >
      {label}
    </button>
  );
}

/** Block card for a previewable artifact link (.html, images, .csv, .md, .json). */
function PathCard({ path, label, onClick, menu }: PathButtonProps) {
  const t = useT();
  const filename = path.split('/').pop() || path;
  return (
    <button
      type="button"
      onClick={onClick}
      aria-label={t('chat.path.openAria', { path })}
      {...menuAttrs(menu)}
      className="my-2 flex w-full cursor-pointer items-center gap-3 surface-float surface-float-nested px-3 py-2.5 text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
    >
      <FileText size={18} className="shrink-0 text-secondary" />
      <span className="min-w-0 flex-1">
        <span className="block truncate text-body font-medium text-primary">{label}</span>
        <span className="block truncate font-mono text-micro text-secondary">{filename}</span>
      </span>
      <span className="shrink-0 inline-flex items-center gap-1 text-micro font-medium text-accent">
        <PanelRightOpen size={13} />
        {t('chat.path.open')}
      </span>
    </button>
  );
}

/** Caps an inline picture to the message width and a modest height. */
const IMAGE_BOX = 'max-w-full max-h-[360px] object-contain rounded-[var(--r-card)]';

/**
 * A workspace image drawn in the message (chat mode only). The bytes come
 * from the file-content route for the chat's project + worktree session (see
 * `useWorkspaceImage`); a click opens the file in the side panel, like its
 * card would. Anything that keeps the picture from showing — no project, a
 * missing file, a failed fetch, not an image, too large, bytes the browser
 * cannot decode — shows the file card instead, never a broken image.
 */
function WorkspaceImage({
  path,
  alt,
  onOpen,
}: {
  path: string;
  alt: string;
  onOpen: (p: string) => void;
}) {
  const t = useT();
  const projectId = useContext(ChatProjectContext);
  const sessionId = useFilesSession();
  const state = useWorkspaceImage(projectId, sessionId, path);
  const [undecodable, setUndecodable] = useState(false);
  if (state.status === 'error' || undecodable) {
    return <PathCard path={path} label={alt || path.split('/').pop() || path} onClick={() => onOpen(path)} />;
  }
  return (
    <button
      type="button"
      onClick={() => onOpen(path)}
      aria-label={t('chat.path.openAria', { path })}
      title={alt || undefined}
      className="my-2 block max-w-full cursor-pointer rounded-[var(--r-card)] focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
    >
      {state.status === 'ready' ? (
        <img
          src={state.src}
          alt={alt}
          onError={() => setUndecodable(true)}
          className={`block h-auto w-auto ${IMAGE_BOX}`}
        />
      ) : (
        <span
          aria-hidden="true"
          data-testid="workspace-image-placeholder"
          className="block h-40 w-64 max-w-full rounded-[var(--r-card)] bg-sidebar animate-pulse"
        />
      )}
    </button>
  );
}

/**
 * Spec 213 §6.3: the files a path with several matches stands for, at the
 * chip that was clicked; choosing one opens it. Portaled and fixed under the
 * chip, because the message body clips horizontally (overflow-x) and would
 * clip or scroll a menu inside it. A WAI-ARIA menu like PanelMoreMenu:
 * arrows / Home / End move, Escape or a choice closes it and returns focus,
 * a press outside or a scroll closes it.
 */
function PathMatchMenu({
  id, name, matches, anchor, onPick, onClose,
}: {
  id: string;
  name: string;
  matches: string[];
  anchor: HTMLElement;
  onPick: (path: string) => void;
  onClose: (refocus: boolean) => void;
}) {
  const t = useT();
  const menuRef = useRef<HTMLDivElement>(null);

  // Placed under the chip before the first paint, kept inside the window.
  useLayoutEffect(() => {
    const menu = menuRef.current;
    if (!menu) return;
    const rect = anchor.getBoundingClientRect();
    const left = Math.max(8, Math.min(rect.left, window.innerWidth - menu.offsetWidth - 8));
    menu.style.top = `${rect.bottom + 4}px`;
    menu.style.left = `${left}px`;
    menu.style.visibility = 'visible';
  }, [anchor]);

  useEffect(() => {
    menuRef.current?.querySelector<HTMLElement>('[role="menuitem"]')?.focus({ preventScroll: true });
  }, []);

  useEffect(() => {
    const inside = (target: EventTarget | null) =>
      target instanceof Node && (menuRef.current?.contains(target) || anchor.contains(target));
    const onMouseDown = (e: MouseEvent) => {
      if (!inside(e.target)) onClose(false);
    };
    const onScroll = (e: Event) => {
      if (!inside(e.target)) onClose(false);
    };
    const onResize = () => onClose(false);
    document.addEventListener('mousedown', onMouseDown);
    window.addEventListener('scroll', onScroll, true);
    window.addEventListener('resize', onResize);
    return () => {
      document.removeEventListener('mousedown', onMouseDown);
      window.removeEventListener('scroll', onScroll, true);
      window.removeEventListener('resize', onResize);
    };
  }, [anchor, onClose]);

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const items = Array.from(menuRef.current?.querySelectorAll<HTMLElement>('[role="menuitem"]') ?? []);
    const current = items.indexOf(document.activeElement as HTMLElement);
    let next: number;
    switch (e.key) {
      case 'ArrowDown':
        next = (current + 1) % items.length;
        break;
      case 'ArrowUp':
        next = current <= 0 ? items.length - 1 : current - 1;
        break;
      case 'Home':
        next = 0;
        break;
      case 'End':
        next = items.length - 1;
        break;
      case 'Escape':
        e.preventDefault();
        e.stopPropagation();
        onClose(true);
        return;
      case 'Tab':
        onClose(false);
        return;
      default:
        return;
    }
    e.preventDefault();
    items[next]?.focus();
  };

  return createPortal(
    <div
      ref={menuRef}
      id={id}
      role="menu"
      aria-label={t('chat.path.pickAria', { name })}
      onKeyDown={onKeyDown}
      style={{ top: 0, left: 0, visibility: 'hidden' }}
      className="fixed z-[120] min-w-[12rem] max-w-[min(32rem,calc(100vw-16px))] max-h-64 overflow-y-auto surface-float-pop py-1"
    >
      {matches.map((match) => (
        <button
          key={match}
          type="button"
          role="menuitem"
          tabIndex={-1}
          title={match}
          onClick={() => {
            onClose(true);
            onPick(match);
          }}
          className="block w-full truncate px-3 py-1.5 text-left font-mono text-caption text-primary hover:bg-card-hover focus:outline-none focus-visible:bg-card-hover"
        >
          {match}
        </button>
      ))}
    </div>,
    document.body,
  );
}

/** The store's answer for `key`, asked for once when there is none yet. */
function usePathCheck(key: string): PathCheckAnswer | undefined {
  const answer = useSyncExternalStore(pathCheckStore.subscribe, () => pathCheckStore.get(key));
  useEffect(() => {
    if (!answer) pathCheckStore.request(key);
  }, [key, answer]);
  return answer;
}

const OUTSIDE = new Set(['outside', 'outside_dir']);

/**
 * 2026-12-16: a relative span the project does not have, tried in each
 * outside folder its message names (`keys`, one exact join each). The
 * answer when exactly one join is an outside file or folder; `null` when
 * none or several are; `undefined` while any is unanswered. Nothing is
 * asked while `keys` is empty.
 */
function useJoinedCheck(keys: readonly string[]): PathCheckAnswer | null | undefined {
  const id = keys.join('\n');
  const snapshot = useSyncExternalStore(
    pathCheckStore.subscribe,
    () => keys.map((k) => pathCheckStore.get(k)?.status ?? '?').join('|'),
  );
  useEffect(() => {
    for (const key of id ? id.split('\n') : []) if (!pathCheckStore.get(key)) pathCheckStore.request(key);
  }, [id, snapshot]);
  if (keys.length === 0) return null;
  if (snapshot.split('|').includes('?')) return undefined;
  const hits = keys.map((k) => pathCheckStore.get(k)).filter((a) => a && OUTSIDE.has(a.status));
  return hits.length === 1 ? hits[0]! : null;
}

/** The outside folders a chat message names (rule: the same message only). */
const MessageFoldersContext = createContext<readonly string[]>([]);

const NO_KEYS: readonly string[] = [];

/** What a checked path needs from the message renderer: keys, open, reveal. */
interface PathScope {
  /** The store key for `path`, or null where nothing is checked. */
  keyOf: (path: string) => string | null;
  /** Keys for this relative path joined onto the message's outside folders. */
  joinedKeys: (path: string, folders: readonly string[]) => readonly string[];
  open: (path: string) => void;
  /** Reveal a folder; null where reveal cannot work (a phone, Linux). */
  reveal: ((path: string, outside: boolean) => void) | null;
}

/**
 * Spec 213: a detected path, drawn as a link only once the daemon confirms a
 * click opens something. Before the answer, and when it is `none`, `plain`
 * (the same code span or inert text any other span is). 2026-12-16: a folder
 * (in or outside the project) is a link that reveals it, where reveal works;
 * an outside file opens read-only; a relative span the project lacks may be
 * found in an outside folder its message names.
 */
function CheckedPath({
  detected, kind, label, scope, plain,
}: {
  detected: DetectedPath;
  kind: PathKind;
  label: ReactNode;
  scope: PathScope;
  plain: ReactNode;
}) {
  const path = detected.relativePath;
  const checkKey = scope.keyOf(path)!;
  const answer = usePathCheck(checkKey);
  const folders = useContext(MessageFoldersContext);
  const joined = useJoinedCheck(
    answer?.status === 'none' && !detected.absolute ? scope.joinedKeys(path, folders) : NO_KEYS,
  );
  const menuId = useId();
  // The chip whose menu is open (null = closed).
  const [menuAnchor, setMenuAnchor] = useState<HTMLElement | null>(null);
  const closeMenu = useCallback((refocus: boolean) => {
    setMenuAnchor((anchor) => {
      if (refocus) anchor?.focus({ preventScroll: true });
      return null;
    });
  }, []);
  const settled = answer?.status === 'none' ? joined : answer;
  if (!settled || settled.status === 'none') return <>{plain}</>;

  const target = settled.matches[0];
  if (settled.status === 'dir' || settled.status === 'outside_dir') {
    const reveal = scope.reveal;
    if (!reveal || !target) return <>{plain}</>;
    return (
      <PathChip path={path} label={label} reveal onClick={() => reveal(target, settled.status === 'outside_dir')} />
    );
  }
  if (settled.status === 'outside') {
    if (!target) return <>{plain}</>;
    const Button = kind === 'card' ? PathCard : PathChip;
    return <Button path={path} label={label} onClick={() => scope.open(target)} />;
  }

  const ambiguous = settled.status === 'ambiguous';
  const Button = kind === 'card' ? PathCard : PathChip;
  // An absolute spelling the daemon placed in the project (a worktree's
  // own path): open the workspace-relative file it answered with.
  const opened = detected.absolute && settled.status === 'exact' && target ? target : path;
  return (
    <>
      <Button
        path={path}
        label={label}
        onClick={ambiguous
          ? (event) => {
              const chip = event.currentTarget;
              setMenuAnchor((open) => (open ? null : chip));
            }
          : () => scope.open(opened)}
        menu={ambiguous ? { open: menuAnchor !== null, id: menuId } : undefined}
      />
      {ambiguous && menuAnchor && (
        <PathMatchMenu
          id={menuId}
          name={path.split('/').pop() || path}
          matches={settled.matches}
          anchor={menuAnchor}
          onPick={scope.open}
          onClose={closeMenu}
        />
      )}
    </>
  );
}

/**
 * Flatten a react-markdown child tree back to its source text.
 *
 * The `<pre>` renderer receives the already-built `<code>` ELEMENT, not the raw
 * fence body, so the text has to be walked back out of it. Highlighters and the
 * inline-path renderer can nest elements arbitrarily deep, hence the recursion
 * rather than a `String(children)`, which would yield "[object Object]".
 */
function extractText(node: ReactNode): string {
  if (node == null || typeof node === 'boolean') return '';
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(extractText).join('');
  if (isValidElement(node)) {
    return extractText((node.props as { children?: ReactNode }).children);
  }
  return '';
}

/**
 * A fenced code block with its own copy button (BACKLOG spec 068).
 *
 * The button floats over the block's top-right corner and is hover/focus
 * revealed, so a page of code blocks does not become a page of buttons. It sits
 * on a wrapper rather than inside the `<pre>` because `<pre>` is
 * `overflow-x: auto` (index.css) — a child positioned there would scroll away
 * with wide code instead of staying pinned to the visible corner.
 */
function CodeBlock({ children }: { children?: ReactNode }) {
  const t = useT();
  const text = extractText(children);
  return (
    <div className="group relative">
      <CopyButton
        text={text}
        size={13}
        ariaLabel={t('chat.code.copyAria')}
        data-testid="code-block-copy"
        className="absolute right-1.5 top-1.5 z-10 border border-border bg-card/90 p-1 opacity-0 shadow-[0_1px_2px_rgb(0_0_0/0.04)] backdrop-blur-sm transition-opacity group-hover:opacity-100 focus-visible:opacity-100"
      />
      <pre>{children}</pre>
    </div>
  );
}

// Memoized (spec 100 §3.4.8): the chat re-renders its whole transcript on
// every live update, and re-parsing each message's markdown is the cost. The
// props are a string plus stable references, so an unchanged message skips.
export default memo(function MarkdownContent({
  content,
  workspace,
  onOpenPath,
  remarkPlugins,
  relativeLink,
}: MarkdownContentProps) {
  // Spec 213: a detected path is checked against this project (and, in a
  // worktree session, its worktree) before it is drawn as a link.
  const projectId = useContext(PathProjectContext);
  const filesSession = useFilesSession();
  // 2026-12-16: the chat session whose own rows must name an outside path.
  const chatSession = useContext(PathSessionContext);
  // The outside folders this message names (a relative span may sit in one).
  const folders = useMemo(
    () => (chatSession && workspace && onOpenPath ? namedAbsolutePaths(content) : NO_KEYS),
    [chatSession, workspace, onOpenPath, content],
  );
  // Kind-aware path renderers are installed ONLY when a workspace + open
  // handler are supplied (i.e. in chat) — without them, react-markdown falls
  // back to the original bare behavior for paths, so reused surfaces
  // (Files-tab preview) are untouched. The external-link anchor renderer,
  // however, is installed in BOTH modes: external links must open outside the
  // app regardless of whether workspace linkification is active.
  const components = useMemo<Components>(() => {
    if (!workspace || !onOpenPath) {
      return {
        a({ href, children }) {
          const open = href && relativeLink ? relativeLink(href) : null;
          if (open) {
            return (
              <button
                type="button"
                onClick={open}
                title={href}
                className="cursor-pointer text-accent hover:underline focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50 rounded-sm"
              >
                {children}
              </button>
            );
          }
          return renderAnchor(href, children);
        },
        // Per-code-block copy is installed in BOTH modes, unlike the path
        // renderers above: copying a fence is useful wherever markdown renders
        // (chat and the Files-tab preview alike) and depends on no chat-only
        // prop.
        pre({ children }) {
          return <CodeBlock>{children}</CodeBlock>;
        },
      };
    }
    const ws = workspace;
    // No project, nothing to check against: nothing is linked.
    const keyOf = (path: string) => (projectId ? pathCheckKey(projectId, filesSession, path, chatSession) : null);
    // An absolute path the workspace prefix did not cover can only be a
    // worktree's (with a files session) or one the chat names (with a chat
    // session); with neither there is nothing to ask.
    const checkable = (detected: DetectedPath | null): detected is DetectedPath =>
      !!detected && !!keyOf(detected.relativePath) && (!detected.absolute || !!chatSession || !!filesSession);
    const scope: PathScope = {
      keyOf,
      joinedKeys: (path, messageFolders) =>
        projectId && chatSession
          ? messageFolders.map((folder) => pathCheckKey(projectId, filesSession, joinUnder(folder, path), chatSession))
          : NO_KEYS,
      open: onOpenPath,
      reveal: projectId && canRevealInFileManager()
        ? (path, outside) => {
            if (outside) {
              if (chatSession) void revealOutsidePath(projectId, chatSession, path);
            } else {
              void revealPath(projectId, path, filesSession);
            }
          }
        : null,
    };
    return {
      a({ href, children }) {
        const detected = href ? detectWorkspacePath(decodeHref(href), ws) : null;
        // Non-workspace link, or one not confirmed yet → plain anchor,
        // externalized if external.
        const plain = renderAnchor(href, children);
        if (!checkable(detected)) return plain;
        // The markdown link text is the label (always present); the card also
        // shows the filename as a subtitle, so an empty label degrades cleanly.
        return (
          <CheckedPath detected={detected} kind={detected.kind} label={children} scope={scope} plain={plain} />
        );
      },
      code({ className, children }) {
        const text = String(children ?? '');
        // Only INLINE code spans are linkified (spec §0.3): fenced blocks carry
        // a `language-*` class and/or newlines — never treat those as a path.
        const isFenced = !!className && /\blanguage-/.test(className);
        const isInline = !isFenced && !text.includes('\n');
        const detected = isInline ? detectWorkspacePath(text, ws) : null;
        const plain = <code className={className}>{children}</code>;
        if (!checkable(detected)) return plain;
        // Inline code always renders as a chip (never a card mid-sentence).
        return <CheckedPath detected={detected} kind="chip" label={children} scope={scope} plain={plain} />;
      },
      img({ src, alt }) {
        const raw = typeof src === 'string' ? src : '';
        const altText = alt ?? '';
        // Remote and inline-data pictures load as before, capped in size.
        if (EXTERNAL_HREF_RE.test(raw) || /^data:image\//i.test(raw)) {
          return <img src={raw} alt={altText} className={IMAGE_BOX} />;
        }
        // A workspace image: drawn from the project's files.
        const image = raw ? detectWorkspaceImage(raw, ws) : null;
        if (image) {
          return <WorkspaceImage key={image} path={image} alt={altText} onOpen={onOpenPath} />;
        }
        // Anything else (`/tmp/x.png`, `file://…`, a workspace file that is
        // not an image) is never fetched as a picture: inert text, never a
        // same-origin request that returns the app HTML. A path the daemon
        // confirms becomes a card like a link's, so a picture outside the
        // project the chat names opens read-only in the side panel.
        const plain = <span title={raw || undefined}>{altText || raw}</span>;
        const detected = raw ? detectWorkspacePath(decodeHref(raw), ws) : null;
        if (!checkable(detected)) return plain;
        const label = altText || detected.relativePath.split('/').pop() || detected.relativePath;
        return <CheckedPath detected={detected} kind="card" label={label} scope={scope} plain={plain} />;
      },
      pre({ children }) {
        return <CodeBlock>{children}</CodeBlock>;
      },
    };
  }, [workspace, onOpenPath, relativeLink, projectId, filesSession, chatSession]);

  return (
    <div className="markdown-content">
      <MessageFoldersContext.Provider value={folders}>
        <ReactMarkdown remarkPlugins={[remarkGfm, ...(remarkPlugins ?? [])]} components={components}>
          {content}
        </ReactMarkdown>
      </MessageFoldersContext.Provider>
    </div>
  );
});
