// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import { flushSync } from 'react-dom';
import {
  Folder,
  File,
  ChevronRight,
  ChevronDown,
  ArrowLeft,
  Plus,
  FolderOpen,
  SquareArrowOutUpRight,
} from 'lucide-react';
import { api, isRemotePhone } from '../config';
import type { FileEntry, DirectoryListing, FileContent } from '../types';
import FilePreview from './FilePreview';
import { fileContentPath, openInBrowser, revealPath, withFilesSession } from '../hooks/useFiles';
import { useFilesSession } from '../hooks/filesSession';
import { canRevealInFileManager, revealLabelKey } from '../utils/clientPlatform';
import { useT } from '../i18n/useT';
import type { StringKey } from '../i18n/strings';
import { useWorkspaceUpload } from '../hooks/useWorkspaceUpload';

interface FileExplorerProps {
  projectId: string;
  /**
   * Spec 078 D15: a workspace-relative file to reveal and select on open
   * ("Open in Files" from the workspace panel). Ancestors are expanded,
   * fetching their listings; then the file is selected. One-shot per value.
   * Spec 137: the maximized workspace panel passes the file it was showing.
   */
  initialPath?: string;
  /**
   * Spec 137: told when the user opens a file here, so the panel's docked
   * view shows the same file after a restore. Not re-revealed: the explorer
   * already has it selected.
   */
  onSelectFile?: (path: string) => void;
  /**
   * 2026-11-29: the tree only. A file click hands the path over (the project
   * context page opens it at full size) instead of previewing it in the
   * explorer's own right pane, which is not rendered.
   */
  onOpenFile?: (path: string) => void;
}

interface TreeNode {
  entry: FileEntry;
  path: string;
  children: TreeNode[] | null; // null = not loaded yet (directories), also null for files
  expanded: boolean;
  loading: boolean;
}

export default function FileExplorer({ projectId, initialPath, onSelectFile, onOpenFile }: FileExplorerProps) {
  const t = useT();
  // Session worktree: a worktree session's tree is the worktree's.
  const filesSession = useFilesSession();
  const [rootNodes, setRootNodes] = useState<TreeNode[]>([]);
  const [rootLoading, setRootLoading] = useState(true);
  const [selectedPath, setSelectedPath] = useState<string | null>(null);
  const [fileContent, setFileContent] = useState<FileContent | null>(null);
  const [contentLoading, setContentLoading] = useState(false);
  const [mobileShowPreview, setMobileShowPreview] = useState(false);

  // Upload is the phone's way in: through the relay the computer's disk is
  // out of reach. On the desktop the folder is one click away (footer), so
  // the explorer offers no upload there.
  const canUpload = isRemotePhone;
  const { upload, uploading, error: uploadError, clearError: clearUploadError } = useWorkspaceUpload(projectId);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Spec 093: Reveal in Finder / Show in File Explorer — tree rows, the
  // preview header and the footer's "Open project folder" ('' = the root).
  // An HTML file's preview also opens it in the browser, under the same gate.
  const canReveal = canRevealInFileManager();
  const [actionFailed, setActionFailed] = useState<StringKey | null>(null);
  const handleReveal = useCallback(
    async (path: string) => {
      setActionFailed(null);
      if (!(await revealPath(projectId, path, filesSession))) setActionFailed('fileExplorer.revealFailed');
    },
    [projectId, filesSession],
  );
  const handleOpenInBrowser = useCallback(
    async (path: string) => {
      setActionFailed(null);
      if (!(await openInBrowser(projectId, path, filesSession))) setActionFailed('fileExplorer.openInBrowserFailed');
    },
    [projectId, filesSession],
  );
  useEffect(() => {
    if (!actionFailed) return;
    const timer = setTimeout(() => setActionFailed(null), 4000);
    return () => clearTimeout(timer);
  }, [actionFailed]);

  const fetchDirectory = useCallback(
    async (path: string): Promise<FileEntry[]> => {
      const query = path ? `?path=${encodeURIComponent(path)}` : '';
      const data = await api<DirectoryListing>(
        withFilesSession(`/api/v2/projects/${encodeURIComponent(projectId)}/files${query}`, filesSession),
      );
      return sortEntries(data.entries);
    },
    [projectId, filesSession],
  );

  const fetchFileContent = useCallback(
    async (path: string) => {
      setContentLoading(true);
      try {
        // `document_preview=1`: this tab renders documents (spec 090), so it
        // opts in to the `document` envelope (see useFiles' fileContentPath).
        const data = await api<FileContent>(fileContentPath(projectId, path, undefined, filesSession));
        setFileContent(data);
      } catch {
        setFileContent(null);
      } finally {
        setContentLoading(false);
      }
    },
    [projectId, filesSession],
  );

  // Persist an edited `.md` file (last-write-wins). Mirrors `useFiles`'
  // saveFileContent — FileExplorer manages its own file I/O via `api`, so the
  // save path is local rather than routed through the hook. `api` auto-sets the
  // JSON Content-Type for the string body.
  const saveFileContent = useCallback(
    async (path: string, content: string): Promise<boolean> => {
      try {
        await api(
          `/api/v2/projects/${encodeURIComponent(projectId)}/files/content`,
          { method: 'PUT', body: JSON.stringify({ path, content, ...(filesSession && { session_id: filesSession }) }) },
        );
        return true;
      } catch {
        return false;
      }
    },
    [projectId, filesSession],
  );

  // Spec 065: a restore from the history column rewrote the open file —
  // re-read it in place (no loading flash; the view keeps its scroll).
  const selectedPathRef = useRef(selectedPath);
  useEffect(() => {
    selectedPathRef.current = selectedPath;
  });
  const handleHistoryChanged = useCallback(() => {
    const path = selectedPathRef.current;
    if (!path) return;
    void api<FileContent>(fileContentPath(projectId, path, undefined, filesSession)).then(
      (data) => {
        if (selectedPathRef.current === path) setFileContent(data);
      },
      () => {},
    );
  }, [projectId, filesSession]);
  const historyOpts = useMemo(
    () => ({ projectId, onChanged: handleHistoryChanged }),
    [projectId, handleHistoryChanged],
  );

  const refreshRoot = useCallback(() => {
    setRootLoading(true);
    fetchDirectory('').then((entries) => {
      setRootNodes(entries.map((entry) => toTreeNode(entry, '')));
      setRootLoading(false);
    }).catch(() => {
      setRootLoading(false);
    });
  }, [fetchDirectory]);

  useEffect(() => {
    let cancelled = false;
    setRootLoading(true);
    setRootNodes([]);
    setSelectedPath(null);
    setFileContent(null);
    setMobileShowPreview(false);
    clearUploadError();
    setActionFailed(null);

    fetchDirectory('').then((entries) => {
      if (cancelled) return;
      setRootNodes(entries.map((entry) => toTreeNode(entry, '')));
      setRootLoading(false);
    }).catch(() => {
      if (!cancelled) setRootLoading(false);
    });

    return () => { cancelled = true; };
  }, [projectId, fetchDirectory, clearUploadError]);

  const toggleDirectory = useCallback(
    async (path: string) => {
      let needsFetch = false;

      // flushSync required: the updater sets needsFetch inside setState,
      // which React 19 may defer. Without flushSync, needsFetch can remain
      // false and the fetch is skipped, causing an infinite loading spinner.
      flushSync(() => {
        setRootNodes((prev) => {
          const target = findNode(prev, path);
          if (!target) return prev;

          if (target.expanded) {
            return updateNode(prev, path, { expanded: false });
          }
          if (target.children !== null) {
            return updateNode(prev, path, { expanded: true });
          }
          // Guard against duplicate fetches (e.g. rapid double-click):
          // if already loading, don't start another fetch.
          if (target.loading) {
            return prev;
          }
          needsFetch = true;
          return updateNode(prev, path, { loading: true, expanded: true });
        });
      });

      if (needsFetch) {
        try {
          const entries = await fetchDirectory(path);
          const children = entries.map((entry) => toTreeNode(entry, path));
          setRootNodes((prev) => setNodeChildren(prev, path, children));
        } catch {
          setRootNodes((prev) => setNodeChildren(prev, path, []));
        }
      }
    },
    [fetchDirectory],
  );

  // Mirrors the reveal below: the parent echoes a reported selection back
  // as `initialPath`, which must not trigger a second reveal of the same file.
  const revealedPathRef = useRef<string | null>(null);

  const handleFileClick = useCallback(
    (path: string) => {
      if (onOpenFile) {
        onOpenFile(path);
        return;
      }
      setSelectedPath(path);
      setMobileShowPreview(true);
      fetchFileContent(path);
      revealedPathRef.current = path;
      onSelectFile?.(path);
    },
    [fetchFileContent, onSelectFile, onOpenFile],
  );

  // Spec 078 D15: reveal `initialPath` once the root has loaded. Each ancestor
  // is fetched and expanded in order (cheap listings; no dependence on which
  // nodes happen to be loaded already), then the file is selected. Runs once
  // per path value; the component unmounts on a tab switch, so re-opening the
  // same path from the panel later reveals it again.
  useEffect(() => {
    if (!initialPath || rootLoading) return;
    if (revealedPathRef.current === initialPath) return;
    revealedPathRef.current = initialPath;
    let cancelled = false;
    (async () => {
      const segments = initialPath.split('/').filter(Boolean);
      let prefix = '';
      for (const seg of segments.slice(0, -1)) {
        prefix = prefix ? `${prefix}/${seg}` : seg;
        const dir = prefix;
        let children: TreeNode[] = [];
        try {
          const entries = await fetchDirectory(dir);
          children = entries.map((entry) => toTreeNode(entry, dir));
        } catch {
          // Leave the directory empty; the selection below still proceeds.
        }
        if (cancelled) return;
        setRootNodes((prev) =>
          setNodeChildren(updateNode(prev, dir, { expanded: true, loading: false }), dir, children),
        );
      }
      if (cancelled) return;
      setSelectedPath(initialPath);
      setMobileShowPreview(true);
      fetchFileContent(initialPath);
    })();
    return () => { cancelled = true; };
  }, [initialPath, rootLoading, fetchDirectory, fetchFileContent]);

  const handleBack = useCallback(() => {
    setMobileShowPreview(false);
  }, []);

  const handleUploadClick = useCallback(() => {
    clearUploadError();
    fileInputRef.current?.click();
  }, [clearUploadError]);

  const handleFileSelected = useCallback(
    async (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (!file) return;
      // Reset input so the same file can be selected again
      e.target.value = '';
      if (await upload(file)) refreshRoot();
    },
    [upload, refreshRoot],
  );

  return (
    <div className="flex h-full overflow-hidden min-h-0">
      {/* File Tree - left panel on desktop, full screen on mobile when no preview */}
      <div
        className={onOpenFile ? 'w-full flex flex-col min-h-0' : `
          w-full md:w-[260px] md:min-w-[260px]
          md:bg-card flex flex-col min-h-0
          ${mobileShowPreview ? 'hidden md:flex' : 'flex'}
        `}
      >
        <div className="flex-1 overflow-y-auto p-3">
          {rootLoading ? (
            <TreeSkeleton />
          ) : rootNodes.length === 0 ? (
            <p className="text-body text-secondary px-2 py-1">{t('fileExplorer.noFiles')}</p>
          ) : (
            rootNodes.map((node) => (
              <TreeItem
                key={node.path}
                node={node}
                depth={0}
                selectedPath={selectedPath}
                onToggle={toggleDirectory}
                onFileClick={handleFileClick}
                onReveal={canReveal ? handleReveal : undefined}
              />
            ))
          )}
        </div>

        {canUpload && uploadError && (
          <div className="mx-3 mb-3 px-3 py-2 bg-error/10 border border-error/30 rounded-md">
            <p className="text-caption text-error">{uploadError}</p>
          </div>
        )}
        {actionFailed && (
          <div role="status" className="mx-3 mb-3 px-3 py-2 bg-error/10 border border-error/30 rounded-md">
            <p className="text-caption text-error">{t(actionFailed)}</p>
          </div>
        )}

        {canUpload && (
          <input
            ref={fileInputRef}
            type="file"
            className="hidden"
            onChange={handleFileSelected}
          />
        )}

        {/* Fixed footer: Upload (relay only) + "Open project folder" (local only) */}
        {(canUpload || canReveal) && (
          <div className="shrink-0 px-3 pb-3 max-md:pb-[max(12px,env(safe-area-inset-bottom,12px))] flex items-center justify-end gap-2">
            {canUpload && (
              <button
                onClick={handleUploadClick}
                disabled={uploading}
                className="
                  flex items-center justify-center gap-1.5
                  bg-accent text-white rounded-full md:rounded-lg
                  w-10 h-10 md:w-auto md:h-auto md:px-3 md:py-2 md:flex-1
                  text-body font-medium
                  hover:bg-accent/90 transition-all duration-150
                  disabled:opacity-50 disabled:cursor-not-allowed
                  shadow-lg md:shadow-none
                "
              >
                {uploading ? (
                  <span className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
                ) : (
                  <Plus size={18} />
                )}
                <span className="hidden md:inline">{uploading ? t('fileExplorer.uploading') : t('fileExplorer.uploadFile')}</span>
              </button>
            )}
            {canReveal && (
              <button
                type="button"
                onClick={() => void handleReveal('')}
                aria-label={t('fileExplorer.openProjectFolder')}
                data-tip={t('fileExplorer.openProjectFolder')}
                className="
                  flex items-center justify-center shrink-0
                  w-10 h-10 md:w-9 md:h-9 rounded-full md:rounded-lg
                  border border-border bg-background text-secondary
                  hover:text-primary hover:bg-card-hover transition-colors duration-150
                  shadow-lg md:shadow-none
                "
              >
                <FolderOpen size={16} aria-hidden />
              </button>
            )}
          </div>
        )}
      </div>

      {/* File Preview - right panel on desktop, full screen on mobile when viewing */}
      {!onOpenFile && (
      <div
        className={`
          flex-1 overflow-y-auto min-w-0
          ${mobileShowPreview ? 'block' : 'hidden md:block'}
        `}
      >
        {mobileShowPreview && (
          <button
            onClick={handleBack}
            className="md:hidden flex items-center gap-1.5 px-4 py-3 text-body text-secondary hover:text-primary transition-colors border-b border-border w-full"
          >
            <ArrowLeft size={16} />
            {t('fileExplorer.backToFiles')}
          </button>
        )}
        <FilePreview
          fileContent={fileContent}
          loading={contentLoading}
          selectedPath={selectedPath}
          onSave={saveFileContent}
          history={historyOpts}
          onReveal={canReveal ? (path) => void handleReveal(path) : undefined}
          onOpenInBrowser={canReveal ? (path) => void handleOpenInBrowser(path) : undefined}
        />
      </div>
      )}
    </div>
  );
}

interface TreeItemProps {
  node: TreeNode;
  depth: number;
  selectedPath: string | null;
  onToggle: (path: string) => void;
  onFileClick: (path: string) => void;
  /** Spec 093 — reveal the row in Finder / File Explorer; absent = no action. */
  onReveal?: (path: string) => void;
}

function TreeItem({ node, depth, selectedPath, onToggle, onFileClick, onReveal }: TreeItemProps) {
  const t = useT();
  const isDirectory = node.entry.type === 'directory';
  const isSelected = node.path === selectedPath;

  const handleClick = () => {
    if (isDirectory) {
      onToggle(node.path);
    } else {
      onFileClick(node.path);
    }
  };

  // A div with role="button", not a <button>: the row holds the reveal
  // button, and a button inside a button is invalid (SessionListItem pattern).
  return (
    <>
      <div
        role="button"
        tabIndex={0}
        aria-label={node.entry.name}
        aria-expanded={isDirectory ? node.expanded : undefined}
        onClick={handleClick}
        onKeyDown={(e) => {
          if (e.target !== e.currentTarget) return;
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            handleClick();
          }
        }}
        className={`
          group relative flex items-center gap-1.5 w-full text-left py-1 px-2 rounded-md
          text-body cursor-pointer select-none transition-colors duration-150
          ${isSelected ? 'bg-sheet-selected text-selected-text' : 'text-primary hover:bg-card-hover'}
        `}
        style={{ paddingLeft: `${depth * 16 + 8}px` }}
      >
        {isDirectory ? (
          <>
            {node.loading ? (
              <span className="w-4 h-4 shrink-0 flex items-center justify-center">
                <span className="w-3 h-3 border border-secondary border-t-transparent rounded-full animate-spin" />
              </span>
            ) : node.expanded ? (
              <ChevronDown size={16} className="shrink-0 text-secondary" />
            ) : (
              <ChevronRight size={16} className="shrink-0 text-secondary" />
            )}
            <Folder size={16} className="shrink-0 text-secondary" />
          </>
        ) : (
          <>
            <span className="w-4 shrink-0" />
            <File size={16} className="shrink-0 text-secondary" />
          </>
        )}
        <span className="truncate">{node.entry.name}</span>
        {onReveal && (
          // Absolutely positioned, so showing it on hover never reflows the row.
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onReveal(node.path);
            }}
            aria-label={t(revealLabelKey())}
            data-tip={t(revealLabelKey())}
            className="
              absolute right-1 top-1/2 -translate-y-1/2
              flex items-center justify-center w-6 h-6 rounded
              bg-card-hover text-secondary hover:text-primary
              opacity-0 group-hover:opacity-100 focus-visible:opacity-100
              transition-opacity duration-150
            "
          >
            <SquareArrowOutUpRight size={14} aria-hidden />
          </button>
        )}
      </div>

      {isDirectory && node.expanded && node.children && (
        <div className="transition-all duration-150">
          {node.children.map((child) => (
            <TreeItem
              key={child.path}
              node={child}
              depth={depth + 1}
              selectedPath={selectedPath}
              onToggle={onToggle}
              onFileClick={onFileClick}
              onReveal={onReveal}
            />
          ))}
          {node.children.length === 0 && !node.loading && (
            <p
              className="text-caption text-secondary py-1"
              style={{ paddingLeft: `${(depth + 1) * 16 + 8}px` }}
            >
              {t('fileExplorer.emptyDir')}
            </p>
          )}
        </div>
      )}
    </>
  );
}

const SKELETON_WIDTHS = [100, 72, 120, 88, 64, 108, 80, 96];

function TreeSkeleton() {
  return (
    <div className="space-y-1 px-2">
      {SKELETON_WIDTHS.map((w, i) => (
        <div key={i} className="flex items-center gap-2 py-1">
          <div className="w-4 h-4 bg-sidebar rounded animate-pulse" />
          <div
            className="h-4 bg-sidebar rounded animate-pulse"
            style={{ width: `${w}px` }}
          />
        </div>
      ))}
    </div>
  );
}

function toTreeNode(entry: FileEntry, parentPath: string): TreeNode {
  const path = parentPath ? `${parentPath}/${entry.name}` : entry.name;
  return {
    entry,
    path,
    children: null,
    expanded: false,
    loading: false,
  };
}

function sortEntries(entries: FileEntry[]): FileEntry[] {
  return [...entries].sort((a, b) => {
    // Pin agent_output directory to top
    if (a.name === 'agent_output' && a.type === 'directory') return -1;
    if (b.name === 'agent_output' && b.type === 'directory') return 1;
    if (a.type !== b.type) return a.type === 'directory' ? -1 : 1;
    return a.name.localeCompare(b.name);
  });
}

function findNode(nodes: TreeNode[], path: string): TreeNode | null {
  for (const node of nodes) {
    if (node.path === path) return node;
    if (node.children) {
      const found = findNode(node.children, path);
      if (found) return found;
    }
  }
  return null;
}

function updateNode(
  nodes: TreeNode[],
  path: string,
  updates: Partial<TreeNode>,
): TreeNode[] {
  return nodes.map((node) => {
    if (node.path === path) {
      return { ...node, ...updates };
    }
    if (node.children) {
      return { ...node, children: updateNode(node.children, path, updates) };
    }
    return node;
  });
}

function setNodeChildren(
  nodes: TreeNode[],
  path: string,
  children: TreeNode[],
): TreeNode[] {
  return nodes.map((node) => {
    if (node.path === path) {
      return { ...node, children, loading: false };
    }
    if (node.children) {
      return { ...node, children: setNodeChildren(node.children, path, children) };
    }
    return node;
  });
}
