// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 225 phase 4 — the reader: one document over the whole main area, with
 * the session that made it a click away.
 *
 * The document is the app's own preview (FilePreview in its panel-header
 * form, as the project page's ContextFileView uses it), so every format the
 * app previews reads here the same way and a format it cannot (decks, Apple
 * formats) shows its download card. Its header row carries, in the
 * prototype's order: Back (with the page's name), the file's type and name,
 * the preview's own actions, "1 / 6" with previous / next within the session
 * (← → too), and the session chip.
 *
 * The session chip opens the session's conversation beside the document:
 * the Workbench's reading pane (WorkbenchPane: the real ChatView, its reply
 * box, live), unchanged. Closed every time the reader opens. Under 980px the
 * pane docks under the document instead: a slim bar with the session's name
 * that opens the conversation's tail and its reply box. On a phone the chip
 * opens the pane's bottom sheet.
 *
 * Back or Esc leaves; the page under it was never unmounted.
 */

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, ChevronUp, MessageSquare } from 'lucide-react';
import type { AgentRunStatus, FileContent, Project } from '../../types';
import { useT } from '../../i18n/useT';
import { useFiles } from '../../hooks/useFiles';
import { fetchPathWithFallback } from '../../utils/openPathWithFallback';
import { OpenPathContext } from '../filePreviewContext';
import FilePreview from '../FilePreview';
import WorkbenchPane from '../workbench/WorkbenchPane';
import AgentGlyph from '../welcome/AgentGlyph';
import { TypeIcon } from './Thumb';
import { fetchSessionItems, kindOfPath, type ArtifactItem, type ArtifactSession } from './artifactsModel';

export interface ArtifactReaderProps {
  session: ArtifactSession;
  startPath: string;
  backLabel: string;
  projects: Project[];
  agents: Array<{ slug: string; name: string }>;
  phone: boolean;
  sessionStatuses?: Record<string, Record<string, AgentRunStatus>>;
  sessionTicks?: Record<string, Record<string, number>>;
  onBack: () => void;
  onOpenSession: (projectId: string, sessionId: string) => void;
}

const NARROW = 980;

function typing(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el || !el.tagName) return false;
  return el.isContentEditable || el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT';
}

export default function ArtifactReader({
  session, startPath, backLabel, projects, agents, phone, sessionStatuses, sessionTicks, onBack, onOpenSession,
}: ArtifactReaderProps) {
  const t = useT();
  const projectId = session.project_id;
  const { getFileContent, resolvePath, saveFileContent } = useFiles();

  // The session's documents, newest first: what the page had, then all.
  const [items, setItems] = useState<ArtifactItem[]>(session.items);
  useEffect(() => {
    if (session.total <= session.items.length) return;
    const flag = { cancelled: false };
    void fetchSessionItems(projectId, session.session_id, flag).then(({ items: all }) => {
      if (!flag.cancelled && all.length) setItems(all);
    }, () => {});
    return () => { flag.cancelled = true; };
  }, [projectId, session.session_id, session.total, session.items.length]);

  const [path, setPath] = useState(startPath);
  const pos = items.findIndex((i) => i.path === path);
  const current: ArtifactItem | undefined = pos >= 0 ? items[pos] : undefined;
  const go = useCallback((delta: number) => {
    const i = items.findIndex((x) => x.path === path);
    const next = i >= 0 ? items[i + delta] : undefined;
    if (next) setPath(next.path);
  }, [items, path]);

  // The document.
  const [shown, setShown] = useState<{ for: string; path: string; content: FileContent | null } | null>(null);
  const [tick, setTick] = useState(0);
  useEffect(() => {
    let live = true;
    void fetchPathWithFallback(
      (p) => getFileContent(projectId, p),
      (p) => resolvePath(projectId, p),
      path,
    ).then((outcome) => {
      if (!live) return;
      setShown(outcome.status === 'ok'
        ? { for: path, path: outcome.path, content: outcome.content }
        : { for: path, path, content: null });
    });
    return () => { live = false; };
  }, [projectId, path, tick, getFileContent, resolvePath]);
  const doc = shown?.for === path ? shown : null;

  // A relative link inside the document opens the file it names, here.
  const openPath = useCallback((p: string) => setPath(p), []);

  // The conversation: closed every time the reader opens.
  const [chatOpen, setChatOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const [narrow, setNarrow] = useState(false);
  useLayoutEffect(() => {
    const el = rootRef.current;
    if (!el) return;
    const fit = () => setNarrow(el.clientWidth > 0 && el.clientWidth < NARROW);
    fit();
    if (typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(fit);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // ← → within the session; Esc leaves (not while typing, nor when a
  // control under it already took the key).
  const chatRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
      if (typing(e.target)) return;
      const inChat = chatRef.current && e.target instanceof Node && chatRef.current.contains(e.target);
      if (e.key === 'ArrowLeft') { e.preventDefault(); go(-1); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); go(1); }
      else if (e.key === 'Escape' && !inChat) { e.preventDefault(); onBack(); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [go, onBack]);

  const project = useMemo(() => projects.find((p) => p.project_id === projectId), [projects, projectId]);
  const canChat = session.listed && !!project;
  const sessionName = session.name || t('sessionHeading.new');
  const agentStatus: AgentRunStatus = sessionStatuses?.[projectId]?.[session.session_id] ?? 'idle';
  const statusTick = sessionTicks?.[projectId]?.[session.session_id];
  const name = current?.name ?? path.slice(path.lastIndexOf('/') + 1);
  const kind = current?.kind ?? kindOfPath(path);

  const header = (
    <>
      <button type="button" className="ard-back" onClick={onBack} data-testid="rd-back">
        <ChevronLeft size={16} strokeWidth={2.2} aria-hidden="true" />
        <span>{backLabel}</span>
      </button>
      <span className="ard-title">
        <span className="af-type"><TypeIcon kind={kind} size={15} /></span>
        <span className="ard-name" title={path} data-testid="rd-name">{name}</span>
      </span>
      {items.length > 1 && pos >= 0 && (
        <span className="ard-nav">
          <button type="button" className="ard-ab" onClick={() => go(-1)} disabled={pos === 0}
            aria-label={t('artifacts.prev')} title={`${t('artifacts.prev')} ←`} data-testid="rd-prev">
            <ChevronLeft size={16} strokeWidth={2} aria-hidden="true" />
          </button>
          <span className="ard-pos" data-testid="rd-pos">{pos + 1} / {items.length}</span>
          <button type="button" className="ard-ab" onClick={() => go(1)} disabled={pos === items.length - 1}
            aria-label={t('artifacts.next')} title={`${t('artifacts.next')} →`} data-testid="rd-next">
            <ChevronRight size={16} strokeWidth={2} aria-hidden="true" />
          </button>
        </span>
      )}
      {canChat && !chatOpen && !narrow && (
        <button type="button" className="ard-sess" onClick={() => setChatOpen(true)}
          aria-label={`${t('artifacts.showChat')}: ${sessionName}`} title={t('artifacts.showChat')} data-testid="chat-open">
          <AgentGlyph slug={session.agent ?? 'orbital'} size={16} />
          <span className="nm">{sessionName}</span>
          <span className="ci" aria-hidden="true"><MessageSquare size={13} strokeWidth={1.9} /></span>
        </button>
      )}
    </>
  );

  const pane = canChat && chatOpen && project ? (
    <div ref={chatRef} className="ard-chat" data-testid="reader-chat">
      <WorkbenchPane
        project={project}
        sessionId={session.session_id}
        title={sessionName}
        dot="new"
        agentStatus={agentStatus}
        statusTick={statusTick}
        agents={agents}
        phone={phone}
        onClose={() => setChatOpen(false)}
        onOpenSession={(sid) => onOpenSession(projectId, sid)}
        onUserSend={() => {}}
      />
    </div>
  ) : null;

  return (
    <div
      ref={rootRef}
      className={`ard${narrow ? ' is-narrow' : ''}${chatOpen ? ' chat-on' : ' chat-off'}`}
      data-testid="reader"
      data-kind={kind}
    >
      <div className="ard-main">
        <div className="ard-doc" data-testid="rd-doc">
          <OpenPathContext.Provider value={openPath}>
            <FilePreview
              key={path}
              fileContent={doc?.content ?? null}
              loading={doc === null}
              selectedPath={doc?.path ?? path}
              onSave={(p, c) => saveFileContent(projectId, p, c)}
              history={{ projectId, onChanged: () => setTick((n) => n + 1) }}
              panelHeader={{ onBack, backLabel }}
              headerExtras={header}
            />
          </OpenPathContext.Provider>
        </div>
        {narrow && canChat && !chatOpen && (
          <button type="button" className="ard-dockbar" onClick={() => setChatOpen(true)}
            aria-label={`${t('artifacts.showChat')}: ${sessionName}`} data-testid="chat-dock">
            <AgentGlyph slug={session.agent ?? 'orbital'} size={16} />
            <span className="nm">{sessionName}</span>
            <span className="ci" aria-hidden="true"><MessageSquare size={13} strokeWidth={1.9} /></span>
            <span className="cv" aria-hidden="true"><ChevronUp size={15} strokeWidth={2} /></span>
          </button>
        )}
        {narrow && pane}
      </div>
      {!narrow && pane}
    </div>
  );
}
