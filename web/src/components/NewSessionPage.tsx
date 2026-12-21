// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The New session page — the app's default landing (2026-12-17: starting a
 * session split from the Workbench, which now lists only what arrived
 * without the user; see WorkbenchPage). It is the page the Workbench was
 * (spec 154), kept: the greeting, the composer, the summary line, the cards
 * and 最近. What changed:
 *
 *  - the composer's project chip starts on the project the user was looking
 *    at when they pressed the compose icon or ⌘N (`newIn`), else empty (no
 *    project); a send opens the session it made, where it landed (with no
 *    project: the hidden scratch project's session). Nothing is created
 *    until the send;
 *  - spec 225: the cards waiting on the user (an ask, a permission, a
 *    question) are on the To-do page; running, unread and failed cards stay;
 *  - the cards and 最近 hold the user's own sessions only (ownModel): a task
 *    source's task or an automation run is on the Workbench instead;
 *  - no 任务来源 button (the Workbench's 添加来源 opens the same panel), and no
 *    pending card while a send is out (the composer shows it, then the page
 *    opens the session).
 *
 * Below, spec 154's notes as they were: the list holds exactly two kinds of task,
 * 等你 / Waiting on you and 进行中 / Running, with no headers and one muted
 * summary line. They are ONE list by recency (2026-11-05): a task just sent
 * is the first card, the dot tells the state (see feedModel).
 *
 * Every row comes from the App-level feed store (`useWorkbenchFeed`); the
 * page itself holds no copy.
 *
 * Batch 1123: one headline above the composer for everyone (今天做什么？),
 * keyless too, and the composer has no placeholder. Under the live list sits
 * 最近 / Recent (recentModel): the latest sessions across projects that are
 * not live, flat rows that open the session. A row is in one place only. With
 * no project of their own and no history, 最近 is absent and the three example
 * prompts show under the composer instead (a click fills it, never sends).
 *
 * Layout (2026-11-05): on desktop the headline sits above the composer and
 * the composer's top edge lands at the golden section of the first
 * screen (38.2% down); the summary line and the cards follow straight under
 * it and the whole column scrolls as one, so the newest card waiting on the
 * user is the first thing under the input. The phone keeps the composer
 * under its header (a low composer would jump with the keyboard).
 *
 * Card actions (§5.8, amended 2026-11-04):
 *  - the title opens the session (viewing it checks its reply on every
 *    device); a session-less ask keeps the old doorway (mint + ask quoted);
 *  - a click on the card body selects it and opens its session in the
 *    reading pane (WorkbenchPane: a right docked panel, a bottom sheet on a
 *    phone); a second click, or ×, closes it. Nothing selected, the page is
 *    unchanged;
 *  - ✓ closes an ask by:user and/or checks the reply; the session itself is
 *    untouched;
 *  - a reply (from the card's field or the pane) goes into that session
 *    exactly as the chat sends it (an ask's answer closes it by:user); the
 *    card moves to 进行中 at once and comes back to 等你 as finished and
 *    unchecked when the agent's turn ends.
 *
 * Spec 180: a card's project name opens the composer's project picker. While
 * 自动 picks, a project there sends to it and ✕ takes the text back; on a
 * card with a session, another project moves the session (the card keeps its
 * place; the reading pane stays on it). Opening a card Orbital routed — its
 * title or its body — clears the ✦ before the name.
 *
 * Removed with spec 154 (their routes stay for cached phone SPAs): the page
 * header and project filter, the Today strip, Recently closed, the migrate
 * button and the per-project lens.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { CSSProperties, Dispatch, SetStateAction } from 'react';
import type { AgentRunStatus, Project } from '../types';
import type { Route } from '../route';
import { api } from '../config';
import { useT } from '../i18n/useT';
import { useAgent } from '../hooks/useAgent';
import { markChecked, useCheckedMarks, useUnreadFlags } from '../hooks/useSeenReplies';
import {
  activityText, clearRoutedMark, hideClosedAsk, holdCard, moveSession, refreshFeed,
  settleReply, useWorkbenchFeed,
} from '../hooks/useWorkbenchFeed';
import { projectDisplayName } from '../utils/projectDisplayName';
import { formatAskAnswer } from '../utils/askAnswer';
import { buildFeedGroups, type FeedItem } from './workbench/feedModel';
import { classifySessionName } from '../lib/sessionLabel';
import {
  choosePending, holdPending, recoverDraft, sendWorkbenchTask, unsendPending,
  type AgentBlocked, type SendChoice, type SendDeps,
} from './workbench/sendTask';
import TaskCard from './workbench/TaskCard';
import WorkbenchComposer from './workbench/WorkbenchComposer';
import WorkbenchPane from './workbench/WorkbenchPane';
import { ownFeed } from './workbench/ownModel';
import type { StringKey } from '../i18n/strings';
import { useAgentAvailability } from '../hooks/useAgentAvailability';
import { formatRelativeTime } from '../utils/relativeTime';
import { buildRecent } from './workbench/recentModel';
import AgentGlyph from './welcome/AgentGlyph';
import AgentErrorNotice from './AgentErrorNotice';
import { chatReadingWidth } from '../utils/readingWidth';
import './workbench/workbench.css';

/** The example prompts a page with nothing yet offers (the chat's own three). */
const EXAMPLES: StringKey[] = ['chat.empty.example.explore', 'chat.empty.example.plan', 'chat.empty.example.automate'];

/** Without a key, these agents can answer the one-off routing question. */
const ROUTER_AGENTS = ['claude-code', 'codex'];

export interface NewSessionPageProps {
  setRoute: Dispatch<SetStateAction<Route>>;
  projects: Project[];
  /** The project the compose icon / ⌘N was pressed in: the chip starts there. */
  newIn?: string;
  /** A new value focuses the composer (the compose icon pressed again). */
  focusNonce?: number;
  /** Installed workers (App-level availability), built-in excluded. */
  agents: Array<{ slug: string; name: string; beta?: boolean }>;
  phone?: boolean;
  /** Orbital's own model line in the agent picker. */
  managerModel?: string;
  /** Per project: the manager's run status and its tick. */
  agentStatuses?: Record<string, AgentRunStatus>;
  statusTicks?: Record<string, number>;
  /** Spec 155: per project, per session — the pane's chat shows its own
   *  session's status (sessions run in parallel). */
  sessionStatuses?: Record<string, Record<string, AgentRunStatus>>;
  sessionTicks?: Record<string, Record<string, number>>;
}

function newNonce(): string {
  const c = globalThis.crypto as Crypto | undefined;
  return c && typeof c.randomUUID === 'function'
    ? c.randomUUID()
    : `wb-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export default function NewSessionPage({
  setRoute, projects, newIn, focusNonce = 0, agents, phone = false, managerModel,
  agentStatuses = {}, statusTicks = {}, sessionStatuses, sessionTicks,
}: NewSessionPageProps) {
  const t = useT();
  const allFeed = useWorkbenchFeed();
  // The user's own sessions only (2026-12-17).
  const feed = useMemo(() => ownFeed(allFeed), [allFeed]);
  // A send that finishes after the user left this page opens nothing.
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => { mountedRef.current = false; };
  }, []);
  const availability = useAgentAvailability();
  const [prefill, setPrefill] = useState<{ text: string; n: number } | null>(null);
  const marks = useCheckedMarks();
  const unreadFlags = useUnreadFlags();
  const { newSession, injectMessage } = useAgent();
  const [openError, setOpenError] = useState<string | null>(null);
  // Batch 1123: the send was refused because the project's agent is signed out.
  const [signedOut, setSignedOut] = useState<AgentBlocked | null>(null);

  // A draft the last page load left unsent comes back into the composer.
  useEffect(() => {
    void recoverDraft();
  }, []);

  const groups = useMemo(
    () => buildFeedGroups(feed, marks, Date.now(), unreadFlags),
    [feed, marks, unreadFlags],
  );
  // No pending card while a send is out: the composer shows it, then the
  // page opens the session. Spec 225: what waits on the user (an ask, a
  // permission, a question: the "?" cards) is on the To-do page instead;
  // running, unread and failed cards stay here.
  const items = useMemo(() => groups.items.filter((i) => !i.pending && i.dot !== 'need'), [groups]);
  // Spec 180: a card is keyed by its session (ids are unique across
  // projects and survive a move), so a moved card stays mounted and swaps its
  // name in place. A session drawn twice (an interrupted move) falls back to
  // the (project, session) key.
  const cardKeys = useMemo(() => {
    const out = new Map<string, string>();
    const used = new Set<string>();
    for (const item of items) {
      const sid = item.row?.session_id;
      const k = sid && !used.has(`s:${sid}`) ? `s:${sid}` : item.key;
      used.add(k);
      out.set(item.key, k);
    }
    return out;
  }, [items]);

  // The reading pane: the selected card, by its card key (its session, so a
  // move keeps the pane on it). A card that leaves the list (✓, checked
  // elsewhere) closes it.
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const cardKeyOf = useCallback((item: FeedItem) => cardKeys.get(item.key) ?? item.key, [cardKeys]);
  const selected = selectedKey ? items.find((i) => cardKeyOf(i) === selectedKey) ?? null : null;
  useEffect(() => {
    if (selectedKey && feed.loaded && !selected) setSelectedKey(null);
  }, [selectedKey, selected, feed.loaded]);
  // Spec 180: opening a card (its title or its body) folds its ✦ away.
  const clearMark = useCallback((item: FeedItem) => {
    if (!item.marked) return;
    const pid = item.row?.project_id ?? item.pending?.project_id;
    const sid = item.row?.session_id ?? item.pending?.session_id;
    if (pid && sid) clearRoutedMark(pid, sid);
  }, []);
  const handleSelect = useCallback((item: FeedItem) => {
    const k = cardKeyOf(item);
    if (k !== selectedKey) clearMark(item);
    setSelectedKey((cur) => (cur === k ? null : k));
  }, [clearMark, selectedKey, cardKeyOf]);

  // Sidebar order, minus projects excluded from the Workbench.
  const pickable = useMemo(
    () => projects.filter((p) => !p.workbench_exclude_global),
    [projects],
  );
  // The chip offers the projects; the scratch project is its 无项目.
  const chipProjects = useMemo(() => pickable.filter((p) => !p.is_scratch), [pickable]);
  const scratch = useMemo(() => projects.find((p) => p.is_scratch) ?? null, [projects]);
  const projectName = useCallback(
    (pid: string | null) => {
      if (!pid) return null;
      const p = projects.find((x) => x.project_id === pid);
      if (p?.is_scratch) return t('newSession.noProject');
      return p ? projectDisplayName(p, t) : null;
    },
    [projects, t],
  );
  const agentName = useCallback(
    (slug: string) => agents.find((a) => a.slug === slug)?.name ?? slug,
    [agents],
  );

  // No API key (2026-11-05): Quick Tasks' manager is not ready, so 自动 has
  // nothing to route with. Read from the loaded project rows, so adding a key
  // takes effect when the list refreshes.
  const keyless = projects.find((p) => p.is_scratch)?.manager_ready === false;
  // Batch 1123: keyless, a signed-in Claude Code or Codex routes 自动.
  const autoRoutes = !keyless || ROUTER_AGENTS.some((slug) => availability[slug]?.ready === true);

  // 最近: recent sessions that are not live, by the projects' display names.
  const recent = useMemo(
    () => buildRecent(
      feed, groups,
      projects.map((p) => ({ project_id: p.project_id, name: projectDisplayName(p, t) })),
    ),
    [feed, groups, projects, t],
  );
  const showExamples = feed.loaded && recent.length === 0 && items.length === 0
    && !projects.some((p) => !p.is_scratch);

  const handleSend = useCallback(
    async (
      choice: SendChoice,
      uploadAll: NonNullable<SendDeps['uploadAll']>,
      hooks: { onRouted: (projectId: string) => void },
    ) => {
      setOpenError(null);
      setSignedOut(null);
      const outcome = await sendWorkbenchTask(choice, {
        newSession, injectMessage, uploadAll, onRouted: hooks.onRouted,
      });
      // No project found: the composer shows its own line and the picker.
      if (!outcome.ok) {
        if (outcome.unrouted) return 'unrouted' as const;
        // ✕ while picking: the text is back, nothing to report.
        if (outcome.unsent) return false;
        if (outcome.signedOut) {
          setSignedOut(outcome.signedOut);
          return false;
        }
        setOpenError(t('workbench.error.open'));
        return false;
      }
      // The session it made opens, where it landed (2026-12-17).
      if (mountedRef.current) {
        setRoute({ name: 'project', projectId: outcome.projectId, sessionId: outcome.sessionId });
      }
      return true;
    },
    [newSession, injectMessage, t, setRoute],
  );

  // A session-less ask: mint a session and open it with the ask quoted (the
  // pre-154 doorway), so what the user sends answers it.
  async function openAskDoorway(projectId: string, ask: { id: string; text: string }) {
    setOpenError(null);
    try {
      const minted = await newSession(projectId);
      if (!minted?.session_id) {
        setOpenError(t('workbench.error.open'));
        return;
      }
      setRoute({ name: 'project', projectId, sessionId: minted.session_id, askReply: ask });
    } catch {
      setOpenError(t('workbench.error.open'));
    }
  }

  function handleOpen(item: FeedItem) {
    clearMark(item);
    if (item.pending) {
      const { project_id: pid, session_id: sid } = item.pending;
      if (pid) setRoute({ name: 'project', projectId: pid, sessionId: sid ?? undefined });
      return;
    }
    const row = item.row;
    if (!row) return;
    if (!row.session_id) {
      if (row.ask) void openAskDoorway(row.project_id, { id: row.ask.id, text: row.ask.text });
      return;
    }
    setRoute({ name: 'project', projectId: row.project_id, sessionId: row.session_id });
  }

  function handleConfirm(item: FeedItem) {
    const row = item.row;
    if (!row) return;
    if (row.ask) {
      hideClosedAsk(row.project_id, row.ask.id);
      api(`/api/v2/workbench/${encodeURIComponent(row.project_id)}/entries/${encodeURIComponent(row.ask.id)}/exit`, {
        method: 'POST',
        body: JSON.stringify({ kind: 'fulfilled' }),
      }).catch(() => void refreshFeed());
    }
    const key = row.session_uuid ?? row.session_id;
    // A card marked unread (#207) is unmarked by ✓ too, reply or not.
    if (key && (row.last_reply_at || row.marked_unread)) {
      void markChecked(row.project_id, key, row.last_reply_at ?? null, !!row.marked_unread);
    }
  }

  // Spec 180 §5.2 / §5.5: a project picked on a card. While 自动 picks it is
  // the send's project; on a card with a session it moves the session.
  async function handlePickProject(item: FeedItem, projectId: string) {
    if (item.pending) {
      if (item.pending.routing) choosePending(item.pending.nonce, projectId);
      return;
    }
    const row = item.row;
    if (!row?.session_id || row.project_id === projectId) return;
    setOpenError(null);
    try {
      // The card (and the reading pane, keyed the same way) stays on it.
      await moveSession(row.project_id, row.session_id, projectId);
    } catch {
      setOpenError(t('workbench.error.open'));
    }
  }

  async function handleReply(item: FeedItem, words: string): Promise<boolean> {
    const row = item.row;
    if (!row) return false;
    setOpenError(null);
    let heldAs: string | null = null;
    try {
      let sessionId = row.session_id;
      if (!sessionId) {
        const minted = await newSession(row.project_id);
        if (!minted?.session_id) throw new Error('mint failed');
        sessionId = minted.session_id;
      }
      const ask = row.ask;
      const content = ask ? formatAskAnswer(ask.id, ask.text, words) : words;
      const target = row.agent ?? undefined;
      holdCard({ ...row, session_id: sessionId });
      heldAs = sessionId;
      const result = await injectMessage(
        row.project_id, content, target, newNonce(), undefined, sessionId, !!target,
        undefined, ask ? { id: ask.id, words } : undefined,
      );
      // Spec 160 round 4 / 169 B: a 对 the daemon recorded starts no turn,
      // so nothing else would release the hold.
      settleReply(row.project_id, sessionId, result);
      return true;
    } catch {
      setOpenError(t('workbench.error.open'));
      // Spec 169 B: a send that failed starts no turn either.
      if (heldAs) settleReply(row.project_id, heldAs, null);
      else void refreshFeed();
      return false;
    }
  }

  // The pane's subject: a real session in a known project.
  const paneRow = selected?.row && selected.row.session_id ? selected.row : null;
  const paneProject = paneRow ? projects.find((p) => p.project_id === paneRow.project_id) : undefined;
  const paneTitle = paneRow
    ? (paneRow.trigger_type ? classifySessionName(paneRow.name).displayName : null)
      ?? paneRow.name ?? t('workbench.card.untitled')
    : '';
  // The pane's composer reports a send the daemon accepted, with its
  // response (a failed send never gets here): the same step as the card's
  // reply field, so the two routes cannot drift (spec 169 B).
  const handlePaneSend = useCallback((result?: unknown) => {
    if (!paneRow) return;
    holdCard(paneRow);
    settleReply(paneRow.project_id, paneRow.session_id, result);
  }, [paneRow]);

  // Spec 225: the "N waiting on you" half went with the waiting cards.
  const runningCount = groups.running.filter((i) => !i.pending).length;
  const summary = runningCount ? t('workbench.summary.running', { n: runningCount }) : '';

  return (
    <div
      className={`wb-page relative flex-1 min-h-0 flex ${phone ? 'wb-phone' : 'sheet'}`}
      data-testid="new-session-page"
    >
      <div className="flex-1 min-w-0 min-h-0 overflow-y-auto" data-testid="workbench-scroller">
        {/* A direct child of the scroller, so its % height is of the
            scroller's (definite) height: the golden section of the screen. */}
        {!phone && <div className="wb-golden" aria-hidden="true" />}
        <div className="wb-col" style={{ '--chat-read-w': `${chatReadingWidth}px` } as CSSProperties}>
          {!phone && <h1 className="wb-greeting" data-testid="workbench-greeting">{t('workbench.headline')}</h1>}
          {openError && (
            <div
              role="alert"
              data-testid="workbench-open-error"
              className="mb-4 rounded-lg bg-warning-surface px-4 py-2 text-caption text-warning-text"
            >
              {openError}
            </div>
          )}
          {signedOut && (
            <AgentErrorNotice
              code={signedOut.code ?? 'agent_signed_out'}
              agent={signedOut.agent}
              agentName={signedOut.agentName}
              reason={signedOut.reason}
              reasonDetail={signedOut.detail}
              onOpenSettings={() => {}}
              onDismiss={() => setSignedOut(null)}
            />
          )}
          <WorkbenchComposer
            projects={chipProjects}
            scratch={scratch}
            initialProjectId={newIn ?? null}
            focusNonce={focusNonce}
            keyless={keyless}
            autoRoutes={autoRoutes}
            agents={agents}
            managerModel={managerModel}
            onSend={handleSend}
            prefill={prefill}
          />
          {showExamples && (
            <div className="wb-examples" role="group" aria-label={t('chat.empty.examples')} data-testid="workbench-examples">
              {EXAMPLES.map((key) => (
                <button
                  key={key}
                  type="button"
                  className="wb-example"
                  onClick={() => setPrefill((prev) => ({ text: t(key), n: (prev?.n ?? 0) + 1 }))}
                >
                  {t(key)}
                </button>
              ))}
            </div>
          )}
          {/* The head of the task list: the summary line. */}
          <div className="wb-bar" data-testid="workbench-bar">
            <span className="wb-summary" data-testid={summary ? 'workbench-summary' : undefined}>{summary}</span>
          </div>
          {items.length > 0 && (
            <>
              <div className="wb-cards" data-testid="workbench-cards">
                {items.map((item) => (
                  <TaskCard
                    key={cardKeyOf(item)}
                    item={item}
                    phone={phone}
                    fresh={!!item.pending}
                    projectName={projectName}
                    agentName={agentName}
                    activity={item.row ? activityText(feed, item.row.project_id, item.row.session_id) : null}
                    onOpen={handleOpen}
                    onConfirm={handleConfirm}
                    onReply={handleReply}
                    selected={cardKeyOf(item) === selectedKey}
                    onSelect={item.row?.session_id ? handleSelect : undefined}
                    projects={pickable}
                    onPickProject={(it, pid) => void handlePickProject(it, pid)}
                    onUnsend={(it) => { if (it.pending) unsendPending(it.pending.nonce); }}
                    onPickerOpen={(it, open) => { if (it.pending) holdPending(it.pending.nonce, open); }}
                  />
                ))}
              </div>
            </>
          )}
          {recent.length > 0 && (
            <section
              className={`wb-recent${items.length > 0 ? ' is-after' : ''}`}
              aria-labelledby="wb-recent-label"
              data-testid="workbench-recent"
            >
              <h2 id="wb-recent-label" className="wb-rlabel">{t('workbench.recent')}</h2>
              <ul className="wb-rlist">
                {recent.map((r) => (
                  <li key={r.key}>
                    <button
                      type="button"
                      className="wb-rrow"
                      data-testid={`workbench-recent-${r.sessionId}`}
                      onClick={() => setRoute({ name: 'project', projectId: r.projectId, sessionId: r.sessionId })}
                    >
                      <AgentGlyph slug={r.agent ?? 'orbital'} size={16} title={r.agent ? agentName(r.agent) : 'Orbital'} />
                      {r.projectId === scratch?.project_id ? (
                        <span className="wb-rproj none" title={t('newSession.noProject')}>{t('newSession.noProject')}</span>
                      ) : (
                        <span className="wb-rproj" title={r.projectName}>{r.projectName}</span>
                      )}
                      <span className="wb-rtitle" title={r.title ?? undefined}>{r.title || t('workbench.card.untitled')}</span>
                      <span className="wb-rtime">{formatRelativeTime(r.time, t)}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </div>
      </div>
      {paneRow && paneProject && selected && (
        <WorkbenchPane
          project={paneProject}
          sessionId={paneRow.session_id!}
          title={paneTitle}
          dot={selected.dot}
          agentStatus={sessionStatuses
            ? sessionStatuses[paneRow.project_id]?.[paneRow.session_id!] ?? 'idle'
            : agentStatuses[paneRow.project_id] ?? 'idle'}
          statusTick={sessionTicks
            ? sessionTicks[paneRow.project_id]?.[paneRow.session_id!]
            : statusTicks[paneRow.project_id]}
          agents={agents}
          phone={phone}
          onClose={() => setSelectedKey(null)}
          onOpenSession={(sid) => setRoute({ name: 'project', projectId: paneRow.project_id, sessionId: sid })}
          onUserSend={handlePaneSend}
        />
      )}
    </div>
  );
}
