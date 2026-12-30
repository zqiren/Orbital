// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 225 — the To-do page: asks agents raised, to-dos the user typed or
 * told an agent to record (all in each project's `orbital/ASKS.md`), and
 * sessions waiting on the user for a permission or a question — grouped by
 * project, no project first (todoModel).
 *
 * The main journey is clicking a to-do to reach its session. Adding is one
 * quiet line at the top (never a composer card); its project chip shows only
 * while typing and starts on 自动 (`POST /workbench/todos`, which routes the
 * way the composer's 自动 does). The ring takes a to-do off the list
 * (`done by:user` through the Workbench ✓ route): the card fades, a toast
 * offers Undo (reopen). Answering an ask takes it off too: the asks agents
 * wait on (and asks with choices) are stepped through one at a time in the
 * question card above the list (TodoQuestionCard), and its one Send
 * delivers every filled answer together. Each answer goes to the
 * conversation that asked, through the chat's own send (several asks of one
 * conversation as one message); an ask of no conversation closes in the
 * user's words (`POST /workbench/{pid}/asks/{id}/answer`). The Done fold
 * lists what was ticked or answered in the last week. A to-do with no session hands itself to an agent from its hover
 * arrow, through the composer's own send (`sendWorkbenchTask` + `todo_id`);
 * the page stays where it is.
 *
 * Look: design A of prototypes/1217-todo-artifacts (todo/todo.css). The
 * first control sits 84px from the window top, like the Workbench's first
 * block. Empty: only the add line.
 */

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { Dispatch, KeyboardEvent, SetStateAction } from 'react';
import { ChevronDown, ChevronRight, Folder, Plus } from './icons';
import type { Project } from '../types';
import type { Route } from '../route';
import { api, ApiError } from '../config';
import { useT } from '../i18n/useT';
import { useAgent } from '../hooks/useAgent';
import { useInstalledAgents } from '../hooks/useAgentAvailability';
import {
  hideTickedTodo, refreshFeed, todoKey, unhideTickedTodo, useWorkbenchFeed,
} from '../hooks/useWorkbenchFeed';
import { projectDisplayName } from '../utils/projectDisplayName';
import { sendWorkbenchTask } from './workbench/sendTask';
import ProjectPicker from './workbench/ProjectPicker';
import TodoCard from './todo/TodoCard';
import RequestRow from '../people/RequestRow';
import { usePeople } from '../people/store';
import TodoQuestionCard from './todo/TodoQuestionCard';
import { answerable, buildTodo, type TodoItem } from './todo/todoModel';
import { draftWords, type AskDraft } from '../hooks/useAskDrafts';
import { formatAskAnswers } from '../utils/askAnswer';
import './workbench/workbench.css';
import './todo/todo.css';

export interface TodoPageProps {
  setRoute: Dispatch<SetStateAction<Route>>;
  projects: Project[];
  phone?: boolean;
}

/** The add line's chip: 自动, no project, or a project. */
type ChipPick = { kind: 'auto' } | { kind: 'none' } | { kind: 'project'; id: string };

type Toast =
  | { kind: 'done'; item: TodoItem; n: number }
  | { kind: 'started'; projectId: string; sessionId: string; n: number }
  | { kind: 'sent'; n: number }
  | { kind: 'unsent'; n: number }
  | { kind: 'error'; n: number };

const TOAST_MS = 5000;
const LEAVE_MS = 300;
const ADD_MAX_PX = 140;

export default function TodoPage({ setRoute, projects, phone = false }: TodoPageProps) {
  const t = useT();
  const feed = useWorkbenchFeed();
  const installed = useInstalledAgents();
  const { newSession, injectMessage } = useAgent();

  const named = useMemo(
    () => projects.map((p) => ({
      project_id: p.project_id,
      name: p.is_scratch ? t('newSession.noProject') : projectDisplayName(p, t),
      is_scratch: !!p.is_scratch,
    })),
    [projects, t],
  );
  const { requests } = usePeople();
  const model = useMemo(() => buildTodo(feed, named, requests), [feed, named, requests]);
  const agentName = useCallback(
    (slug: string) => installed?.find((a) => a.slug === slug)?.name ?? slug,
    [installed],
  );

  // ── Toast ──
  const [toast, setToast] = useState<Toast | null>(null);
  useEffect(() => {
    if (!toast) return;
    const id = setTimeout(() => setToast(null), TOAST_MS);
    return () => clearTimeout(id);
  }, [toast]);

  // ── Tick / untick ──
  const [leaving, setLeaving] = useState<ReadonlySet<string>>(new Set());
  const leaveTimers = useRef(new Map<string, ReturnType<typeof setTimeout>>());
  useEffect(() => {
    const timers = leaveTimers.current;
    return () => {
      for (const id of timers.values()) clearTimeout(id);
    };
  }, []);
  const dropLeaving = useCallback((key: string) => setLeaving((cur) => {
    if (!cur.has(key)) return cur;
    const next = new Set(cur);
    next.delete(key);
    return next;
  }), []);

  const reopen = useCallback((item: TodoItem) => {
    if (!item.askId) return;
    unhideTickedTodo(item.projectId, item.askId);
    api(`/api/v2/workbench/${encodeURIComponent(item.projectId)}/asks/${encodeURIComponent(item.askId)}/reopen`, {
      method: 'POST',
    }).catch(() => {}).finally(() => void refreshFeed());
  }, []);

  const handleTick = useCallback((item: TodoItem) => {
    if (!item.askId) return;
    const { projectId, askId, key } = item;
    setLeaving((cur) => new Set(cur).add(key));
    leaveTimers.current.set(key, setTimeout(() => {
      leaveTimers.current.delete(key);
      hideTickedTodo(projectId, askId);
      dropLeaving(key);
    }, LEAVE_MS));
    setToast({ kind: 'done', item, n: Date.now() });
    api(`/api/v2/workbench/${encodeURIComponent(projectId)}/entries/${encodeURIComponent(askId)}/exit`, {
      method: 'POST',
      body: JSON.stringify({ kind: 'fulfilled' }),
    }).then(() => void refreshFeed(), () => {
      // The write failed: the to-do comes back.
      const id = leaveTimers.current.get(key);
      if (id) clearTimeout(id);
      leaveTimers.current.delete(key);
      dropLeaving(key);
      unhideTickedTodo(projectId, askId);
      setToast({ kind: 'error', n: Date.now() });
      void refreshFeed();
    });
  }, [dropLeaving]);

  const handleUndo = useCallback((item: TodoItem) => {
    const id = leaveTimers.current.get(item.key);
    if (id) clearTimeout(id);
    leaveTimers.current.delete(item.key);
    dropLeaving(item.key);
    setToast(null);
    reopen(item);
  }, [reopen, dropLeaving]);

  const handleOpen = useCallback((item: TodoItem) => {
    if (!item.sessionId) return;
    setRoute({ name: 'project', projectId: item.projectId, sessionId: item.sessionId });
  }, [setRoute]);

  // ── Hand-off: the to-do as a new session's first message ──
  const [starting, setStarting] = useState<ReadonlySet<string>>(new Set());
  const startingRef = useRef(new Set<string>());
  const handleHandOff = useCallback(async (item: TodoItem) => {
    if (!item.askId || startingRef.current.has(item.key)) return;
    startingRef.current.add(item.key);
    setStarting(new Set(startingRef.current));
    try {
      const out = await sendWorkbenchTask(
        { text: item.text, projectId: item.projectId, agent: null, todoId: item.askId },
        { newSession, injectMessage },
      );
      setToast(out.ok
        ? { kind: 'started', projectId: out.projectId, sessionId: out.sessionId, n: Date.now() }
        : { kind: 'error', n: Date.now() });
    } finally {
      startingRef.current.delete(item.key);
      setStarting(new Set(startingRef.current));
      void refreshFeed();
    }
  }, [newSession, injectMessage]);

  // ── Answers: filled on the cards, sent together ──
  const [drafts, setDrafts] = useState<Readonly<Record<string, AskDraft>>>({});
  const [sending, setSending] = useState(false);
  const sendingRef = useRef(false);
  const handleDraft = useCallback((item: TodoItem, draft: AskDraft) => {
    setDrafts((cur) => ({ ...cur, [item.key]: draft }));
  }, []);
  // The questions the card steps through, in the page's order; Send delivers
  // the ones with words. A to-do that left the list (closed elsewhere) takes
  // its draft with it.
  const questions = useMemo(
    () => model.groups.flatMap((g) => g.items)
      .filter((i) => answerable(i) && !!i.askId && !leaving.has(i.key)),
    [model, leaving],
  );
  const filled = useMemo(
    () => questions.map((item) => ({ item, words: draftWords(drafts[item.key]) })).filter((a) => a.words),
    [questions, drafts],
  );
  const filledRef = useRef(filled);
  useEffect(() => { filledRef.current = filled; }, [filled]);

  const sendAnswers = useCallback(async () => {
    const answers = filledRef.current;
    if (answers.length === 0 || sendingRef.current) return;
    sendingRef.current = true;
    setSending(true);
    // One message per conversation; an ask of no conversation on its own.
    const batches = new Map<string, typeof answers>();
    for (const a of answers) {
      const key = a.item.sessionId ? `${a.item.projectId}\n${a.item.sessionId}` : a.item.key;
      batches.set(key, [...(batches.get(key) ?? []), a]);
    }
    let failed = false;
    for (const batch of batches.values()) {
      const { projectId, sessionId, agent } = batch[0].item;
      try {
        if (sessionId) {
          const replies = batch.map((a) => ({ id: a.item.askId!, words: a.words }));
          await injectMessage(
            projectId,
            formatAskAnswers(batch.map((a) => ({ id: a.item.askId!, question: a.item.text, words: a.words }))),
            agent ?? undefined, undefined, undefined, sessionId, !!agent, undefined,
            replies.length === 1 ? replies[0] : replies,
          );
        } else {
          await api(`/api/v2/workbench/${encodeURIComponent(projectId)}/asks/${encodeURIComponent(batch[0].item.askId!)}/answer`, {
            method: 'POST',
            body: JSON.stringify({ answer: batch[0].words }),
          });
        }
        // Delivered: off the list now (the feed agrees next), drafts gone.
        for (const a of batch) hideTickedTodo(a.item.projectId, a.item.askId!);
        setDrafts((cur) => {
          const next = { ...cur };
          for (const a of batch) delete next[a.item.key];
          return next;
        });
      } catch {
        // Not delivered: the words stay on their cards.
        failed = true;
      }
    }
    sendingRef.current = false;
    setSending(false);
    setToast({ kind: failed ? 'unsent' : 'sent', n: Date.now() });
    void refreshFeed();
  }, [injectMessage]);

  // ── The add line ──
  const [text, setText] = useState('');
  const [pick, setPick] = useState<ChipPick>({ kind: 'auto' });
  const [pop, setPop] = useState(false);
  const [focused, setFocused] = useState(false);
  const [adding, setAdding] = useState(false);
  const [fresh, setFresh] = useState<string | null>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const addRef = useRef<HTMLDivElement>(null);
  const typing = text.trim().length > 0;

  // Auto-height up to 140px (Shift+Enter makes a new line).
  useLayoutEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = '';
    if (el.scrollHeight > el.clientHeight) el.style.height = `${Math.min(el.scrollHeight, ADD_MAX_PX)}px`;
  }, [text]);

  // The picker closes on Esc or a press outside the add line.
  useEffect(() => {
    if (!pop) return;
    const onKey = (e: globalThis.KeyboardEvent) => { if (e.key === 'Escape') setPop(false); };
    const onDown = (e: Event) => {
      if (addRef.current && !e.composedPath().includes(addRef.current)) setPop(false);
    };
    window.addEventListener('keydown', onKey);
    document.addEventListener('pointerdown', onDown);
    return () => {
      window.removeEventListener('keydown', onKey);
      document.removeEventListener('pointerdown', onDown);
    };
  }, [pop]);

  useEffect(() => {
    if (!fresh) return;
    const id = setTimeout(() => setFresh(null), 1200);
    return () => clearTimeout(id);
  }, [fresh]);

  const pickable = useMemo(
    () => projects.filter((p) => !p.is_scratch && !p.workbench_exclude_global),
    [projects],
  );
  let chipLabel: string;
  if (pick.kind === 'auto') chipLabel = t('workbench.composer.auto');
  else if (pick.kind === 'none') chipLabel = t('newSession.noProject');
  else {
    const p = projects.find((x) => x.project_id === pick.id);
    chipLabel = p ? projectDisplayName(p, t) : pick.id;
  }

  async function add() {
    const value = text.trim();
    if (!value || adding) return;
    setAdding(true);
    try {
      const body = pick.kind === 'auto'
        ? { text: value, auto: true }
        : { text: value, project_id: pick.kind === 'project' ? pick.id : null };
      const res = await api<{ project_id: string; id: string }>('/api/v2/workbench/todos', {
        method: 'POST',
        body: JSON.stringify(body),
      });
      setText('');
      setPick({ kind: 'auto' });
      setPop(false);
      if (res?.project_id && res.id) setFresh(todoKey(res.project_id, res.id));
      await refreshFeed();
    } catch (err) {
      // 自动 found no project (409): ask for one, as the composer does.
      if (err instanceof ApiError && err.status === 409) setPop(true);
      else setToast({ kind: 'error', n: Date.now() });
    } finally {
      setAdding(false);
      inputRef.current?.focus();
    }
  }

  function onAddKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key !== 'Enter' || e.shiftKey) return;
    // An IME composing a word uses Enter to commit it.
    if (e.nativeEvent.isComposing || e.keyCode === 229) return;
    e.preventDefault();
    void add();
  }

  const [showDone, setShowDone] = useState(false);

  const card = (item: TodoItem, done = false) => (
    <TodoCard
      key={item.key}
      item={item}
      done={done}
      fresh={!done && fresh === item.key}
      leaving={!done && leaving.has(item.key)}
      starting={starting.has(item.key)}
      agentName={agentName}
      onOpen={handleOpen}
      onTick={handleTick}
      onUntick={reopen}
      onHandOff={(it) => void handleHandOff(it)}
    />
  );

  return (
    <div className={`wb-page td-page relative flex-1 min-h-0 flex ${phone ? 'wb-phone' : 'sheet'}`} data-testid="todo-page">
      <div className="td-scroller flex-1 min-w-0 min-h-0 overflow-y-auto overflow-x-hidden" data-testid="todo-scroller">
        <div className="td-col">
          <div
            ref={addRef}
            className={`td-add${focused ? ' is-focus' : ''}${typing ? ' is-typing' : ''}`}
            data-testid="todo-add"
            onClick={(e) => { if (e.target === e.currentTarget) inputRef.current?.focus(); }}
          >
            <span className="td-mark" aria-hidden="true">
              <span className="td-plus"><Plus size={14} /></span>
            </span>
            <textarea
              ref={inputRef}
              rows={1}
              className="td-addin"
              value={text}
              placeholder={t('todo.add')}
              aria-label={t('todo.add')}
              data-testid="todo-input"
              autoComplete="off"
              disabled={adding}
              onChange={(e) => setText(e.target.value)}
              onKeyDown={onAddKeyDown}
              onFocus={() => setFocused(true)}
              onBlur={() => setFocused(false)}
            />
            <div className="td-addside">
              <button
                type="button"
                className={`wb-chip td-addchip${pick.kind !== 'auto' ? ' is-set' : ''}`}
                aria-haspopup="listbox"
                aria-expanded={pop}
                aria-label={`${t('workbench.composer.project')}: ${chipLabel}`}
                tabIndex={typing ? 0 : -1}
                data-testid="todo-chip"
                onClick={() => setPop((v) => !v)}
              >
                <span className="inline-flex shrink-0"><Folder size={12} aria-hidden="true" /></span>
                <span className="wb-nm">{chipLabel}</span>
                <span className="wb-cv"><ChevronDown size={11} aria-hidden="true" /></span>
              </button>
              {pop && (
                <ProjectPicker
                  projects={pickable}
                  selectedId={pick.kind === 'project' ? pick.id : null}
                  auto="choose"
                  autoSelected={pick.kind === 'auto'}
                  onAuto={() => { setPick({ kind: 'auto' }); setPop(false); inputRef.current?.focus(); }}
                  noProject={{
                    selected: pick.kind === 'none',
                    onPick: () => { setPick({ kind: 'none' }); setPop(false); inputRef.current?.focus(); },
                  }}
                  onPick={(id) => { setPick({ kind: 'project', id }); setPop(false); inputRef.current?.focus(); }}
                  testId="todo-pop-project"
                />
              )}
            </div>
          </div>

          <TodoQuestionCard
            items={questions}
            drafts={drafts}
            onDraft={handleDraft}
            onSend={() => void sendAnswers()}
            sending={sending}
            agentName={agentName}
            onOpen={handleOpen}
          />

          <div data-testid="todo-list">
            {model.requests.length > 0 && (
              <section className="td-group" data-testid="todo-requests">
                <div className="td-cards">
                  {model.requests.map((r) => (
                    <RequestRow
                      key={r.id}
                      request={r}
                      projects={projects}
                      show="person"
                      onOpen={(projectId, sessionId) => setRoute({ name: 'project', projectId, sessionId })}
                    />
                  ))}
                </div>
              </section>
            )}
            {model.groups.map((g) => (
              <section key={g.projectId} className="td-group" data-testid="todo-group" data-project={g.projectId}>
                {!g.scratch && (
                  <div className="td-glabel" title={g.name}><span className="nm">{g.name}</span></div>
                )}
                <div className="td-cards">{g.items.map((i) => card(i))}</div>
              </section>
            ))}
          </div>

          {model.done.length > 0 && (
            <>
              <div className="td-donebar">
                <button
                  type="button"
                  className="td-donebtn"
                  aria-expanded={showDone}
                  data-testid="todo-done-toggle"
                  onClick={() => setShowDone((v) => !v)}
                >
                  <span className="cv"><ChevronRight size={14} aria-hidden="true" /></span>
                  <span>{t('todo.doneFold')}</span>
                  <span className="n">{model.done.length}</span>
                </button>
              </div>
              {showDone && (
                <div className="td-donelist" data-testid="todo-done-list">
                  <div className="td-cards">{model.done.map((i) => card(i, true))}</div>
                </div>
              )}
            </>
          )}
        </div>
      </div>

      {toast && (
        <div className="td-toast" role="status" data-testid="todo-toast" key={toast.n}>
          {toast.kind === 'done' && (
            <>
              <span>{t('todo.toast.done')}</span>
              <button type="button" data-testid="todo-undo" onClick={() => handleUndo(toast.item)}>
                {t('history.undo')}
              </button>
            </>
          )}
          {toast.kind === 'started' && (
            <>
              <span>{t('todo.toast.started')}</span>
              <button
                type="button"
                data-testid="todo-open-started"
                onClick={() => {
                  setToast(null);
                  setRoute({ name: 'project', projectId: toast.projectId, sessionId: toast.sessionId });
                }}
              >
                {t('todo.toast.open')}
              </button>
            </>
          )}
          {toast.kind === 'sent' && <span>{t('todo.toast.sent')}</span>}
          {toast.kind === 'unsent' && <span>{t('chat.injectError')}</span>}
          {toast.kind === 'error' && <span>{t('workbench.error.open')}</span>}
        </div>
      )}
    </div>
  );
}
