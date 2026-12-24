// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The New session page's composer (spec 154 §5.6; 2026-12-17 the page split
 * from the Workbench): a raised card — the text, then one row with the
 * project chip, the agent chip and send. Routing happens on send, never while
 * typing. A per-task pick never sticks (and never moves the project's pin).
 *
 *  - Project chip (2026-12-17): starts on the project the user was looking
 *    at when they asked for a new session (`initialProjectId`), else EMPTY —
 *    选择项目 / Choose project in muted ink — which means no project: the send
 *    makes a session in the hidden scratch project (`scratchId`), as the 无项目
 *    column's New session row did. Picker: 无项目 (ticked when empty), 自动,
 *    a hairline, then the projects in sidebar order (excluded projects are not
 *    offered). On 自动 the chip shows the routing (a spinner on a shimmering
 *    自动, then the project's name) until the page opens the session.
 *    With a value (a project or 自动) and no send out, hovering the chip (or
 *    keyboard focus on it) turns its chevron into a cross, in the chevron's
 *    own box: a click empties the chip, as the 无项目 row does, and does not
 *    open the picker (2026-12-18). The cross is a sibling button laid over
 *    the chevron (no button in a button); the pill wrapper carries the hover
 *    tint. Touch shows no cross: the 无项目 row stays the way there.
 *  - The text stays in the box, read-only, while the send is out; the page
 *    opens the session when it went out, or the text comes back.
 *  - Agent chip: once picked, only the agent's logo and a chevron (name in
 *    the tooltip). Picker: 自动, then Orbital and the available workers, each
 *    with logo, name and model line, then one muted row that opens Global
 *    Settings at user memory, where the user tells Orbital which agent does
 *    which kind of work (the project's manager reads it when it delegates).
 *
 * Attachments (2026-11-05): a Plus button left of the project chip, paste and
 * drop onto the box, chips above the chip row — the chat composer's caps,
 * chip and copy. The composer only STAGES files (`deferUpload`): the send
 * uploads them once the project is known (after routing on 自动). The text
 * clears at once; the chips clear only after the send went out, so a send
 * that could not start keeps them. A sending task's chips stay on show
 * (uploading) but are not part of the next task.
 *
 * Routing found no project (2026-11-07): the text (and the staged chips) are
 * back, one error line heads the box and the project picker opens. The line
 * goes on the next send or when a project is picked.
 *
 * Keyless and nothing to route with (no API key, and neither Claude Code nor
 * Codex signed in — batch 1123: with one of them ready the agent routes, so
 * 自动 stays, `autoRoutes`; 2026-11-05 before that): the picker's 自动 row
 * stays visible but not selectable, with a note; a click on it opens the
 * model settings. The chip starts empty there too (2026-12-17; it used to
 * start on the last project sent to): empty sends to the scratch project,
 * which was the keyless default of a fresh install already.
 * The agent picker's Orbital row does the same (2026-11-09): Orbital itself
 * needs the key. Its 自动 row stays: keyless, 自动 means the project's pin.
 *
 * A worker unchecked for the picked project (`disabled_sub_agents`) is not
 * in the agent picker; with no project picked (自动) every worker is.
 *
 * The `/` picker (batch 1118) is the chat composer's (SlashMenu.tsx): it
 * lists what the message's recipient can run — the picked worker, or on 自动
 * the project's pin (`effective_pinned_target`), else Orbital's own entries.
 * The project is the picked one, or on 自动 Quick Tasks: a pick never goes
 * through routing (sendTask), so the list is the one of the project it lands
 * in. A worker command prefills its invocation; a skill or `/automate` is a
 * chip, as in the chat.
 */

import {
  useEffect, useLayoutEffect, useMemo, useRef, useState, type DragEvent, type KeyboardEvent,
} from 'react';
import { Check, ChevronDown, Folder, Plus, Settings2, Sparkles, X } from '../icons';
import type { Project } from '../../types';
import { translate, useT } from '../../i18n/useT';
import { useLocale } from '../../i18n/LocaleContext';
import { api } from '../../config';
import { getAgentIcon, MAIN_AGENT_HANDLE } from '../../utils/agentIcons';
import { projectDisplayName } from '../../utils/projectDisplayName';
import {
  modelLineText, workerModelInfo, type SubAgentModelEntry,
} from '../../hooks/useConversationModels';
import { restoreComposer, useWorkbenchFeed } from '../../hooks/useWorkbenchFeed';
import { projectAgents } from '../../hooks/useAgentAvailability';
import { isPastedChip, overUploadCap, pastedTexts, useAttachments } from '../../hooks/useAttachments';
import AttachmentChip from '../AttachmentChip';
import SendButton from '../SendButton';
import DictationControl from '../DictationControl';
import { useDictation } from '../../voice/useDictation';
import { useVoice } from '../../voice/voiceStore';
import { canRecord } from '../../voice/capability';
import SkillChip from '../SkillChip';
import SlashMenu, { useSlashPicker } from '../SlashMenu';
import type { SkillCatalogEntry } from '../../lib/skill-catalog';
import { startsWithCommand, type SendChoice, type SendDeps } from './sendTask';
import ProjectPicker from './ProjectPicker';
import WeeklyUsageRing from '../WeeklyUsageRing';
import BetaBadge from '../BetaBadge';
import { thinkingLabel } from '../ComposerModelPicker';

/** The project chip's value: empty (no project), 自动, or a project. */
export type ChipPick = { kind: 'none' } | { kind: 'auto' } | { kind: 'project'; id: string };

/** What the chip starts on: the given project when it is offered, else empty. */
export function initialPick(projects: readonly Pick<Project, 'project_id'>[], initialProjectId?: string | null): ChipPick {
  return initialProjectId && projects.some((p) => p.project_id === initialProjectId)
    ? { kind: 'project', id: initialProjectId }
    : { kind: 'none' };
}

/** Where a send with this pick goes: a project id, or null for 自动 (route it). */
export function sendTarget(pick: ChipPick, scratchId: string | null | undefined): string | null {
  if (pick.kind === 'project') return pick.id;
  if (pick.kind === 'none') return scratchId ?? null;
  return null;
}

export interface WorkbenchComposerProps {
  /** The projects the picker offers, in sidebar order (no scratch project). */
  projects: Project[];
  /** The hidden scratch project: where an empty chip sends (no project). */
  scratch?: Project | null;
  /** The chip's first value: the project the user was looking at. */
  initialProjectId?: string | null;
  /** A new value focuses the box (the compose icon pressed again). */
  focusNonce?: number;
  /** No API key: Orbital itself is not offered (see the header). */
  keyless?: boolean;
  /** 自动 can pick a project: a key, or keyless with a signed-in Claude Code
   *  or Codex to route (batch 1123). Default: not keyless. */
  autoRoutes?: boolean;
  /** Text to put in the box (an example prompt was clicked); `n` changes
   *  each time, so the same example can be picked twice. */
  prefill?: { text: string; n: number } | null;
  /** What the next send would be: who gets it (null = Orbital), the agents
   *  offered there, and whether the user has words of their own in the box. */
  onNext?: (next: ComposerNext) => void;
  agents: Array<{ slug: string; name: string; beta?: boolean }>;
  /** Orbital's own model line (the default card's model). */
  managerModel?: string;
  /** Resolves when the send settled; false = the text came back,
   *  'unrouted' = it came back because 自动 found no project. `uploadAll`
   *  uploads the choice's staged files once the project is known. */
  onSend: (
    choice: SendChoice,
    uploadAll: NonNullable<SendDeps['uploadAll']>,
    hooks: { onRouted: (projectId: string) => void },
  ) => Promise<boolean | 'unrouted'>;
}

export interface ComposerNext { recipient: string | null; offered: string[]; drafting: boolean }

type Pop = 'none' | 'project' | 'agent';

/** The agent menu's CSS cap (`.wb-pop` max-height) and its gap to the box. */
const AGENT_MENU_CAP = 360;
const AGENT_MENU_GAP = 6;
/** Kept clear of the edge of the visible area. */
const AGENT_MENU_EDGE = 8;
const AGENT_MENU_MIN = 120;

/**
 * Where the agent menu opens and how tall it may be (2026-12-02): below the
 * composer, as always, when it fits there; above it when it does not and
 * there is more room above; and never taller than the room on the side it
 * opens, so it stays inside the window and scrolls inside itself. `anchor`
 * is the composer's box, `bounds` the visible area it sits in, `wanted` the
 * menu's full content height.
 */
export function fitAgentMenu(
  anchor: { top: number; bottom: number },
  wanted: number,
  bounds: { top: number; bottom: number },
): { above: boolean; maxHeight: number } {
  const need = Math.min(wanted, AGENT_MENU_CAP);
  const below = bounds.bottom - anchor.bottom - AGENT_MENU_GAP - AGENT_MENU_EDGE;
  const above = anchor.top - bounds.top - AGENT_MENU_GAP - AGENT_MENU_EDGE;
  const flip = below < need && above > below;
  const room = Math.floor(flip ? above : below);
  return { above: flip, maxHeight: Math.max(AGENT_MENU_MIN, Math.min(AGENT_MENU_CAP, room)) };
}

/** The visible area around `el`: the window, cut down to the nearest
 *  ancestor that clips or scrolls (the Workbench page's scroller). */
function visibleBounds(el: HTMLElement): { top: number; bottom: number } {
  let top = 0;
  let bottom = window.innerHeight;
  for (let p = el.parentElement; p; p = p.parentElement) {
    const overflow = getComputedStyle(p).overflowY;
    if (overflow === 'auto' || overflow === 'scroll' || overflow === 'hidden' || overflow === 'clip') {
      const r = p.getBoundingClientRect();
      top = Math.max(top, r.top);
      bottom = Math.min(bottom, r.bottom);
      break;
    }
  }
  return { top, bottom };
}

function AgentMark({ slug, size = 16 }: { slug: string; size?: number }) {
  const icon = getAgentIcon(slug);
  const orb = slug === MAIN_AGENT_HANDLE;
  return (
    <span className={`wb-av${orb ? ' is-orb' : ''}`} style={{ width: size, height: size }}>
      {icon.src ? <img src={icon.src} alt="" /> : <span style={{ fontSize: 9, color: icon.color }}>{icon.monogram}</span>}
    </span>
  );
}

export default function WorkbenchComposer({
  projects, scratch = null, initialProjectId = null, focusNonce = 0,
  keyless = false, autoRoutes = !keyless, agents, managerModel, onSend, prefill = null, onNext,
}: WorkbenchComposerProps) {
  const t = useT();
  // Thinking levels read in the UI language in the agent menu's model lines,
  // as in the chat composer. Bound to the locale (`t` is not stable).
  const { locale } = useLocale();
  const effortText = useMemo(
    () => (level: string) => thinkingLabel(level, (k, v) => translate(locale, k, v)),
    [locale],
  );
  const feed = useWorkbenchFeed();
  const [text, setText] = useState('');
  const [pick, setPick] = useState<ChipPick>(() => initialPick(projects, initialProjectId));
  // While a send is out: the text stays, read-only; on 自动 the chip shows
  // the routing, then where it landed.
  const [sending, setSending] = useState(false);
  const [routing, setRouting] = useState<{ landed: string | null } | null>(null);
  const [agent, setAgent] = useState<string | null>(null);
  // The skill or built-in picked in the `/` menu (one per task).
  const [skill, setSkill] = useState<SkillCatalogEntry | null>(null);
  const [pop, setPop] = useState<Pop>('none');
  const [entries, setEntries] = useState<SubAgentModelEntry[] | null>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  // Dictation: the same mic as the chat composer (words land at the caret,
  // nothing is sent by itself).
  const textRef = useRef(text);
  textRef.current = text;
  const voice = useVoice();
  const dictationOn = !!voice && voice.available && canRecord();
  const dictation = useDictation({
    textareaRef: inputRef,
    getValue: () => textRef.current,
    setValue: (value) => { setText(value); slash.onTextChange(value); },
    enabled: dictationOn,
  });
  const agentChipRef = useRef<HTMLButtonElement>(null);
  const projectChipRef = useRef<HTMLButtonElement>(null);
  const agentPopRef = useRef<HTMLDivElement>(null);
  const [agentPopFit, setAgentPopFit] = useState<{ above: boolean; maxHeight: number } | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [attError, setAttError] = useState<string | null>(null);
  const [routeError, setRouteError] = useState(false);
  const {
    attachments, anyUploading, removeAttachment, retryAttachment, uploadAll,
    handleFilePickerChange, handlePaste, handleDrop, openPicker,
  } = useAttachments('', { deferUpload: true, localPaths: true, onError: setAttError });
  // Chips of a task still being sent: shown, but not part of the next task.
  const [inFlight, setInFlight] = useState<ReadonlySet<string>>(() => new Set());
  const [dragDepth, setDragDepth] = useState(0);
  // What the next send takes: staged, not sending, under the size cap (a
  // local-path chip in the desktop app has none: nothing is uploaded).
  const sendable = attachments.filter((a) => !inFlight.has(a.id) && !overUploadCap(a));
  // A failed chip (or a paste still being read) blocks the send, as in the
  // chat: a task never leaves without a file the user attached.
  const failedChip = attachments.some((a) => !inFlight.has(a.id) && a.status === 'error');
  const blockedReason = failedChip
    ? t('chat.disabled.removeFailed')
    : anyUploading ? t('chat.disabled.waitingUploads') : null;

  // A send that could not start puts its text back (§5.6 step 6), and a
  // reload restores an unsent draft — whichever page is open at the time.
  useEffect(() => {
    if (feed.composerRestore === null) return;
    setText(feed.composerRestore);
    restoreComposer(null);
    // The text rises back in (spec 180: ✕ on a picking card, a send that
    // could not start); restarted each time.
    const el = inputRef.current;
    if (el) {
      el.classList.remove('is-back');
      void el.offsetWidth;
      el.classList.add('is-back');
    }
  }, [feed.composerRestore]);

  // An example prompt fills the box (never sends), caret at the end.
  useEffect(() => {
    if (!prefill) return;
    changeText(prefill.text);
    requestAnimationFrame(() => {
      const el = inputRef.current;
      if (!el) return;
      el.focus({ preventScroll: true });
      el.setSelectionRange(prefill.text.length, prefill.text.length);
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prefill]);

  // Close a picker on Esc and on a press outside it.
  useEffect(() => {
    if (pop === 'none') return;
    const onKey = (e: globalThis.KeyboardEvent) => {
      if (e.key === 'Escape') setPop('none');
    };
    const onPointer = (e: Event) => {
      const wrap = wrapRef.current;
      if (wrap && !e.composedPath().includes(wrap)) setPop('none');
    };
    window.addEventListener('keydown', onKey);
    document.addEventListener('pointerdown', onPointer);
    return () => {
      window.removeEventListener('keydown', onKey);
      document.removeEventListener('pointerdown', onPointer);
    };
  }, [pop]);

  // The model lines load when the agent picker opens.
  useEffect(() => {
    if (pop !== 'agent') return;
    let cancelled = false;
    api<SubAgentModelEntry[]>('/api/v2/settings/sub-agents')
      .then((list) => { if (!cancelled) setEntries(Array.isArray(list) ? list : []); })
      .catch(() => { if (!cancelled) setEntries([]); });
    return () => { cancelled = true; };
  }, [pop]);

  // The agent menu stays inside the window: placed and capped before paint,
  // again when its rows change (the model lines land) or the window resizes.
  // (The offered agents cannot change while this menu is the open one.)
  useLayoutEffect(() => {
    if (pop !== 'agent') {
      setAgentPopFit(null);
      return;
    }
    const place = () => {
      const wrap = wrapRef.current;
      const menu = agentPopRef.current;
      if (!wrap || !menu) return;
      const next = fitAgentMenu(wrap.getBoundingClientRect(), menu.scrollHeight, visibleBounds(wrap));
      setAgentPopFit((cur) => (cur && cur.above === next.above && cur.maxHeight === next.maxHeight ? cur : next));
    };
    place();
    window.addEventListener('resize', place);
    return () => window.removeEventListener('resize', place);
  }, [pop, entries, agents.length]);

  // The wheel over the menu scrolls the menu only: at either end (or with
  // nothing to scroll) it must not move the page under it. A native listener,
  // since React's wheel handlers are passive and cannot cancel.
  useEffect(() => {
    if (pop !== 'agent') return;
    const menu = agentPopRef.current;
    if (!menu) return;
    const onWheel = (e: WheelEvent) => {
      const atTop = menu.scrollTop <= 0;
      const atBottom = menu.scrollTop + menu.clientHeight >= menu.scrollHeight - 1;
      if ((e.deltaY < 0 && atTop) || (e.deltaY > 0 && atBottom)) e.preventDefault();
    };
    menu.addEventListener('wheel', onWheel, { passive: false });
    return () => menu.removeEventListener('wheel', onWheel);
  }, [pop]);

  // The compose icon (or ⌘N) on this page: back to the box, caret at the end.
  useEffect(() => {
    const el = inputRef.current;
    if (!el || focusNonce === 0) return;
    el.focus({ preventScroll: true });
    el.setSelectionRange(el.value.length, el.value.length);
  }, [focusNonce]);

  // Grow with the text, up to the CSS cap.
  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${el.scrollHeight}px`;
  }, [text]);

  // 自动 cannot route: its row is shown but not selectable.
  const autoOff = !autoRoutes;
  const picked = pick.kind === 'project' ? projects.find((p) => p.project_id === pick.id) ?? null : null;
  const landed = routing?.landed ? projects.find((p) => p.project_id === routing.landed) ?? null : null;
  const projectLabel = routing
    ? (landed ? projectDisplayName(landed, t) : t('workbench.composer.auto'))
    : picked ? projectDisplayName(picked, t)
      : pick.kind === 'auto' ? t('workbench.composer.auto')
        : t('newSession.chooseProject');
  const projectAria = pick.kind === 'none' && !routing ? t('newSession.noProject') : projectLabel;
  // The chip's cross: only on a value, never while a send is out.
  const clearable = pick.kind !== 'none' && !sending && !routing;
  /** Empty the project chip, as the picker's 无项目 row does. */
  function clearPick() {
    setPick({ kind: 'none' });
    setRouteError(false);
    setPop('none');
    // The cross goes with the value: keep keyboard focus on the chip.
    projectChipRef.current?.focus({ preventScroll: true });
  }
  // A worker unchecked for the picked project is not offered for it.
  const offered = projectAgents(agents, picked ?? (pick.kind === 'none' ? scratch : null));
  const agentLabel = agent
    ? (agent === MAIN_AGENT_HANDLE ? 'Orbital' : agents.find((a) => a.slug === agent)?.name ?? agent)
    : t('workbench.composer.auto');

  // The `/` list is the recipient's, in the project the message lands in: a
  // pick skips routing, so on 自动 that is Quick Tasks (routing's own
  // fallback), as it is with no project. The recipient is the picked agent,
  // else that project's pin, else Orbital (null).
  const slashProject = picked ?? scratch ?? null;
  const recipient = agent === MAIN_AGENT_HANDLE
    ? null
    : agent ?? slashProject?.effective_pinned_target ?? null;
  const offeredKey = offered.map((a) => a.slug).join(' ');
  const drafting = sending || (!!text.trim() && text !== prefill?.text);
  useEffect(() => {
    onNext?.({ recipient, offered: offeredKey ? offeredKey.split(' ') : [], drafting });
  }, [onNext, recipient, offeredKey, drafting]);
  const slash = useSlashPicker({
    projectId: slashProject?.project_id ?? null,
    worker: recipient,
    managerMissing: slashProject?.manager_ready === false,
    text,
  });

  function changeText(value: string) {
    setText(value);
    slash.onTextChange(value);
  }

  /** A pick from the `/` menu: a worker command prefills its invocation (no
   *  chip, any earlier chip goes); a built-in chips and prefills its example,
   *  selected; a catalog skill chips and clears the `/query`. */
  function pickSkill(entry: SkillCatalogEntry) {
    slash.resetIndex();
    const prefill = entry.invoke ?? entry.builtin?.prefill ?? '';
    setSkill(entry.invoke ? null : entry);
    setText(prefill);
    requestAnimationFrame(() => {
      const el = inputRef.current;
      if (!el) return;
      el.focus({ preventScroll: true });
      el.setSelectionRange(entry.builtin ? 0 : prefill.length, prefill.length);
    });
  }

  function modelLine(slug: string): string | null {
    if (slug === MAIN_AGENT_HANDLE) return managerModel || null;
    const entry = entries?.find((e) => e.slug === slug);
    if (!entry) return null;
    // Item 158: a picked project's own worker pick shows here too.
    const info = workerModelInfo(entry, picked?.sub_agent_params?.[slug]);
    return info ? modelLineText(info, t('pinAgent.model.default'), effortText) : null;
  }

  async function send() {
    const body = text.trim();
    // A pasted-text chip goes into the message; the rest upload.
    const files = sendable.filter((a) => !isPastedChip(a)).map((a) => ({ id: a.id, filename: a.filename }));
    const pasted = pastedTexts(sendable);
    if (!body && files.length === 0 && pasted.length === 0 && !skill) return;
    if (sending || blockedReason) return;
    const picked = skill;
    const choice: SendChoice = {
      text: body, projectId: sendTarget(pick, scratch?.project_id), agent, files, pasted,
      skill: picked, fallbackProjectId: slashProject?.project_id ?? null,
    };
    // The text stays (read-only) until the session opens or it comes back.
    setSending(true);
    if (choice.projectId === null && !startsWithCommand(body) && !picked) setRouting({ landed: null });
    setPop('none');
    setAttError(null);
    setRouteError(false);
    // Every chip of this task, the pasted ones too: shown as sending, gone
    // once it went out, back for the retry otherwise.
    const ids = sendable.map((a) => a.id);
    if (ids.length > 0) setInFlight((cur) => new Set([...cur, ...ids]));
    let ok = false;
    try {
      const result = await onSend(choice, uploadAll, {
        onRouted: (projectId) => setRouting({ landed: projectId }),
      });
      ok = result === true;
      if (ok) {
        // Gone with the send; the pick never sticks.
        setText('');
        setSkill(null);
        setPick({ kind: 'none' });
        setAgent(null);
      }
      if (result === 'unrouted') {
        setRouteError(true);
        setPop('project');
      }
    } finally {
      setSending(false);
      setRouting(null);
      // Gone only once the task went out; otherwise they stay for the retry.
      if (ok) for (const id of ids) removeAttachment(id);
      if (ids.length > 0) {
        setInFlight((cur) => {
          const next = new Set(cur);
          for (const id of ids) next.delete(id);
          return next;
        });
      }
    }
  }

  const hasFiles = (e: DragEvent) => !!e.dataTransfer?.types?.includes('Files');

  function onKey(e: KeyboardEvent<HTMLTextAreaElement>) {
    // While an IME (e.g. Pinyin) is composing, Enter commits the candidate —
    // it belongs to the input method, not to us. Don't submit mid-composition.
    if (e.nativeEvent.isComposing || e.keyCode === 229) return;
    if (slash.onKeyDown(e, pickSkill)) return;
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      void send();
    }
  }

  const ck = (on: boolean) => (
    <span className="wb-ck">{on ? <Check size={14} aria-hidden="true" /> : null}</span>
  );

  const agentLeft = agentChipRef.current?.offsetLeft ?? 84;

  return (
    <div className="wb-composer" ref={wrapRef}>
      <div
        className={`wb-box wb-layer${dragDepth > 0 ? ' is-drop' : ''}`}
        data-testid="wb-composer-box"
        onDragEnter={(e) => { if (!hasFiles(e)) return; e.preventDefault(); setDragDepth((n) => n + 1); }}
        onDragOver={(e) => { if (hasFiles(e)) e.preventDefault(); }}
        onDragLeave={(e) => { if (!hasFiles(e)) return; e.preventDefault(); setDragDepth((n) => Math.max(0, n - 1)); }}
        onDrop={(e) => { setDragDepth(0); setAttError(null); handleDrop(e); }}
      >
        {routeError && (
          <div className="wb-atterr" role="alert" data-testid="wb-route-error">
            {t('workbench.composer.routeFailed')}
          </div>
        )}
        <textarea
          ref={inputRef}
          className={`wb-input${sending ? ' is-sending' : ''}`}
          rows={2}
          readOnly={sending}
          value={text}
          onChange={(e) => changeText(e.target.value)}
          onKeyDown={onKey}
          onPaste={(e) => { setAttError(null); handlePaste(e); }}
          aria-label={t('workbench.composer.placeholder')}
          data-testid="wb-composer-input"
        />
        {skill && (
          <div className="flex">
            <SkillChip
              name={skill.name}
              title={skill.description || skill.name}
              onRemove={() => setSkill(null)}
              data-testid="wb-skill-chip"
            />
          </div>
        )}
        {attachments.length > 0 && (
          <div className="flex flex-wrap gap-2 max-h-[100px] overflow-y-auto" data-testid="wb-chip-strip">
            {attachments.map((a) => {
              const sending = inFlight.has(a.id);
              // Staged = no badge (the shared chip spins on 'pending').
              const status = a.status === 'pending' ? (sending ? 'uploading' : undefined) : a.status;
              return (
                <AttachmentChip
                  key={a.id}
                  filename={a.filename}
                  mime={a.mime}
                  size={a.size}
                  status={status}
                  thumbnailUrl={a.thumbnailUrl}
                  errorMessage={a.errorMessage}
                  localPath={a.localPath}
                  pastedText={a.pastedText}
                  file={a.file}
                  onRemove={sending ? undefined : () => removeAttachment(a.id)}
                  onRetry={a.status === 'error' && !sending && !overUploadCap(a)
                    ? () => retryAttachment(a.id) : undefined}
                />
              );
            })}
          </div>
        )}
        {(attError || failedChip) && (
          <div className="wb-atterr" role="alert" data-testid="wb-attach-error">
            {attError ?? t('chat.disabled.removeFailed')}
          </div>
        )}
        <div className="wb-foot">
          <input
            type="file"
            multiple
            ref={fileInputRef}
            className="hidden"
            onChange={(e) => { setAttError(null); handleFilePickerChange(e); }}
            data-testid="wb-attach-input"
          />
          <button
            type="button"
            className="wb-plus"
            aria-label={t('chat.attachFiles')}
            data-tip={t('chat.attachFiles')}
            data-tip-side="top"
            data-testid="wb-attach"
            // Desktop app: the native dialog attaches by local path.
            onClick={() => { setAttError(null); void openPicker(() => fileInputRef.current?.click()); }}
          >
            <Plus size={16} aria-hidden="true" />
          </button>
          <span className="wb-pchip">
            <button
              ref={projectChipRef}
              type="button"
              className={`wb-chip${(routing ? landed : picked) ? ' is-set' : ''}${pick.kind === 'none' && !routing ? ' is-empty' : ''}${routing && !landed ? ' is-routing' : ''}`}
              aria-haspopup="listbox"
              aria-expanded={pop === 'project'}
              aria-label={`${t('workbench.composer.project')}: ${projectAria}`}
              // Its name truncates, and hides on a narrow composer.
              data-tip={pop === 'project' ? undefined : projectLabel}
              data-tip-side="top"
              data-testid="wb-chip-project"
              data-value={pick.kind === 'project' ? pick.id : pick.kind}
              disabled={sending}
              onClick={() => setPop(pop === 'project' ? 'none' : 'project')}
            >
              <span className="inline-flex shrink-0">
                {routing && !landed ? <span className="session-spin wb-chip-spin" aria-hidden="true" />
                  : pick.kind === 'auto' && !routing ? <Sparkles size={13} aria-hidden="true" />
                    : <Folder size={13} aria-hidden="true" />}
              </span>
              <span className={`wb-nm${routing && !landed ? ' wb-shim' : ''}`}>{projectLabel}</span>
              <span className="wb-cv"><ChevronDown size={11} aria-hidden="true" /></span>
            </button>
            {clearable && (
              <button
                type="button"
                className="wb-chip-x"
                aria-label={t('newSession.clearProject')}
                data-tip={t('newSession.clearProject')}
                data-tip-side="top"
                data-testid="wb-chip-project-clear"
                onClick={clearPick}
              >
                <X size={11} aria-hidden="true" />
              </button>
            )}
          </span>
          <button
            ref={agentChipRef}
            type="button"
            className={`wb-chip${agent ? ' is-set' : ''}`}
            aria-haspopup="listbox"
            aria-expanded={pop === 'agent'}
            aria-label={`${t('workbench.composer.agent')}: ${agentLabel}`}
            // A picked agent is its logo alone, and 自动 hides on a narrow
            // composer: name it on hover.
            data-tip={pop === 'agent' ? undefined : agentLabel}
            data-tip-side="top"
            data-testid="wb-chip-agent"
            onClick={() => setPop(pop === 'agent' ? 'none' : 'agent')}
          >
            {agent ? (
              <AgentMark slug={agent} />
            ) : (
              <>
                <span className="inline-flex shrink-0"><Sparkles size={13} aria-hidden="true" /></span>
                <span className="wb-nm">{t('workbench.composer.auto')}</span>
              </>
            )}
            <span className="wb-cv"><ChevronDown size={11} aria-hidden="true" /></span>
          </button>
          {/* The picked worker's week (2026-11-30). Only for an explicit pick:
              beside 自动 a ring would not say whose week it is. */}
          <WeeklyUsageRing
            slug={agent && agent !== MAIN_AGENT_HANDLE ? agent : null}
            cardSide="below"
            compact
          />
          <span className="flex-1" />
          {dictationOn && voice && <DictationControl dictation={dictation} snapshot={voice} />}
          {/* The chat composer's send (option B, one size for both). */}
          <SendButton
            label={t('workbench.composer.send')}
            title={blockedReason ?? t('workbench.composer.send')}
            testId="wb-composer-send"
            disabled={sending || blockedReason !== null || (!text.trim() && sendable.length === 0 && !skill)}
            onClick={() => void send()}
          />
        </div>
      </div>

      {pop === 'none' && (
        <SlashMenu picker={slash} onPick={pickSkill} className="absolute top-full left-2 mt-1.5 max-w-[calc(100%-1rem)]" />
      )}

      {pop === 'project' && (
        <ProjectPicker
          projects={projects}
          selectedId={pick.kind === 'project' ? pick.id : null}
          noProject={{
            selected: pick.kind === 'none',
            onPick: () => { setPick({ kind: 'none' }); setRouteError(false); setPop('none'); },
          }}
          auto={autoOff ? 'keyless' : 'choose'}
          autoSelected={pick.kind === 'auto'}
          onAuto={() => {
            setPop('none');
            if (autoOff) window.dispatchEvent(new CustomEvent('open-global-settings', { detail: { section: 'llm' } }));
            else setPick({ kind: 'auto' });
          }}
          onPick={(id) => { setPick({ kind: 'project', id }); setRouteError(false); setPop('none'); }}
          style={{ left: 8 }}
          testId="wb-pop-project"
        />
      )}

      {pop === 'agent' && (
        <div
          ref={agentPopRef}
          className="wb-pop"
          role="listbox"
          aria-label={t('workbench.composer.agent')}
          data-testid="wb-pop-agent"
          data-side={agentPopFit?.above ? 'above' : 'below'}
          style={{
            left: Math.max(8, agentLeft + 18),
            overscrollBehavior: 'contain',
            ...(agentPopFit ? { maxHeight: agentPopFit.maxHeight } : {}),
            ...(agentPopFit?.above ? { top: 'auto', bottom: `calc(100% + ${AGENT_MENU_GAP}px)` } : {}),
          }}
        >
          <button type="button" role="option" aria-selected={!agent} className="wb-opt" onClick={() => { setAgent(null); setPop('none'); }}>
            <span className="wb-gl"><Sparkles size={13} aria-hidden="true" /></span>
            <span className="wb-tx"><span className="wb-n1">{t('workbench.composer.auto')}</span></span>
            {ck(!agent)}
          </button>
          <div className="wb-sep" />
          {keyless ? (
            // No key: Orbital stays visible, not selectable, like the
            // project picker's 自动; the click goes where the key is added.
            <button
              type="button"
              role="option"
              aria-selected={false}
              aria-disabled="true"
              className="wb-opt is-off"
              data-testid="wb-opt-orbital"
              onClick={() => {
                setPop('none');
                window.dispatchEvent(new CustomEvent('open-global-settings', { detail: { section: 'llm' } }));
              }}
            >
              <AgentMark slug={MAIN_AGENT_HANDLE} size={22} />
              <span className="wb-tx"><span className="wb-n1">Orbital</span></span>
              <span className="wb-note">{t('workbench.composer.needsKey')}</span>
              {ck(false)}
            </button>
          ) : null}
          {[...(keyless ? [] : [{ slug: MAIN_AGENT_HANDLE, name: 'Orbital' }]), ...offered].map((a) => {
            const line = modelLine(a.slug);
            return (
              <button
                key={a.slug}
                type="button"
                role="option"
                aria-selected={agent === a.slug}
                className="wb-opt"
                onClick={() => { setAgent(a.slug); setPop('none'); }}
              >
                <AgentMark slug={a.slug} size={22} />
                <span className="wb-tx">
                  {'beta' in a && a.beta ? (
                    <span className="flex min-w-0 items-center gap-1.5">
                      <span className="wb-n1">{a.name}</span>
                      <BetaBadge />
                    </span>
                  ) : (
                    <span className="wb-n1">{a.name}</span>
                  )}
                  {line && <span className="wb-n2">{line}</span>}
                </span>
                {ck(agent === a.slug)}
              </button>
            );
          })}
          {/* Who does what lives in user memory (Global Settings), which the
              project's manager reads. Pinned to the bottom, so a long worker
              list never hides it. */}
          <div className="wb-pop-foot">
            <div className="wb-sep" />
            <button
              type="button"
              className="wb-opt wb-opt-muted"
              data-testid="wb-agent-prefs"
              onClick={() => {
                setPop('none');
                window.dispatchEvent(new CustomEvent('open-global-settings', { detail: { section: 'user-memory' } }));
              }}
            >
              <span className="wb-gl"><Settings2 size={13} aria-hidden="true" /></span>
              <span className="wb-tx"><span className="wb-n1">{t('workbench.composer.whoDoesWhat')}</span></span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
