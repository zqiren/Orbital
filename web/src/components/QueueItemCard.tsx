// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { CheckCheck, Paperclip, User, X, Zap } from './icons';
import type { QueueAttempt, QueueItem } from '../types';
import { useT } from '../i18n/useT';
import MessageAvatar from './MessageAvatar';
import type { StringKey } from '../i18n/strings';
import { providerErrorKey } from '../utils/providerError';
import { pastedByteSize, splitPastedBlocks } from '../lib/pasted-text';
import AttachmentChip from './AttachmentChip';

// Localizable block-reason codes (queue/dispatcher.py). `agent_declared` is
// deliberately absent — that prose is agent content and renders verbatim. So is
// spec 079's `agent_dispatch_failed`: its reason IS the dispatch error ("Error:
// agent 'x' is not installed"), and a translated stand-in would replace the one
// thing that explains why the assigned worker never ran.
const BLOCK_REASON_KEYS: Record<string, StringKey> = {
  daemon_restart: 'queue.blockReason.daemon_restart',
  inject_failed: 'queue.blockReason.inject_failed',
  inject_failed_retry: 'queue.blockReason.inject_failed_retry',
  runtime_cap: 'queue.blockReason.runtime_cap',
  cancelled: 'queue.blockReason.cancelled',
  budget_blocked: 'queue.blockReason.budget_blocked',
  hold_deadline: 'queue.blockReason.hold_deadline',
  contract_violation: 'queue.blockReason.contract_violation',
};

// Provider/credential codes reach the queue too: an item whose management
// turn could not START is blocked with the classifier's own code
// (agent_manager._note_wake_failed). Route them through the same strings chat
// uses for the identical failure rather than showing a raw SDK message.
const PROVIDER_CODES = new Set([
  'missing_api_key', 'missing_card', 'invalid_api_key',
  'model_not_found', 'provider_unreachable', 'provider_error',
]);

function blockReasonText(latest: QueueAttempt, t: ReturnType<typeof useT>): string {
  const code = latest.block_reason_code;
  if (code && PROVIDER_CODES.has(code)) return t(providerErrorKey(code));
  const key = code ? BLOCK_REASON_KEYS[code] : undefined;
  return key ? t(key) : (latest.block_reason ?? '');
}

interface QueueItemCardProps {
  item: QueueItem;
  /** 1-based position within its section. Used by queued rows for the index column. */
  index?: number;
  onRemove?: (itemId: string) => void;
}

/** 24-hour HH:MM from an ISO timestamp; empty string if unparseable. */
function formatTime(timestamp: string | null | undefined): string {
  if (!timestamp) return '';
  const d = new Date(timestamp);
  if (Number.isNaN(d.getTime())) return '';
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  return `${hh}:${mm}`;
}

/** Returns true when the item was spawned by an automation trigger. */
function isTriggerItem(item: QueueItem): boolean {
  return item.source === 'trigger' || item.trigger_name !== undefined;
}

/**
 * Map the backend's integer priority onto the mockup's low/normal/high label.
 * The composer only ever sets 0 (normal) or 1 (pinned/high); negatives are
 * reserved for a future "low" tier. Purely a display mapping — the stored
 * value is untouched.
 */
function priorityMeta(priority: number): { labelKey: StringKey; cls: string } {
  if (priority > 0) return { labelKey: 'queue.item.priority.high', cls: 'text-warning' };
  if (priority < 0) return { labelKey: 'queue.item.priority.low', cls: 'text-secondary' };
  return { labelKey: 'queue.item.priority.normal', cls: 'text-secondary' };
}

function SourceIcon({
  source,
  size = 12,
  className = 'w-3 h-3 shrink-0',
}: {
  source: QueueItem['source'];
  size?: number;
  className?: string;
}) {
  switch (source) {
    case 'trigger':
      return <Zap size={size} className={`${className} text-accent`} aria-hidden />;
    case 'upload':
      return <Paperclip size={size} className={`${className} text-secondary`} aria-hidden />;
    default:
      return <User size={size} className={`${className} text-secondary`} aria-hidden />;
  }
}

/**
 * One surface for every queue state — the same recipe as WorkbenchCard and the
 * Workbench "Today" strip. Previously each of the four states had its OWN
 * container: running and blocked carried saturated 3px coloured rails plus
 * tinted borders, queued was a dense bordered strip, and done had no surface at
 * all. State is now carried by a small mark and a quiet label, exactly as the
 * sidebar and the Workbench cards do it.
 */
const CARD =
  'surface-float-static px-4 py-3 ' +
  'flex flex-col gap-1.5';

/** Quiet metadata line — matches the Workbench card's meta row. */
const META = 'text-micro text-secondary';

/** State marker: a still 6px dot. Replaces the coloured rails. */
function StateDot({ tone }: { tone: string }) {
  return <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${tone}`} aria-hidden="true" />;
}

/** Running: the session column's green spinner (`.session-spin`, index.css),
 *  10px drawn in the 6px dot's box (negative margins), so the row's layout is
 *  the same as the still dots'. */
function RunningMark() {
  return (
    <span
      data-testid="queue-item-running-spin"
      aria-hidden="true"
      className="session-spin"
      style={{ width: 10, height: 10, margin: -2 }}
    />
  );
}

function SourceChip({ source }: { source: QueueItem['source'] }) {
  const t = useT();
  const labelKey =
    source === 'trigger'
      ? 'queue.item.source.agent'
      : source === 'upload'
        ? 'queue.item.source.attached'
        : 'queue.item.source.you';
  return (
    <span className={`inline-flex shrink-0 items-center gap-1 ${META}`}>
      <SourceIcon source={source} size={10} className="w-2.5 h-2.5 shrink-0" />
      {t(labelKey)}
    </span>
  );
}

/**
 * Spec 079 — the worker the user assigned to run this item. Drawn only when
 * one was chosen: an unassigned item is run by Orbital, which is the norm and
 * needs no mark. The avatar falls back to a monogram badge for a slug whose
 * agent has since been uninstalled, so a stale choice stays visible rather than
 * silently reading as "Orbital runs it".
 */
function AgentChip({ item }: { item: QueueItem }) {
  const t = useT();
  if (!item.agent) return null;
  return (
    <span
      className="inline-flex shrink-0 items-center"
      title={t('queue.item.agent.chip', { name: item.agent })}
      data-testid={`queue-item-agent-${item.id}`}
    >
      <MessageAvatar variant="agent" agentHandle={item.agent} />
    </span>
  );
}

/** Last path segment of a workspace-relative file ref. */
function basename(ref: string): string {
  const parts = ref.replace(/\\/g, '/').split('/');
  return parts[parts.length - 1] || ref;
}

/**
 * Attached filenames, so an item composed with files shows what it carries.
 * Paths are backend data — rendered verbatim, never translated.
 */
/** The item's words: its pasted texts (QueueComposer appends them as
 *  `<pasted_text>` blocks) show as chips, not as text. */
function itemText(item: QueueItem): string {
  return splitPastedBlocks(item.content).head;
}

function AttachedFiles({ item }: { item: QueueItem }) {
  const refs = item.file_refs ?? [];
  const pasted = splitPastedBlocks(item.content).pasted;
  return (
    <>
      {refs.length > 0 && (
        <div
          className={`flex flex-wrap items-center gap-x-2 gap-y-0.5 ${META}`}
          data-testid="queue-item-file-refs"
        >
          <Paperclip size={10} className="w-2.5 h-2.5 shrink-0" aria-hidden="true" />
          {refs.map((ref) => (
            <span key={ref} className="truncate max-w-[180px]" title={ref}>
              {basename(ref)}
            </span>
          ))}
        </div>
      )}
      <PastedChips pasted={pasted} />
    </>
  );
}

function PastedChips({ pasted }: { pasted: string[] }) {
  if (pasted.length === 0) return null;
  return (
    <div className="flex flex-wrap gap-2" data-testid="queue-item-pasted">
      {pasted.map((p, i) => (
        <AttachmentChip key={i} filename="" mime="text/plain" size={pastedByteSize(p)} pastedText={p} />
      ))}
    </div>
  );
}

function TriggerOrigin({ item }: { item: QueueItem }) {
  const t = useT();
  if (!isTriggerItem(item)) return null;
  return (
    <div className={`flex items-center gap-1 ${META}`} data-testid="queue-item-trigger-origin">
      <Zap size={12} className="w-3 h-3 shrink-0 text-muted" aria-hidden="true" />
      <span>{t('queue.item.from', { name: item.trigger_name ?? t('queue.item.automation') })}</span>
    </div>
  );
}

function InterruptedNote({ item }: { item: QueueItem }) {
  const t = useT();
  if (item.interrupted_count <= 0) return null;
  return (
    <p className="text-micro text-warning">
      {t('queue.item.interrupted', { n: item.interrupted_count })}
    </p>
  );
}

function RemoveButton({
  item,
  onRemove,
}: {
  item: QueueItem;
  onRemove?: (itemId: string) => void;
}) {
  const t = useT();
  if (!onRemove) return null;
  // LOCKED BEHAVIOR: a running item's delete control stays rendered but
  // DISABLED until the item idles — it is not a stop-first popup, just a
  // disabled button. The user can only remove an item once it is no longer
  // running (queued / blocked / done).
  const running = item.state === 'running';
  return (
    <button
      onClick={() => onRemove(item.id)}
      disabled={running}
      aria-disabled={running}
      aria-label={t('queue.item.removeAria')}
      title={running ? t('queue.item.removeBlockedTitle') : undefined}
      className={
        running
          ? 'text-secondary/40 shrink-0 p-1 -m-1 rounded cursor-not-allowed'
          : 'text-secondary hover:text-error shrink-0 p-1 -m-1 rounded transition-colors'
      }
    >
      <X size={14} className="w-3.5 h-3.5" />
    </button>
  );
}

/** Common root: every state must carry the testid + data-state for the test suite. */
function Shell({
  item,
  className,
  children,
}: {
  item: QueueItem;
  className: string;
  children: React.ReactNode;
}) {
  return (
    <div className={className} data-testid={`queue-item-${item.id}`} data-state={item.state}>
      {children}
    </div>
  );
}

/** Running — the green working spinner, started-at, and source chip. */
function RunningCard({
  item,
  onRemove,
}: {
  item: QueueItem;
  onRemove?: (itemId: string) => void;
}) {
  const t = useT();
  const startedAt = item.attempts.length ? item.attempts[item.attempts.length - 1].started_at : null;
  const started = formatTime(startedAt);
  return (
    <Shell item={item} className={CARD}>
      <div className="flex items-center gap-2">
        <RunningMark />
        <span className="text-micro font-medium text-secondary">{t('queue.item.running')}</span>
        {started && (
          <span className={`font-mono tabular-nums ${META}`}>
            {t('queue.item.started', { time: started })}
          </span>
        )}
        <div className="flex-1" />
        <AgentChip item={item} />
        <SourceChip source={item.source} />
        {/* Disabled until the item idles — see RemoveButton's LOCKED BEHAVIOR note. */}
        <RemoveButton item={item} onRemove={onRemove} />
      </div>
      <p className="text-body text-primary whitespace-pre-wrap break-words">{itemText(item)}</p>
      <AttachedFiles item={item} />
      <TriggerOrigin item={item} />
      <InterruptedNote item={item} />
    </Shell>
  );
}

/** Queued — dense grid row on a white panel: #, source, content, priority, time, remove. */
function QueuedRow({
  item,
  index,
  onRemove,
}: {
  item: QueueItem;
  index?: number;
  onRemove?: (itemId: string) => void;
}) {
  const t = useT();
  const pri = priorityMeta(item.priority);
  const added = formatTime(item.created_at);
  return (
    <Shell item={item} className={CARD}>
      <div className="flex items-center gap-2.5">
        {index != null && (
          <span className={`w-4 shrink-0 text-right font-mono tabular-nums ${META}`}>{index}</span>
        )}
        <StateDot tone="bg-idle" />
        <span className="min-w-0 flex-1 truncate text-body text-primary">{itemText(item)}</span>
        <AgentChip item={item} />
        <span className={`shrink-0 text-micro ${pri.cls}`}>{t(pri.labelKey)}</span>
        {added && <span className={`shrink-0 font-mono tabular-nums ${META}`}>{added}</span>}
        <RemoveButton item={item} onRemove={onRemove} />
      </div>
      <AttachedFiles item={item} />
      <TriggerOrigin item={item} />
      <InterruptedNote item={item} />
    </Shell>
  );
}

/** Blocked / "Needs Attention" — warning-railed row with a "needs you" pill + reason. */
function BlockedRow({
  item,
  onRemove,
}: {
  item: QueueItem;
  onRemove?: (itemId: string) => void;
}) {
  const t = useT();
  const latest = item.attempts.length ? item.attempts[item.attempts.length - 1] : null;
  return (
    <Shell item={item} className={CARD}>
      <div className="flex items-center gap-2.5">
        <StateDot tone="bg-warning-text" />
        <span className="min-w-0 flex-1 break-words text-body text-primary">{itemText(item)}</span>
        <AgentChip item={item} />
        <span className="shrink-0 text-micro font-medium text-warning">
          {t('queue.item.needsYou')}
        </span>
        <RemoveButton item={item} onRemove={onRemove} />
      </div>
      {latest && (latest.block_reason || latest.block_reason_code) && (
        <p className="text-micro text-warning">{blockReasonText(latest, t)}</p>
      )}
      <AttachedFiles item={item} />
      <TriggerOrigin item={item} />
      <InterruptedNote item={item} />
    </Shell>
  );
}

/** Completed — flat row (no card/fill): green check, content, "→ summary", when. */
function DoneRow({
  item,
  onRemove,
}: {
  item: QueueItem;
  onRemove?: (itemId: string) => void;
}) {
  const latest = item.attempts.length ? item.attempts[item.attempts.length - 1] : null;
  const when = formatTime(latest?.ended_at ?? item.created_at);
  return (
    // Same surface, dialled down: a completed item is history, so the border
    // lightens and the content drops to secondary. A long done-list therefore
    // recedes instead of stacking full-weight cards.
    <Shell item={item} className={`${CARD} border-border/40`}>
      <div className="flex items-center gap-2.5">
        <CheckCheck size={14} className="w-3.5 h-3.5 shrink-0 text-success/70" aria-hidden />
        <div className="min-w-0 flex-1">
          <div className="truncate text-body text-secondary">{itemText(item)}</div>
          {latest?.summary && (
            <div className={`truncate ${META}`}>
              <span aria-hidden>→ </span>
              <span>{latest.summary}</span>
            </div>
          )}
        </div>
        <AgentChip item={item} />
        {when && <span className={`shrink-0 font-mono tabular-nums ${META}`}>{when}</span>}
        <RemoveButton item={item} onRemove={onRemove} />
      </div>
      <AttachedFiles item={item} />
      <TriggerOrigin item={item} />
    </Shell>
  );
}

export default function QueueItemCard({ item, index, onRemove }: QueueItemCardProps) {
  switch (item.state) {
    case 'running':
      return <RunningCard item={item} onRemove={onRemove} />;
    case 'done':
      return <DoneRow item={item} onRemove={onRemove} />;
    case 'blocked':
      return <BlockedRow item={item} onRemove={onRemove} />;
    case 'queued':
    default:
      return <QueuedRow item={item} index={index} onRemove={onRemove} />;
  }
}
