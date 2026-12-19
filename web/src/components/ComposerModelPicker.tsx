// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The composer's model picker (layout 2b, 2026-11-29): the right side of the
 * control row, provider mark + model name, opening upward.
 *
 * It is spec 149's model + thinking choice, moved out of the pin menu (where
 * it was a second line on each row) onto its own control for whoever the
 * composer talks to:
 *
 *  - Orbital: the project's credential card — the same project PUT Project
 *    Settings makes; Default follows the global default card.
 *  - A worker: that worker's model and thinking for this conversation (the
 *    project's pick before the first session exists, 1125), from the
 *    existing `/settings/sub-agents` + `sub-agent-params` data.
 *  - A worker with no model choice in Orbital (DSH) gets no picker at all.
 *
 * A model or card pick applies and closes; a thinking pick applies and stays
 * open (the two are often chosen together). A failed save keeps the menu open
 * and says so. The scope sentence ("applies to this project") is the menu's
 * hover title, not on-screen text.
 */

import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Check, ChevronDown } from 'lucide-react';
import ProviderLogo from './connect/ProviderLogo';
import {
  labelFor,
  modelLineText,
  type ParamsPatch,
  type WorkerModelInfo,
} from '../hooks/useConversationModels';
import { useT } from '../i18n/useT';
import type { StringKey } from '../i18n/strings';
import { COMPOSER_DD_SHRINK } from './composerControls';

type T = ReturnType<typeof useT>;

/** The thinking levels Orbital has words for (zh: 低 / 中 / 高 / 极高 / 最高;
 *  en keeps the agents' own words). Any other level shows as the agent
 *  names it. */
const THINKING_KEY: Record<string, StringKey> = {
  low: 'composer.thinking.low',
  medium: 'composer.thinking.medium',
  high: 'composer.thinking.high',
  xhigh: 'composer.thinking.xhigh',
  max: 'composer.thinking.max',
};

export function thinkingLabel(level: string, t: T): string {
  return Object.hasOwn(THINKING_KEY, level) ? t(THINKING_KEY[level]) : level;
}

/** What the composer hands the picker (spec 149's PinModels, renamed). */
export interface ComposerModels {
  /** Per worker slug; a worker missing here gets no picker. */
  workers: Record<string, WorkerModelInfo>;
  /** Set / clear (null) a worker's model or thinking; resolves false on
   *  failure. Before the project has a session the pick is the project's,
   *  which the first send's session starts on (1125). */
  onWorkerChange: (slug: string, patch: ParamsPatch) => Promise<boolean>;
  /** Orbital: the project's credential card. Absent = no picker for Orbital. */
  manager?: {
    cards: Array<{ id: string; name: string; provider?: string }>;
    /** The project's `card_id`; null follows the global default card. */
    cardId: string | null;
    /** The global default card's name, for "Default (…)". */
    defaultName: string | null;
    /** The global default card's provider, for its mark. */
    defaultProvider?: string | null;
    onChange: (cardId: string | null) => Promise<boolean>;
  };
  /** The menu opened: re-read the choices and this conversation's picks. */
  onMenuOpen?: () => void;
}

/**
 * A worker's model is its vendor's: the provider mark beside the model name.
 * Only where the vendor is fixed; any other worker shows the name alone.
 */
const WORKER_PROVIDER: Record<string, string> = {
  'claude-code': 'anthropic',
  codex: 'openai',
};

// ---------------------------------------------------------------------------
// Panels (spec 149; were the side card's model state in PinTargetSelect)
// ---------------------------------------------------------------------------

function Option({ checked, onClick, testId, lead, children }: {
  checked: boolean; onClick: () => void; testId: string; lead?: ReactNode; children: ReactNode;
}) {
  return (
    <button
      type="button"
      role="radio"
      aria-checked={checked}
      data-testid={testId}
      onClick={onClick}
      className="flex w-full min-w-0 items-center gap-2.5 rounded-md px-2.5 py-1.5 text-left text-body text-primary
                 hover:bg-card-hover/50 focus-visible:outline-none focus-visible:bg-card-hover/50 max-md:min-h-[44px]"
    >
      {lead}
      <span className="flex min-w-0 flex-1 flex-wrap items-baseline gap-x-1">{children}</span>
      <span aria-hidden className="grid w-3.5 shrink-0 place-items-center text-accent">
        {checked && <Check size={14} strokeWidth={2.2} />}
      </span>
    </button>
  );
}

function Section({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-col">
      <span className="px-2.5 pb-1 pt-1.5 text-micro font-medium text-secondary">{label}</span>
      {children}
    </div>
  );
}

function SaveError({ t }: { t: T }) {
  return (
    <p role="alert" data-testid="pin-model-error" className="m-0 px-2.5 pb-1 pt-1.5 text-micro text-error-text">
      {t('pinAgent.model.saveFailed')}
    </p>
  );
}

/** A long id (MiniMax's `m:minimax:MiniMax-M3:v:thinking`) wraps, never
 *  truncates — at its `:` / `/` separators first, anywhere only as a last resort. */
const VALUE_TEXT = 'min-w-0 [overflow-wrap:anywhere]';

function breakable(text: string): ReactNode {
  const parts = text.split(/(?<=[:/])/);
  return parts.length < 2 ? text : parts.map((p, i) => (
    <span key={i}>{p}{i < parts.length - 1 && <wbr />}</span>
  ));
}

/** Above this many listed models the panel gets a search field (Pi with an
 *  OpenRouter key lists ~380; Codex, Claude, Kimi list a handful). */
export const MODEL_SEARCH_THRESHOLD = 12;

/** Case-insensitive substring match on label and value; the selected model
 *  stays first while a query filters, even when it does not match. */
export function filterModels(
  listed: { value: string; label: string }[],
  query: string,
  selected: string | null,
): { value: string; label: string }[] {
  const q = query.trim().toLowerCase();
  if (!q) return listed;
  const hits = listed.filter((m) =>
    m.label.toLowerCase().includes(q) || m.value.toLowerCase().includes(q));
  const sel = selected === null ? undefined : listed.find((m) => m.value === selected);
  return sel ? [sel, ...hits.filter((m) => m !== sel)] : hits;
}

/** The long list's search field. The filter follows the field only outside
 *  an IME composition (zh pinyin), and Esc clears a query before it reaches
 *  the menu's own Esc (panel back to usage, then close). */
function ModelSearch({ onQuery, t }: { onQuery: (q: string) => void; t: T }) {
  const [text, setText] = useState('');
  const composing = useRef(false);
  const inputRef = useRef<HTMLInputElement>(null);
  useEffect(() => {
    // Desktop: typing goes straight into the field. A phone keeps its
    // keyboard down until the field is tapped.
    if (typeof window.matchMedia === 'function'
      && window.matchMedia('(min-width: 768px)').matches) {
      inputRef.current?.focus({ preventScroll: true });
    }
    // The side card sits bottom-aligned with the menu: as a query shortens
    // the list it would shrink and pull the field down under the typing.
    // Hold the height it opened with.
    const card = inputRef.current?.closest<HTMLElement>('[data-model-card]');
    if (!card) return;
    card.style.minHeight = `${card.offsetHeight}px`;
    return () => { card.style.minHeight = ''; };
  }, []);
  return (
    <div className="sticky top-0 z-10 bg-[var(--float-layer)] px-2 py-1">
      <input
        ref={inputRef}
        type="search"
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          if (!composing.current && !(e.nativeEvent as InputEvent).isComposing) onQuery(e.target.value);
        }}
        onCompositionStart={() => { composing.current = true; }}
        onCompositionEnd={(e) => {
          composing.current = false;
          onQuery(e.currentTarget.value);
        }}
        onKeyDown={(e) => {
          if (e.key !== 'Escape' || composing.current || e.nativeEvent.isComposing) return;
          if (text !== '') {
            e.stopPropagation();
            setText('');
            onQuery('');
          }
        }}
        placeholder={t('pinAgent.model.search')}
        aria-label={t('pinAgent.model.search')}
        spellCheck={false}
        autoComplete="off"
        data-testid="pin-model-search"
        className="w-full min-w-0 rounded-md border border-border bg-card px-2 py-1 text-body text-primary
                   placeholder:text-muted focus:border-accent focus:outline-none max-md:text-base
                   [&::-webkit-search-cancel-button]:hidden"
      />
    </div>
  );
}

function WorkerPanel({ info, onModel, onEffort, error, t }: {
  info: WorkerModelInfo;
  onModel: (patch: ParamsPatch) => void;
  onEffort: (patch: ParamsPatch) => void;
  error: boolean;
  t: T;
}) {
  const settingsLabel = info.settingsModel ? labelFor(info, info.settingsModel) : null;
  const defaultSuffix = settingsLabel ? t('pinAgent.model.defaultValue', { value: settingsLabel }) : null;
  const level = info.effort ?? info.settingsEffort;
  const [query, setQuery] = useState('');
  const provider = WORKER_PROVIDER[info.slug];
  const mark = provider ? <ProviderLogo id={provider} size={16} /> : undefined;
  // A pick the list no longer offers still shows, checked.
  const listed = info.models
    ? (info.model && !info.models.some((m) => m.value === info.model)
      ? [...info.models, { value: info.model, label: info.model }]
      : info.models)
    : null;
  const searchable = listed !== null && listed.length > MODEL_SEARCH_THRESHOLD;
  const shown = listed && searchable ? filterModels(listed, query, info.model) : listed;
  return (
    <div className="flex flex-col gap-1" data-testid={`pin-model-panel-${info.slug}`}>
      <Section label={t('pinAgent.model.section.model')}>
        {searchable && <ModelSearch onQuery={setQuery} t={t} />}
        <div role="radiogroup" aria-label={t('pinAgent.model.section.model')}>
          <Option
            checked={info.model === null}
            onClick={() => onModel({ model: null })}
            testId="pin-model-opt-default"
            lead={mark}
          >
            <span className="shrink-0">{t('pinAgent.model.default')}</span>
            {defaultSuffix && (
              // One line: a long default name ends in an ellipsis; the full
              // name is on hover.
              <span
                className="min-w-0 truncate text-secondary"
                title={defaultSuffix}
                data-testid="pin-model-default-value"
              >
                {defaultSuffix}
              </span>
            )}
          </Option>
          {shown
            ? shown.map((m) => (
                <Option
                  key={m.value}
                  checked={info.model === m.value}
                  onClick={() => onModel({ model: m.value })}
                  testId={`pin-model-opt-${m.value}`}
                  lead={mark}
                >
                  <span className={VALUE_TEXT}>{breakable(m.label)}</span>
                </Option>
              ))
            : <FreeTextModel key={info.slug} info={info} onChange={onModel} t={t} />}
        </div>
      </Section>
      {info.levels && info.levels.length > 0 && (
        <Section label={t('pinAgent.model.section.thinking')}>
          <div
            role="radiogroup"
            aria-label={t('pinAgent.model.section.thinking')}
            className="mx-2 mb-1 flex gap-0.5 rounded-lg bg-nav p-0.5"
          >
            {info.levels.map((l) => (
              <button
                key={l}
                type="button"
                role="radio"
                aria-checked={level === l}
                data-testid={`pin-model-level-${l}`}
                // Picking the Settings level (or the current pick again)
                // clears the override: the conversation follows Settings.
                onClick={() => onEffort({
                  effort: l === info.effort || l === info.settingsEffort ? null : l,
                })}
                className={`flex-auto whitespace-nowrap rounded-md px-1 py-1 text-micro font-medium transition-colors duration-150 max-md:min-h-[36px] ${
                  level === l
                    ? 'bg-segment-on text-segment-on-text shadow-[0_1px_2px_rgb(0_0_0/0.06)]'
                    : 'text-secondary hover:text-primary'
                }`}
              >
                {thinkingLabel(l, t)}
              </button>
            ))}
          </div>
        </Section>
      )}
      {error && <SaveError t={t} />}
    </div>
  );
}

/** Free-text agents (MiniMax, Pi, Cursor…): Default, or a typed model id,
 *  applied on Enter or when the field loses focus. */
function FreeTextModel({ info, onChange, t }: {
  info: WorkerModelInfo; onChange: (patch: ParamsPatch) => void; t: T;
}) {
  const [draft, setDraft] = useState(info.model ?? '');
  const inputRef = useRef<HTMLInputElement>(null);
  const commit = () => {
    const v = draft.trim();
    if (v !== (info.model ?? '')) onChange({ model: v || null });
  };
  const custom = info.model !== null;
  return (
    <div
      className="flex w-full min-w-0 items-center gap-2.5 rounded-md px-2.5 py-1 text-body max-md:min-h-[44px]"
      data-testid="pin-model-opt-other"
    >
      <input
        ref={inputRef}
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === 'Enter') { e.preventDefault(); commit(); }
        }}
        placeholder={t('pinAgent.model.other')}
        aria-label={t('pinAgent.model.other')}
        spellCheck={false}
        data-testid="pin-model-other-input"
        className="min-w-0 flex-1 rounded-md border border-border bg-card px-2 py-1 text-body text-primary
                   placeholder:text-muted focus:border-accent focus:outline-none max-md:text-base"
      />
      <span aria-hidden className="grid w-3.5 shrink-0 place-items-center text-accent">
        {custom && <Check size={14} strokeWidth={2.2} />}
      </span>
    </div>
  );
}

function ManagerPanel({ manager, onChange, error, t }: {
  manager: NonNullable<ComposerModels['manager']>;
  onChange: (cardId: string | null) => void;
  error: boolean;
  t: T;
}) {
  const mark = (provider?: string | null, name?: string) =>
    provider ? <ProviderLogo id={provider} name={name} size={16} /> : undefined;
  return (
    <div className="flex flex-col gap-1" data-testid="pin-model-panel-orbital">
      <div role="radiogroup" aria-label={t('pinAgent.model.section.provider')}>
        <Option
          checked={manager.cardId === null}
          onClick={() => onChange(null)}
          testId="pin-model-card-default"
          lead={mark(manager.defaultProvider, manager.defaultName ?? undefined)}
        >
          <span className="shrink-0">{t('pinAgent.model.default')}</span>
          {manager.defaultName && (
            <span className={`${VALUE_TEXT} text-secondary`}>
              {t('pinAgent.model.defaultValue', { value: manager.defaultName })}
            </span>
          )}
        </Option>
        {manager.cards.map((c) => (
          <Option
            key={c.id}
            checked={manager.cardId === c.id}
            onClick={() => onChange(c.id)}
            testId={`pin-model-card-${c.id}`}
            lead={mark(c.provider, c.name)}
          >
            <span className={VALUE_TEXT}>{c.name}</span>
          </Option>
        ))}
      </div>
      {error && <SaveError t={t} />}
    </div>
  );
}

// ---------------------------------------------------------------------------
// The control
// ---------------------------------------------------------------------------

/** What the control shows for `target`: the model's name, its provider mark
 *  and who it belongs to. Null when the target has no model choice in
 *  Orbital (DSH) — then there is no picker anywhere. */
export function composerModelSummary(
  target: string | null,
  targetName: string | null | undefined,
  models: ComposerModels,
  t: T,
): { text: string; provider: string | null | undefined; providerName: string | undefined; agentName: string } | null {
  const manager = target === null ? models.manager : undefined;
  const info = target !== null ? models.workers[target] : undefined;
  if (!manager && !info) return null;
  let text: string;
  let provider: string | null | undefined;
  let providerName: string | undefined;
  if (manager) {
    const card = manager.cardId === null ? null : manager.cards.find((c) => c.id === manager.cardId);
    text = (card ? card.name : manager.defaultName) ?? t('pinAgent.model.default');
    provider = card ? card.provider : manager.defaultProvider;
    providerName = text;
  } else {
    text = modelLineText(info!, t('pinAgent.model.default'), (l) => thinkingLabel(l, t));
    provider = WORKER_PROVIDER[info!.slug];
  }
  const agentName = target === null ? t('pinAgent.orbital') : (targetName ?? target);
  return { text, provider, providerName, agentName };
}

/**
 * The choices for `target` (Orbital's cards, or a worker's model and
 * thinking), with their save handling: a model or card pick applies and
 * calls `onClose` once it saved; a thinking pick applies and stays; a failed
 * save stays and says so. The pill's menu and the phone's `+` menu
 * (ComposerPhoneMenu) both render this; mounted only while shown, so a
 * reopen starts without the old error.
 */
export function ComposerModelChoices({ target, models, onClose }: {
  target: string | null;
  models: ComposerModels;
  onClose: () => void;
}) {
  const t = useT();
  const [error, setError] = useState(false);
  const manager = target === null ? models.manager : undefined;
  const info = target !== null ? models.workers[target] : undefined;
  /** Apply a pick; `close` once it saved. A failure keeps the menu open. */
  const apply = (save: Promise<boolean> | undefined, close: boolean) => {
    setError(false);
    void save?.then((ok) => {
      if (!ok) setError(true);
      else if (close) onClose();
    });
  };
  if (manager) {
    return (
      <ManagerPanel
        manager={manager}
        onChange={(cardId) => apply(manager.onChange(cardId), true)}
        error={error}
        t={t}
      />
    );
  }
  if (!info) return null;
  return (
    <WorkerPanel
      info={info}
      onModel={(patch) => apply(models.onWorkerChange(info.slug, patch), true)}
      onEffort={(patch) => apply(models.onWorkerChange(info.slug, patch), false)}
      error={error}
      t={t}
    />
  );
}

interface ComposerModelPickerProps {
  /** Who the composer talks to: a worker slug, or null for Orbital. */
  target: string | null;
  /** The target's display name, for the accessible label. */
  targetName?: string | null;
  models: ComposerModels;
}

export default function ComposerModelPicker({ target, targetName, models }: ComposerModelPickerProps) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !e.composedPath().includes(rootRef.current)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  // A different target is a different menu.
  useEffect(() => { setOpen(false); }, [target]);

  const summary = composerModelSummary(target, targetName, models, t);
  if (!summary) return null;
  const { text, provider, providerName, agentName } = summary;
  const isManager = target === null;

  const toggle = () => {
    if (!open) models.onMenuOpen?.();
    setOpen(!open);
  };

  return (
    <div ref={rootRef} className="relative flex min-w-0 shrink">
      <button
        type="button"
        data-testid="composer-model"
        onClick={toggle}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label={`${t('pinAgent.model.aria', { agent: agentName })}: ${text}`}
        // The model's name truncates, and hides on a narrow composer.
        data-tip={open ? undefined : text}
        data-tip-side="top"
        className={`${COMPOSER_DD_SHRINK} ${open ? 'is-open' : ''}`}
      >
        {provider && (
          <span data-testid="composer-model-logo" className="flex shrink-0">
            <ProviderLogo id={provider} name={providerName} size={15} />
          </span>
        )}
        <span className="min-w-0 truncate">{text}</span>
        <ChevronDown size={12} aria-hidden="true" className="shrink-0 text-muted" />
      </button>
      {open && (
        <div
          role="dialog"
          aria-label={t('pinAgent.model.aria', { agent: agentName })}
          data-testid="composer-model-menu"
          data-model-card
          title={t(isManager ? 'pinAgent.model.scope.manager' : 'pinAgent.model.scope.worker')}
          className="surface-float-pop absolute bottom-full right-0 z-50 mb-2 flex w-[280px] max-w-[calc(100vw-2rem)]
                     max-h-[calc(100dvh-7rem)] flex-col overflow-y-auto p-1 text-left"
        >
          <ComposerModelChoices target={target} models={models} onClose={() => setOpen(false)} />
        </div>
      )}
    </div>
  );
}
