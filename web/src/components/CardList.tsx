// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The credential-card list. ONE component for both places a card is chosen.
 *
 * Spec 082 shipped two different designs for the same object: Global Settings
 * got a rich list with four per-row actions, project settings got a plain
 * <select>. Same card, two mental models, and from the project side you could
 * not test, edit or delete anything.
 *
 * This is the single design, used by both:
 *
 *   - Choosing IS selecting. Clicking a card selects it and the selected card
 *     is highlighted. That replaces the global list's "Set default" button and
 *     the project dropdown's value — in `global` mode the selection is the
 *     default card, in `project` mode it is the card that project runs on.
 *   - Exactly three actions per card: test connection, edit, delete. Nothing
 *     else. Anything list-level (Add, one-click sign-in) belongs to the parent,
 *     above the list.
 *   - `project` mode adds one leading tile, "Global default", which is
 *     `card_id: null` — a reference to whatever the default is at run time,
 *     not a copy of its id.
 *
 * The three actions live here rather than in each parent so the two surfaces
 * cannot drift: a card behaves identically wherever it is shown.
 *
 * The AGENT_OS_API_KEY card is `read_only`. It cannot be edited, deleted, or
 * deselected while the variable is set, so it renders inert with its badge
 * rather than showing three dead controls.
 */
import { useEffect, useMemo, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  Activity,
  Check,
  CircleAlert,
  CircleCheck,
  CircleDashed,
  Loader2,
  Plus,
  SquarePen,
  Trash,
  X,
  ICON_STROKE_STRONG,
} from './icons';
import type {
  CardDeleteResponse,
  CardMutationResponse,
  CredentialCard,
  ProviderRegistry,
} from '../types';
import { api } from '../config';
import { cardHealth } from '../utils/cardHealth';
import { codedErrorOf } from '../utils/providerError';
import type { StringKey } from '../i18n/strings';
import type { CardHealth } from '../utils/cardHealth';
import { useT, translate } from '../i18n/useT';
import { useLocale } from '../i18n/LocaleContext';
import ConnectPanel from './connect/ConnectPanel';
import { useCatalog } from './connect/useCatalog';
import ProviderLogo from './connect/ProviderLogo';
import { CHATGPT, hasRegions } from './connect/providerMeta';

/** Card-route refusals a user can reach from the list, in the UI language. */
const CARD_ERROR_KEY: Record<string, StringKey> = {
  card_is_default: 'cards.error.card_is_default',
  card_not_found: 'cards.error.card_not_found',
};

/**
 * Provider display names, fetched once per page load and shared by every
 * mount. Both surfaces render the same list, so neither may show a raw
 * registry key where the other shows a display name — and threading the
 * registry down as a prop from two unrelated parents is exactly how that
 * drift starts. The caller may still pass `providers` to skip the fetch.
 */
let registryCache: ProviderRegistry | null = null;
let registryInFlight: Promise<ProviderRegistry> | null = null;

function useProviderRegistry(supplied?: ProviderRegistry): ProviderRegistry {
  const [registry, setRegistry] = useState<ProviderRegistry>(
    supplied ?? registryCache ?? {},
  );
  useEffect(() => {
    if (supplied || registryCache) return;
    let cancelled = false;
    registryInFlight =
      registryInFlight ?? api<ProviderRegistry>('/api/v2/providers').catch(() => ({}));
    void registryInFlight.then((data) => {
      registryCache = data;
      if (!cancelled) setRegistry(data);
    });
    return () => {
      cancelled = true;
    };
  }, [supplied]);
  return supplied ?? registry;
}

/** Sentinel for the "follow the global default" tile. */
export const GLOBAL_DEFAULT_VALUE = '__global_default__';

/** A row's in-flight action, so only that row spins. */
type BusyKind = 'select' | 'test' | 'delete';

export interface CardListProps {
  cards: CredentialCard[];
  /** The EFFECTIVE default id ('env' while AGENT_OS_API_KEY is set). */
  defaultCardId: string | null;
  /**
   * `global`  — selection sets the default card (the daemon call is made here).
   * `project` — selection is the caller's `value`; `onChange` owns persistence.
   */
  mode: 'global' | 'project';
  /** project mode: the referenced card id; null = follow the global default. */
  value?: string | null;
  /** project mode: called with the new card id, or null for global default. */
  onChange?: (cardId: string | null) => void;
  /** Re-read after a mutation (delete, or a default change). */
  onRefresh: () => Promise<void> | void;
  /** Splice one card in place after a test/edit, without a round trip. */
  onCardUpdated: (card: CredentialCard) => void;
  providers?: ProviderRegistry;
  loading?: boolean;
  /** Render the "Add provider" button under the list. Global Settings draws
   *  its own above the list alongside one-click sign-in. */
  showAdd?: boolean;
  'data-testid'?: string;
}

export default function CardList({
  cards,
  defaultCardId,
  mode,
  value,
  onChange,
  onRefresh,
  onCardUpdated,
  providers,
  loading,
  showAdd,
  'data-testid': testId = 'card-list',
}: CardListProps) {
  const t = useT();
  const { locale } = useLocale();
  const tr = useMemo(
    () => (key: Parameters<typeof t>[0], vars?: Parameters<typeof t>[1]) =>
      translate(locale, key, vars),
    [locale],
  );

  const registry = useProviderRegistry(providers);
  const [busy, setBusy] = useState<{ id: string; kind: BusyKind } | null>(null);
  const [rowError, setRowError] = useState<{ id: string; message: string } | null>(null);
  const [rowNote, setRowNote] = useState<{ id: string; message: string } | null>(null);
  const [editing, setEditing] = useState<CredentialCard | null>(null);
  const [adding, setAdding] = useState(false);
  /** "Sign in again" on a revoked sign-in row: the edit dialog, signing in. */
  const [resigning, setResigning] = useState(false);
  const catalog = useCatalog();

  function errorText(err: unknown): string {
    // Card routes answer {code, message}: show the catalog line for a code
    // the user can hit here, else the daemon's sentence — never the JSON.
    const coded = codedErrorOf(err);
    if (coded) {
      const key = CARD_ERROR_KEY[coded.code];
      return key ? t(key) : coded.message || t('cards.action.failed');
    }
    return err instanceof Error && err.message ? err.message : t('cards.action.failed');
  }

  function clearRow() {
    setRowError(null);
    setRowNote(null);
  }

  /** Selecting a card. In global mode that is a daemon call; in project mode
   *  the parent persists it with the rest of its settings form. */
  async function select(card: CredentialCard | null) {
    clearRow();
    if (mode === 'project') {
      onChange?.(card ? card.id : null);
      return;
    }
    if (!card || card.id === defaultCardId) return;
    setBusy({ id: card.id, kind: 'select' });
    try {
      const res = await api<{ default_card_id: string | null; applied: boolean }>(
        `/api/v2/settings/cards/${encodeURIComponent(card.id)}/default`,
        { method: 'PUT' },
      );
      // The env card outranks a stored default while AGENT_OS_API_KEY is set:
      // the choice IS recorded, it just is not what runs yet. Saying so beats
      // a click that appears to do nothing.
      if (!res.applied) setRowNote({ id: card.id, message: t('cards.default.envWins') });
      await onRefresh();
    } catch (err: unknown) {
      setRowError({ id: card.id, message: errorText(err) });
    } finally {
      setBusy(null);
    }
  }

  async function testCard(card: CredentialCard) {
    setBusy({ id: card.id, kind: 'test' });
    clearRow();
    try {
      const res = await api<CardMutationResponse>(
        `/api/v2/settings/cards/${encodeURIComponent(card.id)}/test`,
        { method: 'POST' },
      );
      onCardUpdated(res.card);
      // HTTP 200 even for a failed test — the verdict is in the body, and the
      // refreshed card already carries verified_at / last_error for the health
      // line. The note is only the immediate "I just clicked that".
      if (res.test?.ok) {
        setRowNote({ id: card.id, message: res.test.message || t('cards.save.verified') });
      }
    } catch (err: unknown) {
      setRowError({ id: card.id, message: errorText(err) });
    } finally {
      setBusy(null);
    }
  }

  async function deleteCard(card: CredentialCard) {
    // The last provider: there is no default to fall back to. The daemon
    // deletes it and puts the install in keyless mode (the wizard's Skip),
    // so the confirm says what actually follows. Leaving Settings re-reads
    // the project rows, which brings back the "API key required" pill.
    const last = !card.read_only && cards.filter((c) => !c.read_only).length === 1;
    const question = last
      ? t('cards.delete.confirmLast', { name: card.name })
      : t('cards.delete.confirm', { name: card.name });
    if (!confirm(question)) return;
    setBusy({ id: card.id, kind: 'delete' });
    clearRow();
    try {
      const res = await api<CardDeleteResponse>(
        `/api/v2/settings/cards/${encodeURIComponent(card.id)}`,
        { method: 'DELETE' },
      );
      // Deleting a referenced card moves those projects onto the default — the
      // one behaviour worth naming out loud, so they are listed rather than
      // silently repointed.
      if (res.reassigned_projects?.length) {
        setRowNote({
          id: card.id,
          message: t('cards.delete.reassigned', {
            projects: res.reassigned_projects.map((p) => p.name).join(', '),
          }),
        });
      }
      // A project pinned to the card just deleted follows the global default
      // again; keep this surface's own selection honest about that.
      if (mode === 'project' && value === card.id) onChange?.(null);
      await onRefresh();
    } catch (err: unknown) {
      setRowError({ id: card.id, message: errorText(err) });
    } finally {
      setBusy(null);
    }
  }

  const selectedId = mode === 'global' ? defaultCardId : (value ?? null);
  const defaultCard = cards.find((c) => c.id === defaultCardId);
  // A pinned id with no matching card is one deleted out from under this
  // referrer. The daemon repoints on delete, but a stale render must not
  // silently look like "global default".
  const dangling = mode === 'project' && !!value && !cards.some((c) => c.id === value);

  if (loading) {
    return (
      <div className="flex items-center gap-2 text-body text-secondary py-4">
        <Loader2 size={16} className="w-4 h-4 animate-spin" />
        {t('llm.loading')}
      </div>
    );
  }

  if (cards.length === 0) {
    return (
      <div data-testid={testId}>
        <p className="text-body text-secondary italic py-2" data-testid={`${testId}-empty`}>
          {mode === 'global' ? t('cards.empty') : t('cards.picker.empty')}
        </p>
        {showAdd && <AddButton onClick={() => setAdding(true)} label={t('cards.add')} />}
        {adding && (
          <CardFormModal
            card={null}
            onClose={() => setAdding(false)}
            onRemoved={() => { void onRefresh(); }}
            onSaved={(res) => {
              onCardUpdated(res.card);
              void onRefresh();
            }}
          />
        )}
      </div>
    );
  }

  return (
    <div data-testid={testId}>
      {dangling && (
        <p className="text-caption text-error mb-2" data-testid={`${testId}-dangling`}>
          {t('cards.picker.missing')}
        </p>
      )}

      <ul className="space-y-2" role="radiogroup" aria-label={t('cards.picker.aria')}>
        {/* project mode only: follow whatever the default is at run time. */}
        {mode === 'project' && (
          <li>
            <button
              type="button"
              role="radio"
              aria-checked={selectedId === null && !dangling}
              data-testid={`${testId}-global-default`}
              onClick={() => select(null)}
              className={`w-full text-left surface-float px-3 py-2.5 ${
                selectedId === null && !dangling
                  ? 'bg-accent/5 ring-1 ring-accent/30'
                  : ''
              }`}
            >
              <span className="flex items-center gap-2">
                <SelectionDot selected={selectedId === null && !dangling} />
                <span className="text-body font-medium text-primary">
                  {defaultCard
                    ? t('cards.picker.globalDefaultNamed', { name: defaultCard.name })
                    : t('cards.picker.globalDefaultNone')}
                </span>
              </span>
              <span className="block text-caption text-secondary mt-1 pl-6">
                {t('cards.select.globalDefaultHint')}
              </span>
            </button>
          </li>
        )}

        {cards.map((card) => {
          const health = cardHealth(card, tr);
          const providerName = registry[card.provider]?.display_name || card.provider;
          const isSelected = card.id === selectedId && !(mode === 'project' && dangling);
          const rowBusy = busy?.id === card.id ? busy.kind : null;
          const signinRow = card.auth === 'signin' || card.provider === CHATGPT;
          return (
            <li key={card.id} data-testid={`card-row-${card.id}`}>
              <div
                className={`surface-float ${
                  isSelected
                    ? 'bg-accent/5 ring-1 ring-accent/30'
                    : ''
                }`}
              >
                <div className="flex items-start gap-3 px-3 py-2.5">
                  <div className="min-w-0 flex-1">
                  {/* The tile body is the selector. */}
                  <button
                    type="button"
                    role="radio"
                    aria-checked={isSelected}
                    disabled={rowBusy === 'select'}
                    data-testid={`card-select-${card.id}`}
                    onClick={() => select(card)}
                    className="block w-full min-w-0 text-left disabled:cursor-wait"
                  >
                    <span className="flex items-start gap-2">
                      {/* The mark stays beside the name: the chips wrap, not the logo. */}
                      <span className="mt-px shrink-0">
                        {rowBusy === 'select' ? (
                          <Loader2 size={18} className="w-[18px] h-[18px] animate-spin text-accent" />
                        ) : (
                          <ProviderLogo id={card.provider} name={providerName} size={18} />
                        )}
                      </span>
                      <span className="flex min-w-0 flex-1 flex-wrap items-center gap-x-2 gap-y-1">
                      <span className="text-body font-medium text-primary truncate min-w-0">
                        {card.name}
                      </span>
                      <HealthMark health={health} cardId={card.id} />
                      {isSelected && (
                        <span
                          data-testid={`card-selected-${card.id}`}
                          className="shrink-0 inline-flex items-center gap-1 text-micro rounded-full px-2 py-0.5 bg-accent/10 text-accent"
                        >
                          <Check size={12} className="w-3 h-3" />
                          {mode === 'global'
                            ? t('cards.badge.default')
                            : t('cards.badge.inUse')}
                        </span>
                      )}
                      {card.read_only && (
                        <span className="shrink-0 text-micro rounded-full px-2 py-0.5 bg-card border border-border text-secondary">
                          {t('cards.badge.env')}
                        </span>
                      )}
                      {(hasRegions(catalog?.find((p) => p.id === card.provider))
                        || (!catalog && card.region === 'china')) && (
                        <span
                          data-testid={`card-region-${card.id}`}
                          className="shrink-0 text-micro rounded-full px-2 py-0.5 bg-card border border-border text-secondary"
                        >
                          {card.region === 'china' ? t('connect.region.china') : t('connect.region.global')}
                        </span>
                      )}
                      </span>
                    </span>

                    {!signinRow && (
                    <span className="block text-caption text-secondary mt-1 truncate pl-[26px]">
                      {/* A card's default name IS "<Provider> · <model>", so
                          repeating it here was pure noise. Show it only when
                          the card has been renamed and the name no longer
                          says what it runs on. */}
                      {namesItsSetup(card, providerName) ? null : (
                        <>
                          {providerName}
                          {' · '}
                          <span className="font-mono">
                            {card.model || t('cards.needsModel')}
                          </span>
                          {' · '}
                        </>
                      )}
                      {card.key_masked ? (
                        <span className="font-mono">{card.key_masked}</span>
                      ) : (
                        t('cards.noKey')
                      )}
                    </span>
                    )}
                    {signinRow && !card.needs_signin && (
                      <span className="block text-caption text-secondary mt-1 truncate pl-[26px]" data-testid={`card-account-${card.id}`}>
                        {card.account?.email || card.name}
                      </span>
                    )}
                  </button>
                  {/* A sign-in that stopped working: the red mark says why on
                      hover; this is the way back. */}
                  {signinRow && card.needs_signin && (
                    <button
                      type="button"
                      data-testid={`card-resignin-${card.id}`}
                      onClick={() => {
                        clearRow();
                        setResigning(true);
                        setEditing(card);
                      }}
                      className="mt-1 ml-[26px] text-caption font-medium text-accent-text hover:underline max-md:min-h-[44px]"
                    >
                      {t('connect.signin.again')}
                    </button>
                  )}
                  </div>

                  {/* Exactly three actions. Never a fourth. */}
                  <div className="flex items-center gap-1 shrink-0">
                    <IconAction
                      testId={`card-test-${card.id}`}
                      label={t('cards.action.test')}
                      busy={rowBusy === 'test'}
                      onClick={() => testCard(card)}
                    >
                      <Activity size={16} className="w-4 h-4" />
                    </IconAction>
                    <IconAction
                      testId={`card-edit-${card.id}`}
                      label={t('cards.action.edit')}
                      disabled={card.read_only}
                      onClick={() => {
                        clearRow();
                        setEditing(card);
                      }}
                    >
                      <SquarePen size={16} className="w-4 h-4" />
                    </IconAction>
                    <IconAction
                      testId={`card-delete-${card.id}`}
                      label={t('cards.action.delete')}
                      disabled={card.read_only}
                      busy={rowBusy === 'delete'}
                      danger
                      onClick={() => deleteCard(card)}
                    >
                      <Trash size={16} className="w-4 h-4" />
                    </IconAction>
                  </div>
                </div>

                {(rowNote?.id === card.id || rowError?.id === card.id) && (
                  <p
                    data-testid={
                      rowError?.id === card.id ? `card-error-${card.id}` : `card-note-${card.id}`
                    }
                    className={`text-caption px-3 pb-2.5 pl-9 ${
                      rowError?.id === card.id ? 'text-error' : 'text-secondary'
                    }`}
                  >
                    {rowError?.id === card.id ? rowError.message : rowNote?.message}
                  </p>
                )}

              </div>
            </li>
          );
        })}
      </ul>

      {showAdd && (
        <div className="mt-2">
          <AddButton onClick={() => setAdding(true)} label={t('cards.add')} />
        </div>
      )}

      {(editing || adding) && (
        <CardFormModal
          card={editing}
          autoSignIn={resigning}
          onClose={() => {
            setEditing(null);
            setAdding(false);
            setResigning(false);
          }}
          onRemoved={() => { void onRefresh(); }}
          onSaved={(res) => {
            onCardUpdated(res.card);
            // A provider added from a project is a global provider — that is
            // what makes it reusable — and the project that just created it
            // is obviously the one that wants it, so select it here too.
            if (adding && mode === 'project') onChange?.(res.card.id);
            void onRefresh();
          }}
        />
      )}
    </div>
  );
}

/**
 * Health as a symbol, not a sentence.
 *
 * The status line used to spell itself out on every row — "Verified 3m ago",
 * or an entire provider paragraph about credit limits — which made a list of
 * four cards read like a changelog. The state is one of three things, so it
 * is one of three marks, and the words appear on hover for the one card whose
 * words you actually want.
 */
function HealthMark({ health, cardId }: { health: CardHealth; cardId: string }) {
  const Icon =
    health.kind === 'verified'
      ? CircleCheck
      : health.kind === 'error'
        ? CircleAlert
        : CircleDashed;
  const tone =
    health.kind === 'verified'
      ? 'text-success'
      : health.kind === 'error'
        ? 'text-error'
        : 'text-secondary';
  return (
    <span className="relative shrink-0 inline-flex group/health">
      {/* role=img + aria-label: the text still reaches a screen reader, and
          the button this sits inside keeps a complete accessible name. */}
      <span role="img" aria-label={health.text} data-testid={`card-health-${cardId}`}>
        <Icon size={16} className={`w-4 h-4 ${tone}`} />
      </span>
      {/* Absolutely positioned, so revealing it never reflows the row. */}
      <span
        aria-hidden="true"
        data-testid={`card-health-tip-${cardId}`}
        className="pointer-events-none absolute -left-2 top-full z-30 mt-1.5 hidden w-64 max-w-[calc(100vw-48px)] rounded-md border border-border bg-card px-2.5 py-1.5 text-caption text-primary shadow-lg group-hover/health:block"
      >
        {health.text}
      </span>
    </span>
  );
}

/** True when the card's name already spells out its provider and model, which
 *  is what the daemon names a card by default. */
function namesItsSetup(card: CredentialCard, providerName: string): boolean {
  if (!card.model) return false;
  const name = card.name.toLowerCase();
  return name.includes(card.model.toLowerCase()) && name.includes(providerName.toLowerCase());
}

function AddButton({ onClick, label }: { onClick: () => void; label: string }) {
  return (
    <button
      type="button"
      data-testid="card-list-add"
      onClick={onClick}
      className="inline-flex items-center gap-1.5 text-body font-medium text-accent border border-dashed border-border rounded-lg px-3 py-2 hover:border-accent hover:bg-accent/5 transition-all duration-150 w-full justify-center max-md:min-h-[44px]"
    >
      <Plus size={16} className="w-4 h-4" />
      {label}
    </button>
  );
}

/** The selected/unselected mark. A ring rather than a checkbox: the whole tile
 *  is the control, and a checkbox would invite a second click target. */
function SelectionDot({ selected }: { selected: boolean }) {
  return (
    <span
      aria-hidden="true"
      className={`shrink-0 w-4 h-4 rounded-full border grid place-items-center ${
        selected ? 'border-accent bg-accent' : 'border-border bg-card'
      }`}
    >
      {selected && <Check size={10} strokeWidth={ICON_STROKE_STRONG} className="w-2.5 h-2.5 text-white" />}
    </span>
  );
}

function IconAction({
  testId,
  label,
  onClick,
  children,
  busy,
  disabled,
  danger,
}: {
  testId: string;
  label: string;
  onClick: () => void;
  children: React.ReactNode;
  busy?: boolean;
  disabled?: boolean;
  danger?: boolean;
}) {
  return (
    <span className="relative inline-flex group/action">
      <button
        type="button"
        data-testid={testId}
        aria-label={label}
        disabled={disabled || busy}
        onClick={(e) => {
          e.stopPropagation();
          onClick();
        }}
        className={`p-1.5 rounded transition-colors text-secondary disabled:opacity-40 disabled:cursor-not-allowed max-md:min-h-[44px] max-md:min-w-[44px] max-md:flex max-md:items-center max-md:justify-center ${
          danger ? 'hover:text-error' : 'hover:text-accent'
        }`}
      >
        {busy ? <Loader2 size={16} className="w-4 h-4 animate-spin" /> : children}
      </button>
      {/* Our own label rather than the native `title`: three icon-only
          controls need to name themselves on hover, and the browser's
          ~1s delay is long enough that a user reads the icon, gives up,
          and asks what it does. */}
      <span
        aria-hidden="true"
        className="pointer-events-none absolute bottom-full left-1/2 z-30 mb-1.5 hidden -translate-x-1/2 whitespace-nowrap rounded-md border border-border bg-card px-2 py-1 text-micro font-medium text-primary shadow-lg group-hover/action:block"
      >
        {label}
      </span>
    </span>
  );
}

/**
 * The Add/Edit dialog around the connect panel. Save is the last step and
 * only lands on a passing connection test (a failing one stores nothing and
 * the panel shows why under the key), so a successful save closes the dialog
 * and the card appears in the list. A one-click sign-in stores its card
 * daemon-side at once; the list is refreshed then, and Save afterwards only
 * writes a changed model.
 *
 * Editing shows the provider's logo and name as the title instead of the
 * tiles: the provider of a saved card is fixed.
 *
 * Portaled to <body>: project settings is one big <form>, and a <form>
 * nested inside another never reaches React — WebKit and Chromium stop a
 * nested form's submit event at the ancestor form, so nothing called
 * preventDefault, the browser did a native GET submit and reloaded the app
 * to "Select a project" with the card never POSTed (2026-09-19). The panel
 * itself has no <form> either.
 */
export function CardFormModal({
  card,
  autoSignIn,
  onClose,
  onSaved,
  onRemoved,
}: {
  card: CredentialCard | null;
  /** Open signing in again (a revoked sign-in row's action). */
  autoSignIn?: boolean;
  onClose: () => void;
  onSaved: (result: CardMutationResponse) => void;
  /** A signed-in card was signed out (deleted) from inside the dialog. */
  onRemoved?: () => void;
}) {
  const t = useT();
  const catalog = useCatalog();
  const editName = card
    ? (card.provider === CHATGPT
        ? 'ChatGPT'
        : catalog?.find((p) => p.id === card.provider)?.display_name
          ?? (card.provider === 'custom' ? t('llm.provider.custom') : card.provider))
    : '';

  return createPortal(
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/40 pt-16 max-md:items-stretch max-md:pt-0"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={card ? editName : t('cards.modal.addTitle')}
        data-testid="card-modal"
        className="surface-float-pop w-full max-w-[560px] max-h-[85vh] flex flex-col mx-4 max-md:max-w-full max-md:max-h-full max-md:h-full max-md:mx-0 max-md:rounded-none"
      >
        <div className="flex items-center justify-between gap-3 px-5 py-3.5 border-b border-border shrink-0">
          <h2 className="flex min-w-0 items-center gap-2 text-title font-semibold text-primary">
            {card && <ProviderLogo id={card.provider} name={editName} size={20} />}
            <span className="truncate">{card ? editName : t('cards.modal.addTitle')}</span>
          </h2>
          <button
            type="button"
            data-testid="card-modal-close"
            onClick={onClose}
            aria-label={t('cards.modal.close')}
            className="text-secondary hover:text-primary transition-all duration-150 p-1 max-md:min-h-[44px] max-md:min-w-[44px] max-md:flex max-md:items-center max-md:justify-center"
          >
            <X size={16} />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto min-h-0 px-5 pt-[18px] pb-5">
          <ConnectPanel
            card={card}
            autoSignIn={autoSignIn}
            onCardStored={(stored) => onSaved({ card: stored, test: null })}
            onCardRemoved={() => onRemoved?.()}
            onDone={() => onClose()}
            footer={({ canSubmit, busy, submit, error }) => (
              <div className="mt-5">
                <div className="flex items-center justify-end gap-3">
                  <button
                    type="button"
                    data-testid="card-save"
                    onClick={submit}
                    disabled={!canSubmit || !!card?.read_only}
                    aria-busy={busy || undefined}
                    className="inline-flex h-10 items-center justify-center gap-2 rounded-[10px] bg-accent px-5 text-body font-medium text-white transition-all duration-150 hover:bg-accent/90 disabled:opacity-45 max-md:w-full max-md:min-h-[44px]"
                  >
                    {busy && <Loader2 size={14} className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />}
                    {t('settings.save')}
                  </button>
                </div>
                {error && (
                  <p className="mt-2 text-right text-caption text-error-text" role="alert" data-testid="card-save-error">
                    {error}
                  </p>
                )}
              </div>
            )}
          />
        </div>
      </div>
    </div>,
    document.body,
  );
}
