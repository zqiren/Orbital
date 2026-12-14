// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useCallback, useEffect, useRef, useState } from 'react';
import { Check, Copy, ExternalLink } from 'lucide-react';
import { api } from '../config';
import HintSign from './HintSign';
import { useT } from '../i18n/useT';

interface Props {
  slug: string;
  name: string;
  /** The launcher the user pasted earlier, when its file has since gone. */
  overridePath?: string | null;
  overrideMissing?: boolean;
  /** Refetch the list; after Save the agent moves up into the installed list. */
  onChanged?: () => void | Promise<void>;
  /** The long "what to paste" sentence for agents that cannot answer a
   *  prompt (a desktop-app agent, an ACP server like dsh). It sits behind the
   *  ⓘ beside Test/Save, and the copy-a-prompt step is left out (spec 127 D3:
   *  the step would imply the agent itself can answer). */
  fallbackHint?: string;
  /** Whether the copy-a-prompt step is offered. Defaults to "no fallback
   *  hint"; Change location / Fix pass it explicitly. */
  ask?: boolean;
  /** The vendor app that ships this agent (DSH Desktop): the "Not installed
   *  yet?" line links its download. */
  desktopApp?: { label: string; download_url?: string | null } | null;
  /** The manifest's install command for this OS (the entry's
   *  `install_agent` setup action), offered on the "Not installed yet?" line. */
  installCommand?: string | null;
  /** The vendor's desktop app is installed but holds no CLI Orbital can
   *  drive (Kimi Code, MiniMax Code): the panel leads with "app found" and the
   *  command that installs the CLI. Sign-in is shared, so that is all. */
  companionApp?: { label: string } | null;
  /** `add`: an agent that may not be installed at all — the panel ends with
   *  "Not installed yet?". `fix` / `change`: an agent that is (or was) here,
   *  so that line is left out. */
  mode?: 'add' | 'fix' | 'change';
  /** Change location: close the panel without saving. */
  onCancel?: () => void;
}

interface LocateTestResult {
  ok: boolean;
  binary?: string;
  path_prepend?: string[];
  env_names?: string[];
  version_output?: string;
  error?: string;
}

/** The Connect panel (Global Settings → Sub-agents): how Orbital learns
 *  where an agent lives. NotDetectedRow is the welcome page's card for the
 *  same flow; the two share the routes, not the layout.
 *
 *  Detection misses because the daemon's PATH is not the user's shell PATH,
 *  and the user does not know the path either. The agent does: it runs in
 *  the shell that works. So step 1 copies a prompt the user pastes into the
 *  agent; step 2 takes its answer back, Test runs the agent's own version
 *  check with that path (and the PATH entries it named), and Save stores it.
 *  Save needs a Test on the exact text in the box, the same rule as the
 *  credential cards. A bare path pastes just as well as the YAML.
 *
 *  The same panel serves the not-installed row (Connect), a failed handshake
 *  or a chosen file that is gone (Fix), and Change location (with Cancel). */
export default function ConnectPanel({
  slug, name, overridePath, overrideMissing, onChanged, fallbackHint, ask, desktopApp,
  companionApp, installCommand, mode = 'add', onCancel,
}: Props) {
  const t = useT();
  const askAgent = ask ?? !fallbackHint;
  const [answer, setAnswer] = useState('');
  const [copied, setCopied] = useState(false);
  const [installCopied, setInstallCopied] = useState(false);
  const [copyError, setCopyError] = useState<string | null>(null);
  const [commandCopied, setCommandCopied] = useState(false);
  const [promptText, setPromptText] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);
  const [testedAnswer, setTestedAnswer] = useState<string | null>(null);
  const [result, setResult] = useState<LocateTestResult | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const copiedTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const commandTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => () => {
    if (copiedTimer.current) clearTimeout(copiedTimer.current);
    if (commandTimer.current) clearTimeout(commandTimer.current);
  }, []);

  const handleCopyCommand = async () => {
    if (!installCommand) return;
    try {
      await navigator.clipboard.writeText(installCommand);
      setCommandCopied(true);
      if (commandTimer.current) clearTimeout(commandTimer.current);
      commandTimer.current = setTimeout(() => setCommandCopied(false), 2000);
    } catch {
      // No clipboard: the command stays on screen, selectable by hand.
    }
  };

  const fetchPrompt = useCallback(async (): Promise<string> => {
    if (promptText) return promptText;
    const data = await api<{ prompt: string }>(
      `/api/v2/settings/sub-agents/${encodeURIComponent(slug)}/locate-prompt`,
    );
    setPromptText(data.prompt);
    return data.prompt;
  }, [promptText, slug]);

  const handleCopy = async () => {
    setCopyError(null);
    try {
      const text = await fetchPrompt();
      await navigator.clipboard.writeText(text);
      setCopied(true);
      if (copiedTimer.current) clearTimeout(copiedTimer.current);
      copiedTimer.current = setTimeout(() => setCopied(false), 2000);
    } catch (e) {
      // No clipboard (an insecure context, a denied permission): show the
      // prompt so it can be selected by hand.
      setCopyError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleCopyInstall = async () => {
    if (!installCommand) return;
    try {
      await navigator.clipboard.writeText(installCommand);
      setInstallCopied(true);
      if (copiedTimer.current) clearTimeout(copiedTimer.current);
      copiedTimer.current = setTimeout(() => setInstallCopied(false), 2000);
    } catch {
      // No clipboard: the command is on screen, selectable by hand.
    }
  };

  const trimmed = answer.trim();
  const tested = testedAnswer !== null && testedAnswer === trimmed && result?.ok === true;

  const handleTest = async () => {
    if (!trimmed || testing) return;
    setTesting(true);
    setSaveError(null);
    try {
      const data = await api<LocateTestResult>(
        `/api/v2/settings/sub-agents/${encodeURIComponent(slug)}/locate/test`,
        { method: 'POST', body: JSON.stringify({ answer: trimmed }) },
      );
      setResult(data);
      setTestedAnswer(trimmed);
    } catch (e) {
      setResult({ ok: false, error: e instanceof Error ? e.message : String(e) });
      setTestedAnswer(trimmed);
    } finally {
      setTesting(false);
    }
  };

  const handleSave = async () => {
    if (!tested || saving) return;
    setSaving(true);
    setSaveError(null);
    try {
      await api(
        `/api/v2/settings/sub-agents/${encodeURIComponent(slug)}/locate`,
        { method: 'PUT', body: JSON.stringify({ answer: trimmed }) },
      );
      await onChanged?.();
    } catch (e) {
      setSaveError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  const versionOf = (output: string | undefined): string => {
    const m = /(\d+\.\d+(?:\.\d+)?)/.exec(output ?? '');
    return m ? m[1] : (output ?? '').split('\n')[0];
  };

  const rows = Math.min(6, Math.max(2, answer.split('\n').length));
  const placeholder = askAgent ? t('subAgentCard.connect.answerPlaceholder') : t('subAgentCard.connect.pathPlaceholder');

  const pasteBox = (
    <div className="flex min-w-0 flex-col gap-2">
      <textarea
        value={answer}
        onChange={e => setAnswer(e.target.value)}
        placeholder={placeholder}
        rows={rows}
        spellCheck={false}
        aria-label={placeholder}
        data-testid={`sub-agent-locate-answer-${slug}`}
        className="block w-full min-h-[52px] resize-y rounded-md border border-border bg-sidebar px-2.5 py-[7px] font-mono text-micro text-primary placeholder:font-sans placeholder:text-caption placeholder:text-muted focus:border-accent focus:outline-none dark:bg-card"
      />
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={handleTest}
          disabled={!trimmed || testing}
          data-testid={`sub-agent-locate-test-${slug}`}
          className="rounded-md px-3 py-1.5 text-caption text-secondary shadow-[inset_0_0_0_1px_var(--color-border)] transition-colors duration-150 hover:text-primary disabled:opacity-50"
        >
          {testing ? t('subAgentCard.locate.testing') : t('subAgentCard.locate.test')}
        </button>
        <button
          type="button"
          onClick={handleSave}
          disabled={!tested || saving}
          data-testid={`sub-agent-locate-save-${slug}`}
          className="rounded-md bg-accent px-3 py-1.5 text-caption font-medium text-white transition-colors duration-150 hover:bg-accent/90 disabled:opacity-50"
        >
          {saving ? t('subAgentCard.locate.saving') : t('subAgentCard.locate.save')}
        </button>
        {onCancel && (
          <button
            type="button"
            onClick={onCancel}
            data-testid={`sub-agent-locate-cancel-${slug}`}
            className="px-1 text-caption text-secondary transition-colors duration-150 hover:text-primary"
          >
            {t('subAgentCard.cancel')}
          </button>
        )}
        {!askAgent && fallbackHint && (
          <HintSign label={t('agentIssue.detail')} testId={`sub-agent-locate-hint-${slug}`}>
            {fallbackHint}
          </HintSign>
        )}
      </div>
      {result && testedAnswer === trimmed && (
        <p
          data-testid={`sub-agent-locate-result-${slug}`}
          className={`m-0 text-caption break-all ${result.ok ? 'text-success-text' : 'text-error-text'}`}
        >
          {result.ok
            ? (result.version_output
                ? t('subAgentCard.locate.found', {
                    name,
                    version: versionOf(result.version_output),
                    path: result.binary ?? '',
                  })
                // Spec 127 D2: an agent with no check command passes on
                // existence alone; say that rather than print a blank.
                : t('subAgentCard.locate.foundNoVersion', {
                    name,
                    path: result.binary ?? '',
                  }))
            : (result.error ?? '')}
        </p>
      )}
      {saveError && (
        <p className="m-0 text-caption text-error-text break-all">{saveError}</p>
      )}
    </div>
  );

  const stepNumber = (n: number) => (
    <span
      aria-hidden="true"
      className="mt-1 grid h-[18px] w-[18px] place-items-center rounded-full bg-sidebar text-[10.5px] font-medium leading-none tabular-nums text-secondary dark:bg-card-hover"
    >
      {n}
    </span>
  );

  return (
    <div data-testid={`sub-agent-not-detected-${slug}`} className="flex min-w-0 flex-col gap-2.5">
      {overrideMissing && overridePath && (
        <p
          data-testid={`sub-agent-locate-gone-${slug}`}
          className="m-0 text-caption text-warning-text break-all"
        >
          {t('subAgentCard.locate.gone', { path: overridePath })}
        </p>
      )}

      {companionApp && (
        <div data-testid={`sub-agent-companion-${slug}`} className="flex min-w-0 flex-col gap-1.5">
          <p className="m-0 text-caption text-primary">
            {t('subAgentCard.companion.found', { app: companionApp.label })}
          </p>
          {installCommand && (
            <div className="flex min-w-0 items-center gap-2">
              {/* The manifest's shell command — never translated. */}
              <code
                data-testid={`sub-agent-companion-command-${slug}`}
                className="min-w-0 flex-1 truncate rounded-md bg-sidebar px-2 py-[5px] font-mono text-micro text-primary select-all dark:bg-card"
                title={installCommand}
              >
                {installCommand}
              </code>
              <button
                type="button"
                onClick={handleCopyCommand}
                data-testid={`sub-agent-companion-copy-${slug}`}
                className="shrink-0 text-caption text-secondary transition-colors duration-150 hover:text-primary"
              >
                {commandCopied ? t('subAgentCard.locate.copied') : t('subAgentCard.locate.copy')}
              </button>
            </div>
          )}
        </div>
      )}

      {askAgent ? (
        <div className="flex min-w-0 flex-col gap-2.5">
          <div className="grid min-w-0 grid-cols-[18px_minmax(0,1fr)] items-start gap-x-2.5">
            {stepNumber(1)}
            <div className="flex min-h-[26px] min-w-0 items-center gap-2">
              <button
                type="button"
                onClick={handleCopy}
                data-testid={`sub-agent-locate-copy-${slug}`}
                className="inline-flex h-[26px] shrink-0 items-center gap-1.5 whitespace-nowrap rounded-md bg-accent/10 px-2.5 text-caption font-medium text-accent-text transition-colors duration-150 hover:bg-accent/[.18] dark:bg-accent/[.16]"
              >
                {copied
                  ? <Check size={12} strokeWidth={2.4} aria-hidden="true" />
                  : <Copy size={12} aria-hidden="true" />}
                {copied ? t('subAgentCard.locate.copied') : t('subAgentCard.connect.copyPrompt')}
              </button>
              <span className="min-w-0 truncate text-caption text-secondary" title={t('subAgentCard.connect.pasteInto', { name })}>
                {t('subAgentCard.connect.pasteInto', { name })}
              </span>
              <HintSign label={t('subAgentCard.connect.showPrompt')} testId={`sub-agent-locate-prompt-hint-${slug}`}>
                {t('subAgentCard.connect.promptGist', { name })}
              </HintSign>
            </div>
          </div>
          {copyError && promptText && (
            <pre
              data-testid={`sub-agent-locate-prompt-${slug}`}
              className="m-0 ml-7 whitespace-pre-wrap break-words rounded-md bg-sidebar p-2 text-micro text-secondary select-all dark:bg-card"
            >
              {promptText}
            </pre>
          )}
          <div className="grid min-w-0 grid-cols-[18px_minmax(0,1fr)] items-start gap-x-2.5">
            {stepNumber(2)}
            {pasteBox}
          </div>
        </div>
      ) : pasteBox}

      {mode === 'add' && !companionApp && (desktopApp?.download_url || installCommand) && (
        <div className="mt-0.5 flex min-w-0 items-center gap-2">
          <span className="shrink-0 whitespace-nowrap text-caption text-muted">
            {t('subAgentCard.connect.notInstalled')}
          </span>
          {desktopApp?.download_url ? (
            <a
              href={desktopApp.download_url}
              target="_blank"
              rel="noopener noreferrer"
              data-testid={`sub-agent-desktop-install-${slug}`}
              className="inline-flex min-w-0 items-center gap-1 truncate text-caption text-accent-text hover:underline"
            >
              <span className="truncate">{t('subAgentCard.desktop.install', { app: desktopApp.label })}</span>
              <ExternalLink size={12} aria-hidden="true" className="shrink-0" />
            </a>
          ) : installCommand ? (
            <span data-testid={`sub-agent-install-command-${slug}`} className="flex min-w-0 items-center gap-2">
              <code
                className="min-w-0 truncate font-mono text-micro text-secondary select-all"
                title={installCommand}
              >
                {installCommand}
              </code>
              <button
                type="button"
                onClick={handleCopyInstall}
                data-testid={`sub-agent-install-copy-${slug}`}
                className="shrink-0 text-caption text-secondary transition-colors duration-150 hover:text-primary"
              >
                {installCopied ? t('subAgentCard.locate.copied') : t('subAgentCard.locate.copy')}
              </button>
            </span>
          ) : null}
        </div>
      )}
    </div>
  );
}
