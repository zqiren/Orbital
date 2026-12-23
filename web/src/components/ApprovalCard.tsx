// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { useMemo, useState } from 'react';
import { useAgent } from '../hooks/useAgent';
import { useT, translate } from '../i18n/useT';
import { useLocale } from '../i18n/LocaleContext';
import { describeLiveActivity } from '../utils/chatTransform';
import { allowlistExecutable } from './UnsandboxedRunsSection';
import type { UnsandboxedRunDecision } from '../types';
import AgentGlyph from './welcome/AgentGlyph';
import { MAIN_AGENT_HANDLE } from '../utils/agentIcons';
import QuestionFormCard from './QuestionFormCard';
import { isSendToPerson, personCall } from '../people/chat';
import { DueLine } from '../people/marks';
import { Paperclip } from './icons';
import '../people/people.css';

type TFunc = ReturnType<typeof useT>;

interface ApprovalCardProps {
  approval: {
    what: string;
    tool_name: string;
    tool_call_id: string;
    tool_args: Record<string, unknown>;
    recent_activity: Array<{ role: string; content: string | null }>;
    reasoning?: string;
    /** Spec 117 D4/D5: `"unsandboxed_run"` — the sandbox blocked `command`
     *  for `reason`; the card offers once / always / turn off safe mode. */
    kind?: string;
    command?: string;
    /** The program "Always allow" allowlists (daemon-computed); `""` = the
     *  command cannot be allowlisted, so the answer is not offered. */
    executable?: string;
    reason?: string;
  };
  projectId: string;
  /** F1 session_id this approval belongs to (the viewed/holder session).
   *  Threaded into approve/deny so the backend resolves the SPECIFIC
   *  session's pending tool call, not just the project's default one. */
  sessionId?: string;
  resolved?: 'approved' | 'denied';
  onResolve?: (toolCallId: string, resolution: 'approved' | 'denied') => void;
  /** Spec 195: who asks — a worker's handle; absent = Orbital. Its mark sits
   *  in the header, so two agents asking at once are told apart. */
  asker?: string;
  /** The asker's name: the mark's tooltip and accessible label. */
  askerName?: string;
}

function renderToolArgs(toolName: string, toolArgs: Record<string, unknown>, t: TFunc) {
  // Spec 226: exactly the text and the files that will leave.
  const send = personCall(toolName, toolArgs);
  if (send) {
    return (
      <div className="space-y-2" data-testid="approval-person">
        <div className="pp-leave">
          {send.title && <div className="font-medium">{send.title}</div>}
          {send.message}
          {send.due && <DueLine due={send.due} />}
        </div>
        {send.files.length > 0 && (
          <div className="pp-files">
            {send.files.map((f, i) => <span key={`${i}-${f}`} title={f}><Paperclip size={12} aria-hidden="true" /><span className="f">{f}</span></span>)}
          </div>
        )}
      </div>
    );
  }
  switch (toolName) {
    case 'shell':
      return (
        <code className="block text-caption font-mono bg-[#1a1a2e] text-green-400 rounded-lg p-3 overflow-x-auto whitespace-pre-wrap max-h-40">
          {String(toolArgs.command ?? '')}
        </code>
      );
    case 'read':
      return (
        <span className="text-caption font-mono text-secondary">
          {String(toolArgs.file_path ?? toolArgs.path ?? '')}
        </span>
      );
    case 'write':
    case 'edit': {
      const filePath = String(toolArgs.file_path ?? toolArgs.path ?? '');
      const content = String(toolArgs.content ?? toolArgs.new_content ?? '');
      const truncated = content.length > 500 ? content.slice(0, 500) + '...' : content;
      return (
        <div className="space-y-1">
          <span className="text-caption font-mono text-secondary">{filePath}</span>
          {content && (
            <details className="text-caption">
              <summary className="cursor-pointer text-secondary hover:text-primary">
                {t('approval.showContent')}
              </summary>
              <pre className="font-mono bg-sidebar rounded-lg p-2 mt-1 overflow-x-auto whitespace-pre-wrap max-h-40">
                {truncated}
              </pre>
            </details>
          )}
        </div>
      );
    }
    case 'browser':
      return (
        <span className="text-caption text-secondary">
          <span className="font-medium">{String(toolArgs.action ?? '')}</span>
          {toolArgs.target ? ` \u2014 ${String(toolArgs.target)}` : ''}
        </span>
      );
    case 'request_network_access': {
      const domain = String(toolArgs.domain ?? '');
      const reason = String(toolArgs.reason ?? '');
      const intent = String(toolArgs.intent ?? '');
      return (
        <div className="space-y-1">
          <div className="text-caption font-mono font-medium">{domain}</div>
          {intent && <div className="text-caption text-secondary">{intent}</div>}
          {reason && <div className="text-caption text-secondary">{reason}</div>}
          <div className="text-caption text-secondary opacity-50">{t('approval.network.permanentNote')}</div>
        </div>
      );
    }
    default:
      return (
        <pre className="text-caption font-mono bg-sidebar rounded-lg p-3 overflow-x-auto whitespace-pre-wrap max-h-40">
          {JSON.stringify(toolArgs, null, 2)}
        </pre>
      );
  }
}

export default function ApprovalCard({
  approval,
  projectId,
  sessionId,
  resolved,
  onResolve,
  asker,
  askerName,
}: ApprovalCardProps) {
  const t = useT();
  const { locale } = useLocale();
  // Spec 117: a sandbox denial the agent may run outside the sandbox. Not a
  // separate card — same chrome, same deny, different answers.
  const isUnsandboxedRun = approval.kind === 'unsandboxed_run';
  // Spec 195: a worker's question the user answers. Same routes: the form's
  // answers ride the approve route (``answers``), Deny declines it.
  const isQuestion = approval.kind === 'question';
  const unsandboxedCommand = approval.command ?? String(approval.tool_args?.command ?? '');
  const alwaysAllowExe = allowlistExecutable(unsandboxedCommand, approval.executable);
  // approval.what is backend-authored English; the payload carries the
  // structured tool call, so derive a localized sentence from it and keep
  // the wire prose only as the unknown-tool fallback.
  const localizedWhat = useMemo(
    () =>
      isUnsandboxedRun
        ? translate(locale, 'approval.unsandboxed.what')
        : describeLiveActivity(
          isSendToPerson(approval.tool_name) ? 'send_to_person' : approval.tool_name,
          approval.tool_args,
          undefined,
          (k, v) => translate(locale, k, v),
          approval.what,
        ),
    [locale, approval, isUnsandboxedRun],
  );
  const [replyText, setReplyText] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [localResolution, setLocalResolution] = useState<'approved' | 'denied' | null>(null);
  const [showDenyInput, setShowDenyInput] = useState(false);
  const [denyFeedback, setDenyFeedback] = useState('');
  const [reasoningExpanded, setReasoningExpanded] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isMobile] = useState(() => window.innerWidth < 768);
  const { approveToolCall, denyToolCall } = useAgent();

  const resolution = resolved ?? localResolution;

  if (isQuestion) {
    return (
      <QuestionFormCard
        approval={approval}
        projectId={projectId}
        sessionId={sessionId}
        resolution={resolution}
        onResolved={(r) => {
          setLocalResolution(r);
          onResolve?.(approval.tool_call_id, r);
        }}
        asker={asker}
        askerName={askerName}
      />
    );
  }

  if (resolution) {
    const isApproved = resolution === 'approved';
    return (
      <div className="mb-3 shrink-0 px-4 py-2 rounded-lg bg-sidebar text-body">
        <span className={isApproved ? 'text-success' : 'text-error'}>
          {isApproved ? t('approval.approved') : t('approval.denied')}:
        </span>{' '}
        <span className="text-secondary">{localizedWhat}</span>
      </div>
    );
  }

  const recentLines = approval.recent_activity
    .filter((m) => (m.role === 'user' || m.role === 'assistant') && m.content)
    .slice(-4)
    .map((m) => ({
      role: m.role as 'user' | 'assistant',
      content: String(m.content),
    }));

  async function handleApprove(approveAll = false, decision?: UnsandboxedRunDecision) {
    setSubmitting(true);
    setError(null);
    try {
      await approveToolCall(projectId, approval.tool_call_id, replyText || undefined, approveAll || undefined, sessionId, decision);
      setLocalResolution('approved');
      onResolve?.(approval.tool_call_id, 'approved');
    } catch {
      setSubmitting(false);
      setError(t('approval.submitError'));
    }
  }

  function handleDenyClick() {
    setShowDenyInput(true);
  }

  async function handleDenyConfirm() {
    setSubmitting(true);
    setError(null);
    try {
      await denyToolCall(projectId, approval.tool_call_id, denyFeedback.trim() || replyText || t('approval.deniedByUser'), sessionId);
      setLocalResolution('denied');
      onResolve?.(approval.tool_call_id, 'denied');
    } catch {
      setSubmitting(false);
      setError(t('approval.submitError'));
    }
  }

  // Codex approvals advertise their valid decisions; "cancel" ends the turn
  // immediately (no final answer) vs plain deny which lets the agent adapt.
  const canDenyAndStop = Array.isArray(approval.tool_args?.availableDecisions)
    && (approval.tool_args.availableDecisions as unknown[]).includes('cancel');

  async function handleDenyAndStop() {
    setSubmitting(true);
    setError(null);
    try {
      await denyToolCall(projectId, approval.tool_call_id, denyFeedback.trim() || replyText || t('approval.deniedByUser'), sessionId, true);
      setLocalResolution('denied');
      onResolve?.(approval.tool_call_id, 'denied');
    } catch {
      setSubmitting(false);
      setError(t('approval.submitError'));
    }
  }

  return (
    <div className="mb-3 shrink-0 rounded-lg border border-warning/50 border-l-[3px] border-l-warning bg-warning-surface overflow-hidden">
      <div className="px-4 py-1.5 border-b border-warning/20 flex items-center gap-2">
        <span data-testid="approval-asker" data-agent={asker ?? MAIN_AGENT_HANDLE} className="inline-flex">
          <AgentGlyph slug={asker ?? MAIN_AGENT_HANDLE} size={16} title={askerName ?? asker ?? 'Orbital'} />
        </span>
        <span className="type-label text-warning-text">{t('approval.header')}</span>
      </div>

      <div className="px-4 py-3 space-y-3">
        <p className="text-body font-medium text-primary">
          {localizedWhat}
        </p>

        {approval.reasoning && (
          <div className="text-body">
            <span className="text-caption text-secondary font-medium">{t('approval.why')} </span>
            <span className={`text-primary whitespace-pre-wrap break-words ${!reasoningExpanded ? 'line-clamp-4 md:line-clamp-none' : ''}`}>
              {approval.reasoning}
            </span>
            {approval.reasoning.length > 200 && (
              <button
                type="button"
                onClick={() => setReasoningExpanded(!reasoningExpanded)}
                className="text-caption text-accent hover:underline ml-1 md:hidden cursor-pointer"
              >
                {reasoningExpanded ? t('approval.showLess') : t('approval.showMore')}
              </button>
            )}
          </div>
        )}

        {/* What leaves for a person is never folded away, on a phone either. */}
        <details open={!isMobile || isSendToPerson(approval.tool_name)}>
          <summary className="text-caption text-secondary cursor-pointer select-none mb-1">
            {t('approval.actionDetails')}
          </summary>
          {isUnsandboxedRun ? (
            <div className="space-y-1.5">
              <code className="block text-caption font-mono bg-[#1a1a2e] text-green-400 rounded-lg p-3 overflow-x-auto whitespace-pre-wrap max-h-40">
                {unsandboxedCommand}
              </code>
              {approval.reason && (
                <p className="text-caption text-secondary whitespace-pre-wrap break-words">
                  {approval.reason}
                </p>
              )}
            </div>
          ) : (
            renderToolArgs(approval.tool_name, approval.tool_args, t)
          )}
        </details>

        {recentLines.length > 0 && (
          <details open={!isMobile} className="text-caption text-secondary">
            <summary className="font-medium cursor-pointer select-none mb-0.5">
              {t('approval.recentContext')}
            </summary>
            <div className="space-y-0.5">
              {recentLines.map((line, i) => (
                <div key={i} className="whitespace-pre-wrap break-words">
                  <span className="font-medium text-secondary">
                    {line.role === 'user' ? t('approval.you') : t('approval.agent')}
                  </span>{' '}
                  {line.content.length > 300 ? line.content.slice(0, 300) + '...' : line.content}
                </div>
              ))}
            </div>
          </details>
        )}

        <input
          type="text"
          placeholder={t('approval.guidance.placeholder')}
          value={replyText}
          onChange={(e) => setReplyText(e.target.value)}
          className="w-full text-body px-3 py-1.5 rounded-lg border border-border bg-sidebar focus:outline-none focus:border-accent max-md:min-h-[44px]"
        />

        {showDenyInput && (
          <div className="space-y-2">
            <input
              type="text"
              placeholder={t('approval.denyReason.placeholder')}
              value={denyFeedback}
              onChange={(e) => setDenyFeedback(e.target.value)}
              autoFocus
              className="w-full text-body px-3 py-1.5 rounded-lg border border-error/30 bg-sidebar focus:outline-none focus:border-error max-md:min-h-[44px]"
            />
            <div className="flex flex-col md:flex-row gap-2">
              <button
                type="button"
                onClick={() => setShowDenyInput(false)}
                onTouchEnd={(e) => { e.preventDefault(); setShowDenyInput(false); }}
                className="px-4 py-1.5 text-body font-medium rounded-lg border border-border text-secondary hover:bg-card-hover transition-colors duration-150 cursor-pointer w-full md:w-auto min-h-[44px]"
              >
                {t('approval.cancel')}
              </button>
              <button
                type="button"
                onClick={handleDenyConfirm}
                onTouchEnd={(e) => { e.preventDefault(); handleDenyConfirm(); }}
                disabled={submitting}
                className="px-4 py-1.5 text-body font-medium rounded-lg border border-error/40 text-error hover:bg-error/5 transition-colors duration-150 disabled:opacity-50 cursor-pointer w-full md:w-auto min-h-[44px]"
              >
                {t('approval.confirmDeny')}
              </button>
              {canDenyAndStop && (
                <button
                  type="button"
                  onClick={handleDenyAndStop}
                  onTouchEnd={(e) => { e.preventDefault(); handleDenyAndStop(); }}
                  disabled={submitting}
                  title={t('approval.denyAndStop.title')}
                  className="px-4 py-1.5 text-body font-medium rounded-lg border border-error/40 text-error hover:bg-error/5 transition-colors duration-150 disabled:opacity-50 cursor-pointer w-full md:w-auto min-h-[44px]"
                >
                  {t('approval.denyAndStop')}
                </button>
              )}
            </div>
          </div>
        )}

        {!showDenyInput && (
          <div className="flex flex-col md:flex-row gap-2 md:justify-end pt-2 md:pt-0 pb-1 md:pb-0">
            <button
              type="button"
              onClick={handleDenyClick}
              onTouchEnd={(e) => { e.preventDefault(); handleDenyClick(); }}
              disabled={submitting}
              className="border border-error/40 text-error bg-background rounded-sm text-micro px-2.5 py-1 font-medium hover:bg-error/5 transition-colors duration-150 disabled:opacity-50 cursor-pointer w-full md:w-auto min-h-[44px]"
            >
              {t('credCard.deny')}
            </button>
            {isUnsandboxedRun ? (
              // Spec 117 D5: the three answers. "Turn off Safe mode" is where
              // full access lives — this card is the one place every user who
              // hits the sandbox wall passes through.
              <>
                <button
                  type="button"
                  onClick={() => handleApprove(false, 'disable_safe_mode')}
                  onTouchEnd={(e) => { e.preventDefault(); handleApprove(false, 'disable_safe_mode'); }}
                  disabled={submitting}
                  className="border border-border bg-background text-secondary rounded-sm text-micro px-2.5 py-1 font-medium hover:bg-card-hover transition-colors duration-150 disabled:opacity-50 cursor-pointer w-full md:w-auto min-h-[44px]"
                >
                  {t('approval.unsandboxed.disableSafeMode')}
                </button>
                {alwaysAllowExe && (
                  <button
                    type="button"
                    onClick={() => handleApprove(false, 'always')}
                    onTouchEnd={(e) => { e.preventDefault(); handleApprove(false, 'always'); }}
                    disabled={submitting}
                    className="border border-border bg-background text-secondary rounded-sm text-micro px-2.5 py-1 font-medium hover:bg-card-hover transition-colors duration-150 disabled:opacity-50 cursor-pointer w-full md:w-auto min-h-[44px]"
                  >
                    {t('approval.unsandboxed.alwaysAllow', { exe: alwaysAllowExe })}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => handleApprove(false, 'once')}
                  onTouchEnd={(e) => { e.preventDefault(); handleApprove(false, 'once'); }}
                  disabled={submitting}
                  className="bg-primary text-card rounded-sm text-caption font-medium px-3.5 py-1.5 hover:opacity-90 transition-opacity duration-150 disabled:opacity-50 cursor-pointer w-full md:w-auto min-h-[44px]"
                >
                  {t('approval.unsandboxed.allowOnce')}
                </button>
              </>
            ) : (
              <>
                {/* Spec 226: what leaves is confirmed one by one; ten minutes
                    of "approve all" would only open everything else. */}
                {!isSendToPerson(approval.tool_name) && (
                  <button
                    type="button"
                    onClick={() => handleApprove(true)}
                    onTouchEnd={(e) => { e.preventDefault(); handleApprove(true); }}
                    disabled={submitting}
                    title={t('approval.autoApprove.title')}
                    className="border border-border bg-background text-secondary rounded-sm text-micro px-2.5 py-1 font-medium hover:bg-card-hover transition-colors duration-150 disabled:opacity-50 cursor-pointer w-full md:w-auto min-h-[44px]"
                  >
                    {t('approval.autoApprove')}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => handleApprove()}
                  onTouchEnd={(e) => { e.preventDefault(); handleApprove(); }}
                  disabled={submitting}
                  className="bg-primary text-card rounded-sm text-caption font-medium px-3.5 py-1.5 hover:opacity-90 transition-opacity duration-150 disabled:opacity-50 cursor-pointer w-full md:w-auto min-h-[44px]"
                >
                  {t('approval.approve')}
                </button>
              </>
            )}
          </div>
        )}

        {error && (
          <p className="text-caption text-error mt-1">{error}</p>
        )}
      </div>
    </div>
  );
}
