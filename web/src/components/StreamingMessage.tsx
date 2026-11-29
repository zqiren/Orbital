// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { memo } from 'react';
import MarkdownContent from './MarkdownContent';
import MessageAvatar from './MessageAvatar';
import { useT } from '../i18n/useT';
import { useIsReportLead } from './reportLeadContext';

interface StreamingMessageProps {
  text: string;
  source: string;
  isComplete: boolean;
}

/** 24-hour HH:MM for "now" — the streaming message is always live. */
function nowTime(): string {
  const d = new Date();
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  return `${hh}:${mm}`;
}

function StreamingMessage({
  text,
  source,
  isComplete,
}: StreamingMessageProps) {
  const t = useT();
  const isSubAgent = source !== 'management' && source !== 'user';
  const senderLabel = isSubAgent ? source : t('chat.message.agent');
  // Streaming into an open report item: the rail and header name the lead.
  const bare = useIsReportLead(source);

  return (
    <div className="flex gap-[10px]">
      {!bare && <MessageAvatar variant="agent" />}
      <div className="flex-1 min-w-0">
        {!bare && (
          <div className="font-mono text-micro mb-1">
            <span className="text-secondary">{senderLabel}</span>
            <span className="text-secondary"> · {nowTime()}</span>
          </div>
        )}
        <div className="-mx-4 px-4 -my-1.5 py-1.5 text-body text-primary break-words overflow-x-auto">
          <MarkdownContent content={text} />
          {!isComplete && <span className="streaming-cursor">|</span>}
        </div>
      </div>
      <style>{`
        .streaming-cursor {
          display: inline;
          animation: blink 0.8s step-end infinite;
          color: var(--color-accent);
          font-weight: 600;
        }
        @keyframes blink {
          0%, 100% { opacity: 1; }
          50% { opacity: 0; }
        }
      `}</style>
    </div>
  );
}

// Spec 171 A7: the props are three primitives, so a ChatView render that
// leaves the stream unchanged (a keystroke, a status tick) skips the
// markdown parse of the whole growing text.
export default memo(StreamingMessage);
