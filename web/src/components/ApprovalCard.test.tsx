// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { LocaleProvider } from '../i18n/LocaleContext';
import ApprovalCard from './ApprovalCard';

// useAgent reads BASE_URL + the websocket auth context; stub the methods we
// need so the card can render without a live daemon.
const { approveMock, denyMock } = vi.hoisted(() => ({
  approveMock: vi.fn(),
  denyMock: vi.fn(),
}));
vi.mock('../hooks/useAgent', () => ({
  useAgent: () => ({
    approveToolCall: approveMock,
    denyToolCall: denyMock,
  }),
}));

const baseApproval = {
  what: 'Run a shell command',
  tool_name: 'shell',
  tool_call_id: 'call-1',
  tool_args: { command: 'ls' },
  recent_activity: [],
};

describe('ApprovalCard — Deny button visual treatment (FE post-build #1a)', () => {
  it('Deny button uses the destructive style (error-colored border + error text)', () => {
    render(
      <ApprovalCard approval={baseApproval} projectId="p1" sessionId="s1" />,
    );
    const deny = screen.getByRole('button', { name: 'Deny' });
    // Destructive treatment — matches the "Confirm Deny" button on the
    // expanded deny pane at ApprovalCard.tsx:232.
    expect(deny.className).toContain('border-error/40');
    expect(deny.className).toContain('text-error');
    expect(deny.className).toContain('hover:bg-error/5');
    // Must NOT carry the old ghost treatment that made it blend into the
    // card background.
    expect(deny.className).not.toContain('text-secondary');
    expect(deny.className).not.toContain('border-border');
  });

  it('Deny button has 44px minimum tap target on mobile and stays the SAME size as before', () => {
    render(
      <ApprovalCard approval={baseApproval} projectId="p1" sessionId="s1" />,
    );
    const deny = screen.getByRole('button', { name: 'Deny' });
    expect(deny.className).toContain('min-h-[44px]');
    // Layout dims unchanged — only the color treatment moved. 1122 type
    // scale: `text-micro` is the 11px step the button always used.
    expect(deny.className).toContain('text-micro');
    expect(deny.className).toContain('px-2.5');
  });

  it('Auto-approve button keeps its ghost styling — only Deny was made destructive', () => {
    render(
      <ApprovalCard approval={baseApproval} projectId="p1" sessionId="s1" />,
    );
    const autoApprove = screen.getByRole('button', { name: 'Auto-approve 10 min' });
    expect(autoApprove.className).toContain('text-secondary');
    expect(autoApprove.className).toContain('border-border');
    expect(autoApprove.className).not.toContain('border-error/40');
  });
});

describe('ApprovalCard — button row layout (FE post-build #1b)', () => {
  it('button container is NOT sticky-positioned (no more sticky / bottom-0 collisions with adjacent chat rows)', () => {
    render(
      <ApprovalCard approval={baseApproval} projectId="p1" sessionId="s1" />,
    );
    const deny = screen.getByRole('button', { name: 'Deny' });
    const container = deny.parentElement;
    expect(container).not.toBeNull();
    // The previous implementation used sticky bottom-0 with bg-[#FFFBF0]
    // bleed; both are gone so the buttons live in normal flow.
    expect(container!.className).not.toContain('sticky');
    expect(container!.className).not.toContain('bottom-0');
    expect(container!.className).not.toContain('bg-[#FFFBF0]');
    // Layout intent preserved: stacked on mobile, right-justified row on desktop.
    expect(container!.className).toContain('flex-col');
    expect(container!.className).toContain('md:flex-row');
    expect(container!.className).toContain('md:justify-end');
  });
});

describe('ApprovalCard — localized what sentence (China i18n)', () => {
  it('derives the sentence from tool_name/tool_args, not the backend English what', () => {
    render(
      <ApprovalCard approval={baseApproval} projectId="p1" sessionId="s1" />,
    );
    // activity.ran template ("Ran: {command}"), not the wire prose.
    expect(screen.getByText('Ran: ls')).toBeTruthy();
    expect(screen.queryByText('Run a shell command')).toBeNull();
  });

  it('falls back to the wire what for an unknown tool without args', () => {
    render(
      <ApprovalCard
        approval={{ ...baseApproval, tool_name: 'mystery', tool_args: undefined as never, what: 'Do a mystery thing' }}
        projectId="p1"
        sessionId="s1"
      />,
    );
    expect(screen.getByText('Do a mystery thing')).toBeTruthy();
  });
});

// Spec 117 D5: a sandbox denial raises an approval of kind `unsandboxed_run`.
// The card shows the command and the detected reason, and offers three ways
// to run it outside the sandbox (plus the ordinary Deny).
describe('ApprovalCard — unsandboxed_run kind (spec 117)', () => {
  const unsandboxed = {
    what: 'Run outside the sandbox',
    tool_name: 'shell',
    tool_call_id: 'call-9',
    tool_args: { command: 'git push origin main' },
    recent_activity: [],
    kind: 'unsandboxed_run',
    command: 'git push origin main',
    reason: 'Seatbelt denied file-read-data ~/.ssh/config',
  };

  it('shows the command in a code block, the reason, and the three answers', () => {
    render(<ApprovalCard approval={unsandboxed} projectId="p1" sessionId="s1" />);
    const code = screen.getByText('git push origin main');
    expect(code.tagName).toBe('CODE');
    expect(screen.getByText('Seatbelt denied file-read-data ~/.ssh/config')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Allow once' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Always allow git in this project' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Turn off Safe mode for this project' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Deny' })).toBeTruthy();
    // The generic answers do not apply to this kind.
    expect(screen.queryByRole('button', { name: 'Approve' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Auto-approve 10 min' })).toBeNull();
  });

  it.each([
    ['Allow once', 'once'],
    ['Always allow git in this project', 'always'],
    ['Turn off Safe mode for this project', 'disable_safe_mode'],
  ])('"%s" approves with response_payload %s', async (label, payload) => {
    approveMock.mockClear();
    approveMock.mockResolvedValue({});
    const onResolve = vi.fn();
    render(
      <ApprovalCard approval={unsandboxed} projectId="p1" sessionId="s1" onResolve={onResolve} />,
    );
    fireEvent.click(screen.getByRole('button', { name: label }));
    await waitFor(() =>
      expect(approveMock).toHaveBeenCalledWith('p1', 'call-9', undefined, undefined, 's1', payload),
    );
    await waitFor(() => expect(onResolve).toHaveBeenCalledWith('call-9', 'approved'));
  });

  it('Deny still goes through the existing deny route', async () => {
    denyMock.mockClear();
    denyMock.mockResolvedValue({});
    render(<ApprovalCard approval={unsandboxed} projectId="p1" sessionId="s1" />);
    fireEvent.click(screen.getByRole('button', { name: 'Deny' }));
    fireEvent.click(screen.getByRole('button', { name: 'Confirm Deny' }));
    await waitFor(() => expect(denyMock).toHaveBeenCalledWith('p1', 'call-9', 'Denied by user', 's1'));
  });
});

// The daemon names the program "Always allow" would allowlist (`executable`),
// which is not always the command's first word (`cmd /c curl.exe x` →
// `curl.exe`), and "" when the command cannot be allowlisted at all (chained,
// piped, interpreter-wrapped). Older daemons omit the field.
describe('ApprovalCard — unsandboxed_run uses the backend executable', () => {
  const wrapped = {
    what: 'Run outside the sandbox',
    tool_name: 'shell',
    tool_call_id: 'call-10',
    tool_args: { command: 'cmd /c curl.exe https://example.com' },
    recent_activity: [],
    kind: 'unsandboxed_run',
    command: 'cmd /c curl.exe https://example.com',
    reason: 'Sandbox denied network access',
  };

  it('labels "Always allow" with the executable field, not the first word', () => {
    render(
      <ApprovalCard approval={{ ...wrapped, executable: 'curl.exe' }} projectId="p1" sessionId="s1" />,
    );
    expect(screen.getByRole('button', { name: 'Always allow curl.exe in this project' })).toBeTruthy();
    expect(screen.queryByRole('button', { name: 'Always allow cmd in this project' })).toBeNull();
  });

  it('hides "Always allow" when the command cannot be allowlisted (executable "")', () => {
    render(
      <ApprovalCard
        approval={{ ...wrapped, command: 'git pull && npm i', executable: '' }}
        projectId="p1"
        sessionId="s1"
      />,
    );
    expect(screen.queryByRole('button', { name: /^Always allow/ })).toBeNull();
    expect(screen.getByRole('button', { name: 'Allow once' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Turn off Safe mode for this project' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Deny' })).toBeTruthy();
  });

  it('falls back to the first word when the field is absent (older daemon)', () => {
    render(<ApprovalCard approval={wrapped} projectId="p1" sessionId="s1" />);
    expect(screen.getByRole('button', { name: 'Always allow cmd in this project' })).toBeTruthy();
  });
});

// Spec 195: a worker's question the user answers (its turn was the user's
// pinned send or another worker's dispatch) rides the approval card as
// `kind: "question"`. Since 2026-12-09 it carries the one form shape every
// transport translates into (`tool_args.form`): every question with its own
// label, choices as chips, free text where allowed, Send when the required
// fields are answered, Deny declines.
describe('ApprovalCard — question kind (spec 195)', () => {
  const oneChoice = {
    what: 'Sub-agent dsh asks: 颜色',
    tool_name: 'question',
    tool_call_id: 'q-1',
    tool_args: {
      prompt: '颜色',
      form: {
        title: '颜色',
        fields: [{ id: 'q1', label: '用哪种颜色？', type: 'choice', required: true,
          options: [{ id: 'red', label: '红' }, { id: 'blue', label: '蓝' }] }],
      },
    },
    recent_activity: [],
    kind: 'question',
  };
  const threeFields = {
    ...oneChoice,
    tool_call_id: 'q-3',
    tool_args: {
      prompt: 'The agent has 3 questions.',
      form: {
        title: 'The agent has 3 questions.',
        fields: [
          { id: 'db', label: 'Which database?', header: 'DB', type: 'choice', required: true,
            options: [{ id: 'pg', label: 'Postgres', description: 'Server' }, { id: 'sqlite', label: 'SQLite', description: 'File' }] },
          { id: 'targets', label: 'Which platforms?', type: 'multi', required: true,
            options: [{ id: 'ios', label: 'iOS' }, { id: 'android', label: 'Android' }, { id: 'web', label: 'Web' }] },
          { id: 'token', label: 'API token?', type: 'secret', required: true },
          { id: 'notes', label: 'Anything else?', type: 'text' },
        ],
      },
    },
  };

  it('shows the question, its options, the cross, and nothing of an approval', () => {
    render(<ApprovalCard approval={oneChoice} projectId="p1" sessionId="s1" asker="dsh" />);
    expect(screen.getByText('颜色')).toBeTruthy();
    expect(screen.getByText('用哪种颜色？')).toBeTruthy();
    expect(screen.getByRole('button', { name: '红' })).toBeTruthy();
    expect(screen.getByRole('button', { name: '蓝' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Dismiss' })).toBeTruthy();
    expect(screen.getByText('Question')).toBeTruthy();
    expect(screen.getByTestId('approval-asker').getAttribute('data-agent')).toBe('dsh');
    expect(screen.queryByRole('button', { name: 'Approve' })).toBeNull();
    expect(screen.queryByRole('button', { name: 'Auto-approve 10 min' })).toBeNull();
    expect(screen.queryByText('Action details')).toBeNull();
  });

  it('a one-question choice answers in one tap, keyed by field id', async () => {
    approveMock.mockClear();
    approveMock.mockResolvedValue({});
    const onResolve = vi.fn();
    render(<ApprovalCard approval={oneChoice} projectId="p1" sessionId="s1" onResolve={onResolve} />);
    fireEvent.click(screen.getByRole('button', { name: '蓝' }));
    await waitFor(() =>
      expect(approveMock).toHaveBeenCalledWith('p1', 'q-1', undefined, undefined, 's1', undefined, { q1: 'blue' }),
    );
    await waitFor(() => expect(onResolve).toHaveBeenCalledWith('q-1', 'approved'));
  });

  it('shows several questions one at a time and sends every answer once the required ones are in', async () => {
    approveMock.mockClear();
    approveMock.mockResolvedValue({});
    render(<ApprovalCard approval={threeFields} projectId="p1" sessionId="s1" />);
    const tabs = () => screen.getAllByRole('tab');
    // One tab per question: the agent's short tag, or the question's number.
    expect(tabs().map((t) => t.textContent)).toEqual(['DB', '2', '3', '4']);
    expect(screen.getByText('The agent has 3 questions.')).toBeTruthy();
    expect(screen.getByText('Which database?')).toBeTruthy();
    expect(screen.queryByText('Which platforms?')).toBeNull();
    expect(screen.queryByRole('button', { name: 'Send' })).toBeNull();
    // A picked single answer moves on to the next question.
    fireEvent.click(screen.getByRole('button', { name: /SQLite/ }));
    expect(screen.getByText('Which platforms?')).toBeTruthy();
    expect(tabs()[0].getAttribute('data-answered')).toBe('true');
    expect(tabs()[1].getAttribute('aria-selected')).toBe('true');
    // Several answers stay on the page until Next.
    fireEvent.click(screen.getByRole('button', { name: 'iOS' }));
    fireEvent.click(screen.getByRole('button', { name: 'Web' }));
    expect(screen.getByRole('button', { name: 'Web' }).getAttribute('aria-pressed')).toBe('true');
    fireEvent.click(screen.getByRole('button', { name: 'Next' }));
    const token = screen.getByLabelText('API token?') as HTMLInputElement;
    expect(token.type).toBe('password');
    // Any question is one tap away: the last page holds Send, off until the
    // required answers are in.
    fireEvent.click(tabs()[3]);
    const send = screen.getByRole('button', { name: 'Send' }) as HTMLButtonElement;
    expect(send.disabled).toBe(true);
    fireEvent.click(tabs()[2]);
    fireEvent.change(screen.getByLabelText('API token?'), { target: { value: 's3cret' } });
    fireEvent.keyDown(screen.getByLabelText('API token?'), { key: 'Enter' });
    fireEvent.change(screen.getByLabelText('Anything else?'), { target: { value: '离线优先' } });
    fireEvent.click(screen.getByRole('button', { name: 'Send' }));
    await waitFor(() =>
      expect(approveMock).toHaveBeenCalledWith('p1', 'q-3', undefined, undefined, 's1', undefined, {
        db: 'sqlite', targets: ['ios', 'web'], token: 's3cret', notes: '离线优先',
      }),
    );
  });

  it('a selected multi row looks exactly like a selected single row', () => {
    // 2026-12-09: a review shot showed picked multi chips grey; it was the
    // 150 ms colour transition caught mid-way (settled, they are identical).
    render(<ApprovalCard approval={threeFields} projectId="p1" sessionId="s1" />);
    const style = (el: HTMLElement) => new Set(el.className.split(/\s+/).filter(Boolean));
    fireEvent.click(screen.getByRole('button', { name: /SQLite/ }));
    fireEvent.click(screen.getAllByRole('tab')[0]);
    const sqlite = style(screen.getByRole('button', { name: /SQLite/ }));
    fireEvent.click(screen.getAllByRole('tab')[1]);
    const ios = screen.getByRole('button', { name: 'iOS' });
    const android = screen.getByRole('button', { name: 'Android' });
    fireEvent.click(ios);
    expect(ios.getAttribute('aria-pressed')).toBe('true');
    expect(style(ios)).toEqual(sqlite);
    expect(style(ios).has('bg-sheet-selected')).toBe(true);
    expect([...style(ios)].some((c) => /^(opacity-|text-secondary|text-muted)/.test(c))).toBe(false);
    expect(style(android)).not.toEqual(style(ios));
  });

  it('a multi choice toggles off again', () => {
    render(<ApprovalCard approval={threeFields} projectId="p1" sessionId="s1" />);
    fireEvent.click(screen.getAllByRole('tab')[1]);
    const ios = screen.getByRole('button', { name: 'iOS' });
    fireEvent.click(ios);
    fireEvent.click(ios);
    expect(ios.getAttribute('aria-pressed')).toBe('false');
  });

  it('a one-question choice with free text still answers in one tap', async () => {
    // Claude Code offers free text beside every question.
    approveMock.mockClear();
    approveMock.mockResolvedValue({});
    const approval = { ...oneChoice, tool_args: { form: { title: '', fields: [
      { ...oneChoice.tool_args.form.fields[0], other: true }] } } };
    render(<ApprovalCard approval={approval} projectId="p1" sessionId="s1" />);
    expect(screen.queryByRole('tab')).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: '红' }));
    await waitFor(() =>
      expect(approveMock).toHaveBeenCalledWith('p1', 'q-1', undefined, undefined, 's1', undefined, { q1: 'red' }),
    );
  });

  it('free text beside options is offered where the agent allows it, and Enter sends', async () => {
    approveMock.mockClear();
    approveMock.mockResolvedValue({});
    const approval = { ...oneChoice, tool_args: { form: { title: '', fields: [
      { ...oneChoice.tool_args.form.fields[0], other: true }] } } };
    render(<ApprovalCard approval={approval} projectId="p1" sessionId="s1" />);
    const box = screen.getByPlaceholderText('Other');
    fireEvent.change(box, { target: { value: '蓝绿色' } });
    fireEvent.keyDown(box, { key: 'Enter' });
    await waitFor(() =>
      expect(approveMock).toHaveBeenCalledWith('p1', 'q-1', undefined, undefined, 's1', undefined, { q1: '蓝绿色' }),
    );
  });

  it('a link to open shows the link and Done', async () => {
    approveMock.mockClear();
    approveMock.mockResolvedValue({});
    const approval = { ...oneChoice, tool_args: { form: { title: 'Sign in', fields: [], url: 'https://example.com/login' } } };
    render(<ApprovalCard approval={approval} projectId="p1" sessionId="s1" />);
    const link = screen.getByRole('link', { name: 'https://example.com/login' }) as HTMLAnchorElement;
    expect(link.target).toBe('_blank');
    fireEvent.click(screen.getByRole('button', { name: 'Done' }));
    await waitFor(() =>
      expect(approveMock).toHaveBeenCalledWith('p1', 'q-1', undefined, undefined, 's1', undefined, {}),
    );
  });

  it('a plan to confirm shows its steps', () => {
    const approval = { ...oneChoice, tool_args: {
      prompt: 'Implementation',
      form: { title: 'Implementation', fields: [] },
      plan: { name: 'Implementation', overview: 'Two steps', entries: [
        { content: 'Read code', status: 'completed' }, { content: 'Write fix', status: 'pending' }] },
    } };
    render(<ApprovalCard approval={approval} projectId="p1" sessionId="s1" />);
    expect(screen.getByText('Read code')).toBeTruthy();
    expect(screen.getByText('Write fix')).toBeTruthy();
    expect(screen.getByText('Two steps')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Approve' })).toBeTruthy();
  });

  it('the cross declines the question in one click', async () => {
    denyMock.mockClear();
    denyMock.mockResolvedValue({});
    const onResolve = vi.fn();
    render(<ApprovalCard approval={threeFields} projectId="p1" sessionId="s1" onResolve={onResolve} />);
    fireEvent.click(screen.getByRole('button', { name: 'Dismiss' }));
    await waitFor(() => expect(denyMock).toHaveBeenCalledWith('p1', 'q-3', 'Denied by user', 's1'));
    await waitFor(() => expect(onResolve).toHaveBeenCalledWith('q-3', 'denied'));
  });

  it('once answered it collapses to one line', () => {
    render(<ApprovalCard approval={threeFields} projectId="p1" sessionId="s1" resolved="approved" />);
    expect(screen.getByText(/Answered/)).toBeTruthy();
    expect(screen.queryByRole('textbox')).toBeNull();
  });

  it('a dismissed question collapses to a grey Not answered line, not the red Denied of a permission', () => {
    render(<ApprovalCard approval={threeFields} projectId="p1" sessionId="s1" resolved="denied" />);
    const line = screen.getByText(/Not answered/);
    expect(line.className).toContain('text-secondary');
    expect(line.className).not.toContain('text-error');
    expect(screen.queryByText(/Denied/)).toBeNull();
    expect(screen.queryByRole('tab')).toBeNull();
  });

  it('a question with no form (an older daemon) keeps one answer box sent as the reply text', async () => {
    approveMock.mockClear();
    approveMock.mockResolvedValue({});
    render(
      <ApprovalCard
        approval={{ ...oneChoice, tool_args: { prompt: '你的名字？' } }}
        projectId="p1"
        sessionId="s1"
      />,
    );
    expect(screen.getByText('你的名字？')).toBeTruthy();
    expect(screen.getAllByRole('button').map((b) => b.textContent)).toEqual(['', 'Send']);
    fireEvent.change(screen.getByRole('textbox'), { target: { value: '小明' } });
    fireEvent.click(screen.getByRole('button', { name: 'Send' }));
    await waitFor(() =>
      expect(approveMock).toHaveBeenCalledWith('p1', 'q-1', '小明', undefined, 's1', undefined),
    );
  });
});

describe('ApprovalCard — a new request to a person (spec 226)', () => {
  const TOOL_ARGS = { to: '小王', title: '海报', message: '请起草\n\n两张', files: ['a/logo.png', 'copy.md'], due: '2099-01-12', notes_for_my_side: 'PRIVATE' };
  const card = (over = {}, props = {}) => {
    approveMock.mockReset().mockResolvedValue({});
    denyMock.mockReset().mockResolvedValue({});
    const onResolve = vi.fn();
    render(<ApprovalCard approval={{ ...baseApproval, tool_name: 'send_to_person', tool_args: TOOL_ARGS, ...over }} projectId="p1" sessionId="s1" onResolve={onResolve} {...props} />);
    return onResolve;
  };
  const names = () => screen.getAllByRole('button').map((b) => b.textContent);
  const write = (value: string) => fireEvent.change(screen.getByRole('textbox', { name: 'What to change' }), { target: { value } });

  it.each(['send_to_person', 'mcp__orbital__send_to_person'])('%s is a letter with exactly what leaves, and two buttons', (tool_name) => {
    card({ tool_name });
    const letter = screen.getByTestId('send-confirm');
    for (const x of ['小王', '海报', '请起草', '两张', 'logo.png', 'copy.md', 'Due Jan 12']) expect(letter).toHaveTextContent(x);
    expect(document.body).not.toHaveTextContent('PRIVATE');
    expect(document.body).not.toHaveTextContent('a/logo.png');
    expect(names()).toEqual(['Cancel', 'Send']);
    expect(document.querySelector('.bg-warning-surface')).toBeNull();
  });

  it('is in the owner\'s words in Chinese', () => {
    localStorage.setItem('orbital.locale', 'zh');
    try {
      render(<LocaleProvider><ApprovalCard approval={{ ...baseApproval, tool_name: 'send_to_person', tool_args: TOOL_ARGS }} projectId="p1" /></LocaleProvider>);
      expect(names()).toEqual(['取消', '发送']);
      const field = screen.getByPlaceholderText('要改哪里，写在这里');
      fireEvent.change(field, { target: { value: '改成周五' } });
      expect(names()).toEqual(['取消', '按此修改']);
    } finally {
      localStorage.removeItem('orbital.locale');
    }
  });

  it('Send approves this one; the request\'s own card takes over', async () => {
    const onResolve = card();
    fireEvent.click(screen.getByRole('button', { name: 'Send' }));
    await waitFor(() => expect(onResolve).toHaveBeenCalledWith('call-1', 'approved'));
    expect(approveMock.mock.calls).toEqual([['p1', 'call-1', undefined, undefined, 's1']]);
    expect(denyMock).not.toHaveBeenCalled();
    expect(screen.queryByTestId('send-confirm')).toBeNull();
  });

  it('words in the field turn Send into Revise, which hands them to the agent', async () => {
    const onResolve = card();
    write('  ');
    expect(names()).toEqual(['Cancel', 'Send']);
    write(' 改成周五 ');
    expect(names()).toEqual(['Cancel', 'Revise']);
    fireEvent.click(screen.getByRole('button', { name: 'Revise' }));
    await waitFor(() => expect(onResolve).toHaveBeenCalledWith('call-1', 'denied'));
    expect(denyMock.mock.calls).toEqual([['p1', 'call-1', '改成周五', 's1', undefined, '改成周五']]);
    expect(approveMock).not.toHaveBeenCalled();
    expect(screen.getByTestId('send-off')).toHaveTextContent('Not sent');
  });

  it('Cancel never carries feedback, with words in the field or without', async () => {
    const onResolve = card();
    write('改成周五');
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    await waitFor(() => expect(onResolve).toHaveBeenCalledWith('call-1', 'denied'));
    expect(denyMock.mock.calls).toEqual([['p1', 'call-1', 'Denied by user', 's1']]);
  });

  it('a press that fails says so and keeps the letter and my words', async () => {
    card();
    denyMock.mockRejectedValue(new Error('x'));
    write('改成周五');
    fireEvent.click(screen.getByRole('button', { name: 'Revise' }));
    expect(await screen.findByRole('status')).toHaveTextContent('Failed to submit');
    expect(screen.getByTestId('send-note')).toHaveValue('改成周五');
    expect(screen.getByRole('button', { name: 'Revise' })).toBeEnabled();
  });

  it('answered elsewhere, it goes', () => {
    card({}, { resolved: 'denied' });
    expect(screen.queryByTestId('send-confirm')).toBeNull();
    expect(screen.getByTestId('send-off')).toBeInTheDocument();
  });
});
