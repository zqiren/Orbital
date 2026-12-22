// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

/**
 * The Workbench composer on its own: the Enter that commits an IME candidate
 * (Safari/WKWebView: `isComposing` false, `keyCode` 229) must not send.
 * Keyless, the agent picker's Orbital row is greyed and opens the model
 * settings; a worker unchecked for the picked project is not offered.
 */

import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import type { ComponentProps } from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../../config', () => ({ api: vi.fn(() => Promise.resolve([])), isRemotePhone: false, BASE_URL: '' }));

import WorkbenchComposer, { fitAgentMenu } from './WorkbenchComposer';
import { LocaleProvider } from '../../i18n/LocaleContext';
import type { Project } from '../../types';
import type { SendChoice } from './sendTask';
import { api } from '../../config';
import { __clearSkillCatalogCacheForTests } from '../../lib/skill-catalog';
import { __resetAgentAvailability, setAgentAvailability } from '../../hooks/useAgentAvailability';

const PROJECTS = [{ project_id: 'p1', name: 'Marketing', workspace: '/ws/a' } as Project];

afterEach(cleanup);

function renderComposer() {
  const onSend = vi.fn((_choice: SendChoice) => Promise.resolve(true));
  render(<WorkbenchComposer projects={PROJECTS} agents={[]} onSend={onSend} />);
  const input = screen.getByTestId('wb-composer-input');
  fireEvent.change(input, { target: { value: '写周报' } });
  return { onSend, input };
}

describe('WorkbenchComposer — IME guard', () => {
  it('an Enter with keyCode 229 (IME commit) does not send', () => {
    const { onSend, input } = renderComposer();
    fireEvent.keyDown(input, { key: 'Enter', keyCode: 229 });
    expect(onSend).not.toHaveBeenCalled();
    expect(input).toHaveValue('写周报');
  });

  it('a plain Enter sends', () => {
    const { onSend } = renderComposer();
    fireEvent.keyDown(screen.getByTestId('wb-composer-input'), { key: 'Enter', keyCode: 13 });
    expect(onSend).toHaveBeenCalledTimes(1);
    expect(onSend.mock.calls[0][0]).toMatchObject({ text: '写周报' });
  });
});

const WORKERS = [{ slug: 'claude-code', name: 'Claude Code' }, { slug: 'pi', name: 'Pi' }];

function openAgentPicker(props: Partial<ComponentProps<typeof WorkbenchComposer>> = {}) {
  const onSend = vi.fn((_choice: SendChoice) => Promise.resolve(true));
  render(<WorkbenchComposer projects={PROJECTS} agents={WORKERS} onSend={onSend} {...props} />);
  fireEvent.click(screen.getByTestId('wb-chip-agent'));
  return { onSend, pop: screen.getByTestId('wb-pop-agent') };
}

const optionLabels = (pop: HTMLElement) =>
  Array.from(pop.querySelectorAll('[role="option"]')).map((o) => o.querySelector('.wb-n1')?.textContent);

describe('WorkbenchComposer — the project chip (2026-12-17)', () => {
  it('initialPick: the given project when offered, else empty; sendTarget: empty → the scratch project, 自动 → route', async () => {
    const { initialPick, sendTarget } = await import('./WorkbenchComposer');
    expect(initialPick(PROJECTS, 'p1')).toEqual({ kind: 'project', id: 'p1' });
    expect(initialPick(PROJECTS, 'gone')).toEqual({ kind: 'none' });
    expect(initialPick(PROJECTS, null)).toEqual({ kind: 'none' });
    expect(sendTarget({ kind: 'none' }, 'qt')).toBe('qt');
    expect(sendTarget({ kind: 'auto' }, 'qt')).toBe(null);
    expect(sendTarget({ kind: 'project', id: 'p1' }, 'qt')).toBe('p1');
  });

  it('empty reads 选择项目 / Choose project in muted ink; its accessible name says no project', () => {
    render(<WorkbenchComposer projects={PROJECTS} agents={[]} onSend={vi.fn()} />);
    const chip = screen.getByTestId('wb-chip-project');
    expect(chip).toHaveTextContent('Choose project');
    expect(chip.className).toContain('is-empty');
    expect(chip.className).not.toContain('is-set');
    expect(chip).toHaveAttribute('aria-label', 'Project: No project');
  });

  it('the pick never sticks: after a send that went out the chip is empty again', async () => {
    const onSend = vi.fn((_c: SendChoice) => Promise.resolve(true as const));
    render(<WorkbenchComposer projects={PROJECTS} agents={[]} onSend={onSend} initialProjectId="p1" />);
    expect(screen.getByTestId('wb-chip-project')).toHaveTextContent('Marketing');
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'go' } });
    await act(async () => { fireEvent.click(screen.getByTestId('wb-composer-send')); });
    expect(onSend.mock.calls[0][0]).toMatchObject({ projectId: 'p1' });
    expect(screen.getByTestId('wb-chip-project')).toHaveTextContent('Choose project');
    expect(screen.getByTestId('wb-composer-input')).toHaveValue('');
  });

  it('the clear cross (2026-12-18): none when empty; there on a project and on 自动', () => {
    render(<WorkbenchComposer projects={PROJECTS} agents={[]} onSend={vi.fn()} />);
    expect(screen.queryByTestId('wb-chip-project-clear')).toBeNull();
    fireEvent.click(screen.getByTestId('wb-chip-project'));
    fireEvent.click(screen.getByTestId('wb-opt-project-p1'));
    const cross = screen.getByTestId('wb-chip-project-clear');
    expect(cross).toHaveAttribute('aria-label', 'Clear project');
    // A sibling of the chip, not nested in it.
    expect(screen.getByTestId('wb-chip-project').contains(cross)).toBe(false);
    fireEvent.click(screen.getByTestId('wb-chip-project'));
    fireEvent.click(screen.getByTestId('wb-opt-auto'));
    expect(screen.getByTestId('wb-chip-project')).toHaveAttribute('data-value', 'auto');
    expect(screen.getByTestId('wb-chip-project-clear')).toBeInTheDocument();
  });

  it('a click on the cross empties the chip and does not open the picker', () => {
    render(<WorkbenchComposer projects={PROJECTS} agents={[]} onSend={vi.fn()} initialProjectId="p1" />);
    const chip = screen.getByTestId('wb-chip-project');
    expect(chip).toHaveTextContent('Marketing');
    fireEvent.click(screen.getByTestId('wb-chip-project-clear'));
    expect(chip).toHaveTextContent('Choose project');
    expect(chip).toHaveAttribute('data-value', 'none');
    expect(chip.className).toContain('is-empty');
    expect(screen.queryByTestId('wb-pop-project')).toBeNull();
    expect(screen.queryByTestId('wb-chip-project-clear')).toBeNull();
  });

  it('with the picker open, the cross empties the chip and closes it', () => {
    render(<WorkbenchComposer projects={PROJECTS} agents={[]} onSend={vi.fn()} initialProjectId="p1" />);
    fireEvent.click(screen.getByTestId('wb-chip-project'));
    expect(screen.getByTestId('wb-pop-project')).toBeInTheDocument();
    fireEvent.click(screen.getByTestId('wb-chip-project-clear'));
    expect(screen.getByTestId('wb-chip-project')).toHaveTextContent('Choose project');
    expect(screen.queryByTestId('wb-pop-project')).toBeNull();
  });

  it('no cross while a send is out', async () => {
    let settle: (v: boolean) => void = () => {};
    const onSend = vi.fn(() => new Promise<boolean>((r) => { settle = r; }));
    render(<WorkbenchComposer projects={PROJECTS} agents={[]} onSend={onSend} initialProjectId="p1" />);
    expect(screen.getByTestId('wb-chip-project-clear')).toBeInTheDocument();
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'go' } });
    await act(async () => { fireEvent.click(screen.getByTestId('wb-composer-send')); });
    expect(onSend).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId('wb-chip-project-clear')).toBeNull();
    await act(async () => { settle(false); });
    // The send did not go out: the pick and its cross are back.
    expect(screen.getByTestId('wb-chip-project-clear')).toBeInTheDocument();
  });

  it('no cross while 自动 is routing', async () => {
    let settle: (v: boolean) => void = () => {};
    const onSend = vi.fn(() => new Promise<boolean>((r) => { settle = r; }));
    render(<WorkbenchComposer projects={PROJECTS} agents={[]} onSend={onSend} />);
    fireEvent.click(screen.getByTestId('wb-chip-project'));
    fireEvent.click(screen.getByTestId('wb-opt-auto'));
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'go' } });
    await act(async () => { fireEvent.click(screen.getByTestId('wb-composer-send')); });
    expect(screen.getByTestId('wb-chip-project').className).toContain('is-routing');
    expect(screen.queryByTestId('wb-chip-project-clear')).toBeNull();
    await act(async () => { settle(false); });
  });

  it('a send that did not go out keeps the text and the pick', async () => {
    const onSend = vi.fn((_c: SendChoice) => Promise.resolve(false as const));
    render(<WorkbenchComposer projects={PROJECTS} agents={[]} onSend={onSend} initialProjectId="p1" />);
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'go' } });
    await act(async () => { fireEvent.click(screen.getByTestId('wb-composer-send')); });
    expect(screen.getByTestId('wb-chip-project')).toHaveTextContent('Marketing');
    expect(screen.getByTestId('wb-composer-input')).toHaveValue('go');
    expect(screen.getByTestId('wb-composer-input')).not.toHaveAttribute('readonly');
  });
});

describe('WorkbenchComposer — agent picker', () => {
  it('keyless: the Orbital row is greyed with the key note, and a click opens the model settings', () => {
    const { onSend, pop } = openAgentPicker({ keyless: true });
    const orbital = screen.getByTestId('wb-opt-orbital');
    expect(orbital).toHaveAttribute('aria-disabled', 'true');
    expect(orbital.className).toMatch(/\bis-off\b/);
    expect(orbital.textContent).toContain('API');
    expect(optionLabels(pop).filter((n) => n === 'Orbital')).toHaveLength(1);
    const opened = vi.fn();
    window.addEventListener('open-global-settings', opened);
    fireEvent.click(orbital);
    window.removeEventListener('open-global-settings', opened);
    expect(opened).toHaveBeenCalledTimes(1);
    expect((opened.mock.calls[0][0] as CustomEvent).detail).toEqual({ section: 'llm' });
    expect(screen.queryByTestId('wb-pop-agent')).toBeNull();
    // Orbital was not picked: the chip still reads 自动 and a send carries no agent.
    fireEvent.change(screen.getByTestId('wb-composer-input'), { target: { value: 'hi' } });
    fireEvent.keyDown(screen.getByTestId('wb-composer-input'), { key: 'Enter', keyCode: 13 });
    expect(onSend.mock.calls[0][0]).toMatchObject({ agent: null });
  });

  it('keyed: the Orbital row is a plain, selectable row', () => {
    openAgentPicker();
    expect(screen.queryByTestId('wb-opt-orbital')).toBeNull();
    const pop = screen.getByTestId('wb-pop-agent');
    const orbital = Array.from(pop.querySelectorAll('[role="option"]')).find((o) => o.textContent?.includes('Orbital'))!;
    expect(orbital).not.toHaveAttribute('aria-disabled');
  });

  it('a worker unchecked for the picked project is not offered', () => {
    const projects = [{ ...PROJECTS[0], disabled_sub_agents: ['pi'] } as Project];
    const { pop } = openAgentPicker({ projects, keyless: true, initialProjectId: 'p1' });
    expect(optionLabels(pop)).toContain('Claude Code');
    expect(optionLabels(pop)).not.toContain('Pi');
  });

  it('with no project picked (自动) every worker is offered', () => {
    const projects = [{ ...PROJECTS[0], disabled_sub_agents: ['pi'] } as Project];
    const { pop } = openAgentPicker({ projects });
    expect(optionLabels(pop)).toEqual(expect.arrayContaining(['Orbital', 'Claude Code', 'Pi']));
  });
});

// ---------------------------------------------------------------------------
// Batch 1118: the `/` picker in the Workbench composer
// ---------------------------------------------------------------------------


describe('WorkbenchComposer — the / picker', () => {
  const REVIEW = {
    key: 'review', name: 'review', description: 'Review a PR', source: 'worker',
    path: '', dir_name: '', invoke: '/review ', hint: '<pr>',
  };
  const IMAGEGEN = {
    key: 'imagegen', name: 'imagegen', description: 'Make images', source: 'worker',
    path: '', dir_name: '', invoke: '$imagegen ', hint: '',
  };
  const TASK = {
    key: 'task planning', name: 'Task Planning', description: 'Plan.', source: 'project',
    path: '/ws/orbital/skills/task-planning/SKILL.md', dir_name: 'task-planning',
  };
  const QT = { project_id: 'qt', name: 'Quick Tasks', workspace: '/ws/qt', is_scratch: true,
    effective_pinned_target: null } as Project;
  const MKT = { project_id: 'p1', name: 'Marketing', workspace: '/ws/a',
    effective_pinned_target: 'codex' } as Project;
  let catalogPaths: string[] = [];

  beforeEach(() => {
    __clearSkillCatalogCacheForTests();
    localStorage.clear();
    catalogPaths = [];
    vi.mocked(api).mockImplementation(((path: string) => {
      if (!path.includes('/skill-catalog')) return Promise.resolve([]);
      catalogPaths.push(path);
      const worker = new URL(path, 'http://x').searchParams.get('worker');
      if (worker === 'claude-code') return Promise.resolve([REVIEW, TASK]);
      if (worker === 'codex') return Promise.resolve([IMAGEGEN, TASK]);
      return Promise.resolve([TASK]);
    }) as never);
  });
  afterEach(() => {
    vi.mocked(api).mockImplementation((() => Promise.resolve([])) as never);
  });

  const names = () =>
    Array.from(document.querySelectorAll('[data-testid="skill-option"]')).map((el) => el.getAttribute('data-skill-name'));
  const input = () => screen.getByTestId('wb-composer-input') as HTMLTextAreaElement;
  async function type(value: string) {
    await act(async () => { fireEvent.change(input(), { target: { value } }); });
    await act(async () => { await Promise.resolve(); });
  }
  async function press(key: string) {
    await act(async () => { fireEvent.keyDown(input(), { key, keyCode: key === 'Enter' ? 13 : 0 }); });
  }
  function mount(props: Partial<ComponentProps<typeof WorkbenchComposer>> = {}) {
    const onSend = vi.fn((_choice: SendChoice) => Promise.resolve(true));
    render(<WorkbenchComposer projects={[MKT]} scratch={QT} agents={[{ slug: 'claude-code', name: 'Claude Code' }, { slug: 'codex', name: 'Codex' }]} onSend={onSend} {...props} />);
    return onSend;
  }
  async function pickAgent(name: string) {
    fireEvent.click(screen.getByTestId('wb-chip-agent'));
    const pop = screen.getByTestId('wb-pop-agent');
    const opt = Array.from(pop.querySelectorAll('[role="option"]')).find((o) => o.querySelector('.wb-n1')?.textContent === name)!;
    await act(async () => { fireEvent.click(opt); });
    await act(async () => { await Promise.resolve(); });
  }
  async function pickProject(name: string) {
    fireEvent.click(screen.getByTestId('wb-chip-project'));
    const pop = screen.getByTestId('wb-pop-project');
    const opt = Array.from(pop.querySelectorAll('[role="option"], button')).find((o) => o.textContent?.includes(name))!;
    await act(async () => { fireEvent.click(opt); });
  }

  it('a picked worker lists its own commands; a pick prefills the invocation and Enter sends it as typed', async () => {
    const onSend = mount();
    await pickAgent('Claude Code');
    await type('/rev');
    expect(names()).toEqual(['review']);
    // No project (the chip empty): the list is Quick Tasks' for the picked worker.
    expect(catalogPaths.some((p) => p.includes('/projects/qt/skill-catalog?worker=claude-code'))).toBe(true);
    await press('Enter');
    expect(onSend).not.toHaveBeenCalled();
    expect(input().value).toBe('/review ');
    await type('/review 12');
    await press('Enter');
    expect(onSend).toHaveBeenCalledTimes(1);
    expect(onSend.mock.calls[0][0]).toMatchObject({
      text: '/review 12', projectId: 'qt', agent: 'claude-code', fallbackProjectId: 'qt', skill: null,
    });
  });

  it('自动 agent in a picked project lists the project pin\'s commands', async () => {
    mount();
    await pickProject('Marketing');
    await type('/');
    expect(catalogPaths.some((p) => p.includes('/projects/p1/skill-catalog?worker=codex'))).toBe(true);
    expect(names()).toContain('imagegen');
    expect(names()).not.toContain('review');
  });

  it('自动 agent with no pin lists Orbital\'s own entries (skills and /automate), no worker commands', async () => {
    mount();
    await type('/');
    expect(catalogPaths).toContain('/api/v2/projects/qt/skill-catalog');
    expect(names()).toEqual(expect.arrayContaining(['automate', 'Task Planning']));
    expect(names()).not.toContain('review');
  });

  it('a skill pick is a chip; the send carries it', async () => {
    const onSend = mount();
    await type('/tas');
    await press('Enter');
    expect(screen.getByTestId('wb-skill-chip').textContent).toContain('Task Planning');
    expect(input().value).toBe('');
    await type('plan my week');
    await press('Enter');
    expect(onSend.mock.calls[0][0].skill).toMatchObject({ key: TASK.key, path: TASK.path });
    expect(screen.queryByTestId('wb-skill-chip')).toBeNull();
  });

  it('/automate chips and prefills; a command pick afterwards drops the chip', async () => {
    mount();
    await pickAgent('Claude Code');
    await type('/aut');
    await press('Enter');
    expect(screen.getByTestId('wb-skill-chip').textContent).toContain('automate');
    expect(input().value).not.toBe('');
    await type('/rev');
    await press('Enter');
    expect(screen.queryByTestId('wb-skill-chip')).toBeNull();
    expect(input().value).toBe('/review ');
  });

  it('keyless: no /automate (no manager to run it)', async () => {
    mount({ keyless: true, scratch: { ...QT, manager_ready: false } as Project, projects: [{ ...MKT, manager_ready: false } as Project] });
    await type('/');
    expect(names()).toEqual(['Task Planning']);
  });

  it('Esc closes the menu and Enter then sends the text', async () => {
    const onSend = mount();
    await type('/tas');
    expect(names()).toEqual(['Task Planning']);
    await press('Escape');
    expect(names()).toEqual([]);
    await press('Enter');
    expect(onSend.mock.calls[0][0]).toMatchObject({ text: '/tas' });
  });
});

describe('WorkbenchComposer — weekly usage ring (2026-11-30)', () => {
  afterEach(() => act(() => __resetAgentAvailability()));

  it('shows beside an explicitly picked worker with a weekly reading; not on 自动 or Orbital', () => {
    act(() => setAgentAvailability([{
      slug: 'claude-code', name: 'Claude Code', installed: true, ready: true,
      quota: {
        agent: 'claude-code', observed_at: new Date().toISOString(), plan: null, limited: false,
        windows: [
          { kind: 'five_hour', used_pct: 10, resets_at: new Date(Date.now() + 3 * 3600_000).toISOString() },
          { kind: 'weekly', used_pct: 83, resets_at: new Date(Date.now() + 72 * 3600_000).toISOString() },
        ],
      },
    }]));
    render(<WorkbenchComposer projects={PROJECTS} agents={WORKERS} onSend={vi.fn()} />);
    expect(screen.queryByTestId('usage-ring')).toBeNull();
    fireEvent.click(screen.getByTestId('wb-chip-agent'));
    fireEvent.click(screen.getByRole('option', { name: /Claude Code/ }));
    expect(screen.getByTestId('usage-ring-fill').dataset.pct).toBe('83');
    fireEvent.click(screen.getByTestId('wb-chip-agent'));
    fireEvent.click(screen.getAllByRole('option').find((o) => o.textContent?.includes('Orbital'))!);
    expect(screen.queryByTestId('usage-ring')).toBeNull();
  });
});

describe('WorkbenchComposer — agent menu fits the window (2026-12-02)', () => {
  it('opens below at its CSS cap when there is room', () => {
    expect(fitAgentMenu({ top: 396, bottom: 512 }, 379, { top: 90, bottom: 900 })).toEqual({ above: false, maxHeight: 360 });
  });

  it('stays below, capped to the room, when neither side fits and below has more', () => {
    // 1100x700: the composer box ends at 440, the scroller spans 95..697.
    expect(fitAgentMenu({ top: 322, bottom: 440 }, 379, { top: 95, bottom: 697 })).toEqual({ above: false, maxHeight: 243 });
  });

  it('flips above when it does not fit below and there is more room above', () => {
    expect(fitAgentMenu({ top: 420, bottom: 540 }, 379, { top: 90, bottom: 640 })).toEqual({ above: true, maxHeight: 316 });
  });

  it('a short menu that fits below is not flipped', () => {
    expect(fitAgentMenu({ top: 322, bottom: 440 }, 180, { top: 95, bottom: 697 })).toEqual({ above: false, maxHeight: 243 });
  });

  it('never caps below a usable height', () => {
    expect(fitAgentMenu({ top: 100, bottom: 220 }, 379, { top: 90, bottom: 260 }).maxHeight).toBe(120);
  });

  it('the open menu carries the cap, and the wheel at its end does not reach the page', () => {
    const { pop } = openAgentPicker();
    expect(pop.style.maxHeight).not.toBe('');
    expect(pop.dataset.side).toBe('below');
    const down = new WheelEvent('wheel', { deltaY: 40, bubbles: true, cancelable: true });
    pop.dispatchEvent(down); // jsdom: nothing to scroll, so already at the end
    expect(down.defaultPrevented).toBe(true);
  });
});

describe('WorkbenchComposer — thinking level in the UI language (2026-12-02)', () => {
  const ENTRY = [{
    slug: 'claude-code', config: { effort: 'medium' },
    param_schema: { effort: { allowed: ['low', 'medium', 'high'] } },
  }];
  async function modelLineOf(locale: 'en' | 'zh') {
    localStorage.setItem('orbital.locale', locale);
    vi.mocked(api).mockImplementation(((path: string) =>
      Promise.resolve(path.includes('/settings/sub-agents') ? ENTRY : [])) as never);
    render(
      <LocaleProvider>
        <WorkbenchComposer projects={PROJECTS} agents={WORKERS} onSend={vi.fn()} />
      </LocaleProvider>,
    );
    fireEvent.click(screen.getByTestId('wb-chip-agent'));
    await act(async () => { await Promise.resolve(); });
    const row = screen.getAllByRole('option').find((o) => o.textContent?.includes('Claude Code'))!;
    return row.querySelector('.wb-n2')?.textContent;
  }
  afterEach(() => {
    localStorage.removeItem('orbital.locale');
    vi.mocked(api).mockImplementation((() => Promise.resolve([])) as never);
  });

  it('zh: the level is translated', async () => {
    expect(await modelLineOf('zh')).toBe('默认 · 中');
  });

  it('en keeps the agent word', async () => {
    expect(await modelLineOf('en')).toBe('Default · medium');
  });
});

describe('WorkbenchComposer — a long paste', () => {
  function paste(el: HTMLElement, text: string) {
    fireEvent.paste(el, { clipboardData: { items: [], getData: () => text } });
  }

  it('becomes a chip; a paste-only task sends it as `pasted`, no files, and the chip leaves after', async () => {
    const onSend = vi.fn((_choice: SendChoice, _up: unknown) => Promise.resolve(true));
    render(<WorkbenchComposer projects={PROJECTS} agents={[]} onSend={onSend} />);
    const input = screen.getByTestId('wb-composer-input');
    const long = Array(50).fill('row').join('\n');
    paste(input, long);
    expect(input).toHaveValue('');
    expect(screen.getByTestId('wb-chip-strip').querySelector('[data-pasted="true"]')).not.toBeNull();
    expect(screen.getByTestId('wb-composer-send')).not.toBeDisabled();
    await act(async () => { fireEvent.keyDown(input, { key: 'Enter', keyCode: 13 }); });
    expect(onSend).toHaveBeenCalledTimes(1);
    expect(onSend.mock.calls[0][0]).toMatchObject({ text: '', files: [], pasted: [long] });
    expect(screen.queryByTestId('wb-chip-strip')).toBeNull();
  });

  it('a short paste stays in the field', () => {
    render(<WorkbenchComposer projects={PROJECTS} agents={[]} onSend={vi.fn()} />);
    const input = screen.getByTestId('wb-composer-input');
    paste(input, 'short');
    expect(screen.queryByTestId('wb-chip-strip')).toBeNull();
  });
});

describe('WorkbenchComposer — a failed file blocks the send', () => {
  afterEach(() => { delete window.__ORBITAL_ANYWHERE__; });

  it('even beside a good one and typed text; removing it unblocks', async () => {
    window.__ORBITAL_ANYWHERE__ = true; // through the relay: a 10 MB cap
    const onSend = vi.fn((_choice: SendChoice, _up: unknown) => Promise.resolve(true));
    render(<WorkbenchComposer projects={PROJECTS} agents={[]} onSend={onSend} />);
    const big = new File(['x'], 'big.pdf');
    Object.defineProperty(big, 'size', { value: 11 * 1024 * 1024 });
    fireEvent.change(screen.getByTestId('wb-attach-input'), { target: { files: [new File(['x'], 'ok.txt'), big] } });
    const input = screen.getByTestId('wb-composer-input');
    fireEvent.change(input, { target: { value: 'read these' } });
    expect(screen.getByTestId('wb-composer-send')).toBeDisabled();
    expect(screen.getByTestId('wb-attach-error')).toHaveTextContent('A file failed to attach. Remove it or retry');
    await act(async () => { fireEvent.keyDown(input, { key: 'Enter', keyCode: 13 }); });
    expect(onSend).not.toHaveBeenCalled();
    fireEvent.click(screen.getAllByLabelText('Remove attachment')[1]);
    await act(async () => { fireEvent.click(screen.getByTestId('wb-composer-send')); });
    expect(onSend.mock.calls[0][0].files).toMatchObject([{ filename: 'ok.txt' }]);
  });
});
