import { describe, expect, it } from 'vitest';
import { shownWorkerMode, workerModeInfo } from './workerMode';

const CLAUDE = {
  modes: [
    { id: 'default', name: 'Manual' },
    { id: 'plan', name: 'Plan' },
    { id: 'auto', name: 'Auto' },
    { id: 'bypassPermissions', name: 'Bypass Permissions', risky: true },
  ],
  default: 'auto',
};

describe('workerModeInfo', () => {
  it('reads the settings entry; an agent without modes has none', () => {
    expect(workerModeInfo({ permission_modes: CLAUDE })?.modes).toHaveLength(4);
    expect(workerModeInfo({ permission_modes: null })).toBeNull();
    expect(workerModeInfo({})).toBeNull();
    expect(workerModeInfo({ permission_modes: { modes: [], default: null } })).toBeNull();
  });
});

describe('shownWorkerMode', () => {
  const info = workerModeInfo({ permission_modes: CLAUDE })!;
  it('shows where a new worker starts with no pick', () => {
    expect(shownWorkerMode(info, null, null)?.name).toBe('Auto');
  });
  it('the conversation pick wins over the default', () => {
    expect(shownWorkerMode(info, 'default', null)?.name).toBe('Manual');
  });
  it('the agent’s own report wins: it left plan mode by itself', () => {
    expect(shownWorkerMode(info, 'plan', 'default')?.name).toBe('Manual');
  });
  it('a pick made here shows at once, until the worker reports again', () => {
    const recent = { mode: 'bypassPermissions', liveAtPick: 'auto' };
    expect(shownWorkerMode(info, 'bypassPermissions', 'auto', recent)?.id).toBe('bypassPermissions');
    // The worker took it, or moved on by itself: its report wins again.
    expect(shownWorkerMode(info, 'bypassPermissions', 'plan', recent)?.id).toBe('plan');
  });
  it('the riskiest mode carries its flag', () => {
    expect(shownWorkerMode(info, 'bypassPermissions', null)?.risky).toBe(true);
  });
  it('a reported mode the list lacks still reads as the agent named it', () => {
    expect(shownWorkerMode(info, null, 'dontAsk')).toEqual({ id: 'dontAsk', name: 'dontAsk' });
  });
});
