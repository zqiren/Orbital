// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { render, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import { usePeopleSync } from './store';

const handlers = new Map<string, () => void>();
const ws = { connectionState: 'connected', on: (e: string, fn: () => void) => { handlers.set(e, fn); }, off: vi.fn() };
vi.mock('../hooks/useWebSocket', () => ({ useWebSocket: () => ws }));

afterEach(() => { vi.unstubAllGlobals(); });

it('reads the people again when the connection others use changes', async () => {
  const fetched = vi.fn(async () => new Response(JSON.stringify({ contacts: [], requests: [] })));
  vi.stubGlobal('fetch', fetched);
  const Sync = () => { usePeopleSync(); return null; };
  render(<Sync />);
  await waitFor(() => expect(fetched).toHaveBeenCalledTimes(2));
  handlers.get('phone.anywhere.changed')?.();
  await waitFor(() => expect(fetched).toHaveBeenCalledTimes(4));
});
