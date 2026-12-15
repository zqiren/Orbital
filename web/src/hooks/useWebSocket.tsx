// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { BASE_URL, WS_URL } from '../config';
import { CLOSE_REMOVED, notifyNotPaired } from '../pairing';
import type { WebSocketEvent } from '../types';

export type ConnectionState = 'connected' | 'connecting' | 'disconnected';

// Per-frame `[ws] received …` tracing. On in the Vite dev server only;
// production bundles compile this to `false` and the log is dead code.
const WS_FRAME_DEBUG: boolean = import.meta.env.DEV;

type EventType = WebSocketEvent['type'];
type ListenerFn = (event: WebSocketEvent) => void;

interface WebSocketContextValue {
  connectionState: ConnectionState;
  subscribe: (projectIds: string[]) => void;
  on: (type: EventType, fn: ListenerFn) => void;
  off: (type: EventType, fn: ListenerFn) => void;
}

const WebSocketContext = createContext<WebSocketContextValue | null>(null);

export function WebSocketProvider({ children }: { children: ReactNode }) {
  const wsRef = useRef<WebSocket | null>(null);
  const listenersRef = useRef<Map<EventType, Set<ListenerFn>>>(new Map());
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const backoffRef = useRef(1000);
  const subscribedIdsRef = useRef<string[]>([]);
  const mountedRef = useRef(true);
  const [connectionState, setConnectionState] = useState<ConnectionState>('disconnected');

  const clearReconnectTimer = useCallback(() => {
    if (reconnectTimerRef.current !== null) {
      clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = null;
    }
  }, []);

  const dispatch = useCallback((event: WebSocketEvent) => {
    const handlers = listenersRef.current.get(event.type);
    if (handlers) {
      handlers.forEach((fn) => fn(event));
    }
  }, []);

  const sendSubscribe = useCallback((ids: string[]) => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'subscribe', project_ids: ids }));
    }
  }, []);

  // Tell the computer whether this page is on screen. It skips a phone
  // notification only while the page is visible and answering pings, so a
  // lock is seen at once instead of after the ping window (~65 s).
  const sendVisibility = useCallback(() => {
    const ws = wsRef.current;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: 'visibility', hidden: document.visibilityState === 'hidden' }));
    }
  }, []);

  const connect = useCallback(() => {
    // Close any existing connection before creating a new one
    if (wsRef.current) {
      wsRef.current.onopen = null;
      wsRef.current.onmessage = null;
      wsRef.current.onclose = null;
      wsRef.current.onerror = null;
      wsRef.current.close();
      wsRef.current = null;
    }

    setConnectionState('connecting');
    const ws = new WebSocket(WS_URL);

    ws.onopen = () => {
      if (!mountedRef.current) return;
      setConnectionState('connected');
      backoffRef.current = 1000;
      sendVisibility();
      if (subscribedIdsRef.current.length > 0) {
        sendSubscribe(subscribedIdsRef.current);
      }
    };

    ws.onmessage = (e) => {
      if (!mountedRef.current) return;
      try {
        const parsed = JSON.parse(e.data);
        // Respond to server heartbeat
        if (parsed.type === 'ping') {
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: 'pong' }));
          }
          return;
        }
        // Unwrap legacy relay event envelope: {type: "event", event: {...}}
        const event: WebSocketEvent = (parsed.type === 'event' && parsed.event?.type)
          ? parsed.event
          : parsed;
        if (event.type) {
          const seq = (event as unknown as Record<string, unknown>).seq;
          // Per-frame trace is dev-only: release builds must keep the
          // console quiet (a streaming turn emits hundreds of deltas).
          if (
            WS_FRAME_DEBUG &&
            (event.type === 'chat.stream_delta' || event.type === 'agent.status')
          ) {
            console.log(`[ws] received type=${event.type} seq=${seq ?? ''}`);
          }
          dispatch(event);
        }
      } catch {
        // non-JSON or malformed message — ignore
      }
    };

    ws.onclose = (e) => {
      if (!mountedRef.current) return;
      wsRef.current = null;
      setConnectionState('disconnected');
      // Spec 210: this phone was removed on the computer. No retry; the
      // pairing gate shows the scan screen.
      if (e?.code === CLOSE_REMOVED) {
        notifyNotPaired();
        return;
      }
      const delay = backoffRef.current;
      backoffRef.current = Math.min(delay * 2, 30000);
      reconnectTimerRef.current = setTimeout(async () => {
        reconnectTimerRef.current = null;
        if (!mountedRef.current) return;
        // A refused upgrade looks like any dropped socket. Ask before
        // retrying: an unpaired device stops here instead of retrying forever.
        try {
          const r = await fetch(`${BASE_URL}/api/v2/pairing/me`, { cache: 'no-store' });
          if (r.status === 401) {
            notifyNotPaired();
            return;
          }
        } catch {
          // daemon unreachable: keep retrying
        }
        if (mountedRef.current) connect();
      }, delay);
    };

    ws.onerror = () => {
      ws.close();
    };

    wsRef.current = ws;
  }, [dispatch, sendSubscribe, sendVisibility]);

  useEffect(() => {
    document.addEventListener('visibilitychange', sendVisibility);
    return () => document.removeEventListener('visibilitychange', sendVisibility);
  }, [sendVisibility]);

  // Back on the network, or back on screen (a phone wakes, the computer may
  // be back): try now instead of waiting out the backoff (up to 30 s).
  useEffect(() => {
    const retryNow = () => {
      if (document.visibilityState === 'hidden') return;
      if (!mountedRef.current || wsRef.current || reconnectTimerRef.current === null) return;
      clearReconnectTimer();
      backoffRef.current = 1000;
      connect();
    };
    window.addEventListener('online', retryNow);
    document.addEventListener('visibilitychange', retryNow);
    return () => {
      window.removeEventListener('online', retryNow);
      document.removeEventListener('visibilitychange', retryNow);
    };
  }, [connect, clearReconnectTimer]);

  useEffect(() => {
    mountedRef.current = true;
    connect();
    return () => {
      mountedRef.current = false;
      clearReconnectTimer();
      if (wsRef.current) {
        // Null out handlers before closing to prevent any late async
        // callbacks from firing (e.g. onclose scheduling a reconnect)
        wsRef.current.onopen = null;
        wsRef.current.onmessage = null;
        wsRef.current.onclose = null;
        wsRef.current.onerror = null;
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, [connect, clearReconnectTimer]);

  const subscribe = useCallback(
    (projectIds: string[]) => {
      subscribedIdsRef.current = projectIds;
      sendSubscribe(projectIds);
    },
    [sendSubscribe],
  );

  const on = useCallback((type: EventType, fn: ListenerFn) => {
    let set = listenersRef.current.get(type);
    if (!set) {
      set = new Set();
      listenersRef.current.set(type, set);
    }
    set.add(fn);
  }, []);

  const off = useCallback((type: EventType, fn: ListenerFn) => {
    const set = listenersRef.current.get(type);
    if (set) {
      set.delete(fn);
      if (set.size === 0) listenersRef.current.delete(type);
    }
  }, []);

  const value: WebSocketContextValue = {
    connectionState,
    subscribe,
    on,
    off,
  };

  return (
    <WebSocketContext.Provider value={value}>
      {children}
    </WebSocketContext.Provider>
  );
}

export function useWebSocket(): WebSocketContextValue {
  const ctx = useContext(WebSocketContext);
  if (!ctx) {
    throw new Error('useWebSocket must be used within a WebSocketProvider');
  }
  return ctx;
}
