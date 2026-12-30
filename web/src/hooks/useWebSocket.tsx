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

// Liveness (B1). The server sends an app-level ping every 30 s, so an open
// socket that has delivered nothing for longer than that is suspect: iOS
// freezes a backgrounded page, and the socket can come back half-open, still
// OPEN with nothing arriving and nothing noticing.
/** On becoming visible / pageshow / online: silence past this → reconnect now. */
export const WS_RESUME_STALE_MS = 35_000;
/** While visible: silence past this → reconnect (the watchdog). */
export const WS_WATCHDOG_STALE_MS = 45_000;
/** How often the visible-page watchdog looks. */
export const WS_WATCHDOG_INTERVAL_MS = 5_000;
/** A connect attempt still not open after this is abandoned for a fresh one. */
export const WS_CONNECT_TIMEOUT_MS = 10_000;
/** First retry delay; doubles per failed attempt up to the cap. */
const BACKOFF_MIN_MS = 1000;
const BACKOFF_MAX_MS = 30000;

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
  const backoffRef = useRef(BACKOFF_MIN_MS);
  const subscribedIdsRef = useRef<string[]>([]);
  const mountedRef = useRef(true);
  // When the current socket last delivered a frame (any frame, the server's
  // ping included), or opened; and when the current attempt started.
  const lastFrameAtRef = useRef(Date.now());
  const connectStartedAtRef = useRef(Date.now());
  // This device was refused as unpaired: nothing reconnects it.
  const haltedRef = useRef(false);
  // `connecting` from the start: the mount effect connects at once, so a
  // `disconnected` here would be a drop that never happened (spec 240).
  const [connectionState, setConnectionState] = useState<ConnectionState>('connecting');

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
    connectStartedAtRef.current = Date.now();
    const ws = new WebSocket(WS_URL);

    ws.onopen = () => {
      if (!mountedRef.current) return;
      setConnectionState('connected');
      backoffRef.current = BACKOFF_MIN_MS;
      lastFrameAtRef.current = Date.now();
      sendVisibility();
      if (subscribedIdsRef.current.length > 0) {
        sendSubscribe(subscribedIdsRef.current);
      }
    };

    ws.onmessage = (e) => {
      if (!mountedRef.current) return;
      lastFrameAtRef.current = Date.now();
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
        haltedRef.current = true;
        notifyNotPaired();
        return;
      }
      clearReconnectTimer();
      const delay = backoffRef.current;
      backoffRef.current = Math.min(delay * 2, BACKOFF_MAX_MS);
      reconnectTimerRef.current = setTimeout(async () => {
        reconnectTimerRef.current = null;
        if (!mountedRef.current) return;
        // A refused upgrade looks like any dropped socket. Ask before
        // retrying: an unpaired device stops here instead of retrying forever.
        try {
          const r = await fetch(`${BASE_URL}/api/v2/pairing/me`, { cache: 'no-store' });
          if (r.status === 401) {
            haltedRef.current = true;
            notifyNotPaired();
            return;
          }
        } catch {
          // daemon unreachable: keep retrying
        }
        // A forced reconnect may have replaced the socket meanwhile.
        if (mountedRef.current && wsRef.current === null) connect();
      }, delay);
    };

    ws.onerror = () => {
      ws.close();
    };

    wsRef.current = ws;
  }, [dispatch, sendSubscribe, clearReconnectTimer, sendVisibility]);

  useEffect(() => {
    document.addEventListener('visibilitychange', sendVisibility);
    return () => document.removeEventListener('visibilitychange', sendVisibility);
  }, [sendVisibility]);

  // Drop the current socket (whatever its state) and connect again now,
  // with the backoff back at its minimum. The only path that replaces a
  // socket out of turn, so one attempt is in flight at a time: callers
  // leave a young CONNECTING socket alone.
  const reconnectNow = useCallback(() => {
    if (!mountedRef.current || haltedRef.current) return;
    clearReconnectTimer();
    backoffRef.current = BACKOFF_MIN_MS;
    connect();
  }, [connect, clearReconnectTimer]);

  // Is the socket worth keeping? `staleMs` is how long an OPEN socket may
  // have been silent; a connect attempt that never opened is not worth it
  // either. A missing or closing socket is replaced on `resume` (its retry
  // may be waiting out a long backoff); the watchdog leaves a scheduled
  // retry to its backoff, so a daemon that is down is not hammered.
  const checkLiveness = useCallback((staleMs: number, resume: boolean) => {
    if (!mountedRef.current || haltedRef.current) return;
    const ws = wsRef.current;
    const now = Date.now();
    if (ws === null || ws.readyState === WebSocket.CLOSING || ws.readyState === WebSocket.CLOSED) {
      if (resume || reconnectTimerRef.current === null) reconnectNow();
      return;
    }
    if (ws.readyState === WebSocket.CONNECTING) {
      if (now - connectStartedAtRef.current > WS_CONNECT_TIMEOUT_MS) reconnectNow();
      return;
    }
    if (now - lastFrameAtRef.current > staleMs) reconnectNow();
  }, [reconnectNow]);

  // Coming back (B1): the page shown again (visibilitychange, or pageshow
  // from the back-forward cache) or the network back. A socket that cannot
  // have survived is replaced at once instead of waiting for its close (iOS
  // often reports it late, or never) and then a backoff of up to 30 s.
  // While the page is visible, a watchdog replaces a socket silent past the
  // server's ping interval; a hidden page runs no watchdog.
  useEffect(() => {
    if (typeof document === 'undefined' || typeof window === 'undefined') return;
    let watchdog: ReturnType<typeof setInterval> | null = null;
    const startWatchdog = () => {
      if (watchdog !== null) return;
      watchdog = setInterval(() => checkLiveness(WS_WATCHDOG_STALE_MS, false), WS_WATCHDOG_INTERVAL_MS);
    };
    const stopWatchdog = () => {
      if (watchdog === null) return;
      clearInterval(watchdog);
      watchdog = null;
    };
    const onVisibility = () => {
      if (document.visibilityState === 'visible') {
        checkLiveness(WS_RESUME_STALE_MS, true);
        startWatchdog();
      } else {
        stopWatchdog();
      }
    };
    const onResume = () => checkLiveness(WS_RESUME_STALE_MS, true);
    if (document.visibilityState !== 'hidden') startWatchdog();
    document.addEventListener('visibilitychange', onVisibility);
    window.addEventListener('pageshow', onResume);
    window.addEventListener('online', onResume);
    return () => {
      stopWatchdog();
      document.removeEventListener('visibilitychange', onVisibility);
      window.removeEventListener('pageshow', onResume);
      window.removeEventListener('online', onResume);
    };
  }, [checkLiveness]);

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
