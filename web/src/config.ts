// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

import { isNotPairedBody, notifyNotPaired } from './pairing';

declare global {
  interface Window {
    __AGENT_OS_LOCAL__?: boolean;
    __ORBITAL_REMOTE__?: boolean;
    /** The page came through the mobile relay (spec 211). */
    __ORBITAL_ANYWHERE__?: boolean;
  }
}

/**
 * True when this page runs on a device other than the computer: a paired
 * phone on the Wi-Fi or away from home (spec 211). The daemon sets the flag in
 * the page it serves to a non-local caller. Such a device may upload from its
 * own storage, is offered notifications, and is refused the computer-only
 * actions (reveal in Finder, in-app update), which the daemon also refuses.
 */
export const isRemotePhone: boolean =
  typeof window !== 'undefined' && window.__ORBITAL_REMOTE__ === true;

export const BASE_URL: string =
  import.meta.env.VITE_API_URL || window.location.origin;

export const WS_URL: string =
  BASE_URL.replace(/^http/, 'ws') + '/ws';

export async function api<T = unknown>(
  path: string,
  options?: RequestInit,
): Promise<T> {
  const headers: Record<string, string> = {
    ...(options?.headers as Record<string, string>),
  };

  if (
    options?.body &&
    typeof options.body === 'string' &&
    !headers['Content-Type']
  ) {
    headers['Content-Type'] = 'application/json';
  }

  const response = await fetch(BASE_URL + path, { ...options, headers });

  if (!response.ok) {
    const body = await response.text();
    if (isNotPairedBody(response.status, body)) notifyNotPaired();
    let detail: string;
    try {
      const parsed = JSON.parse(body);
      detail = parsed.detail
        ? typeof parsed.detail === 'string'
          ? parsed.detail
          : JSON.stringify(parsed.detail)
        : body;
    } catch {
      detail = body;
    }
    throw new ApiError(response.status, detail);
  }

  const text = await response.text();
  if (!text) return undefined as T;
  try {
    return JSON.parse(text) as T;
  } catch (e) {
    console.error('[api] JSON parse failed:', e, 'Response length:', text.length, 'First 200 chars:', text.slice(0, 200));
    throw new ApiError(0, `Invalid JSON response (${text.length} bytes)`);
  }
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public detail: string,
  ) {
    super(detail);
    this.name = 'ApiError';
  }
}

/** Fetch JSON with X-Total-Count header (for paginated endpoints). */
export async function apiWithTotal<T = unknown>(
  path: string,
  options?: { signal?: AbortSignal },
): Promise<{ data: T; total: number }> {
  const response = await fetch(BASE_URL + path, { signal: options?.signal });
  if (!response.ok) {
    const body = await response.text();
    if (isNotPairedBody(response.status, body)) notifyNotPaired();
    throw new ApiError(response.status, body);
  }
  const total = parseInt(response.headers.get('X-Total-Count') ?? '0', 10);
  const text = await response.text();
  if (!text) return { data: [] as unknown as T, total };
  try {
    return { data: JSON.parse(text) as T, total };
  } catch (e) {
    console.error('[apiWithTotal] JSON parse failed:', e, 'len:', text.length);
    throw new ApiError(0, `Invalid JSON response (${text.length} bytes)`);
  }
}

/** Fetch raw bytes (spec 090 document preview) under the same URL rules as `api`. */
export async function apiBytes(
  path: string,
  options?: { signal?: AbortSignal },
): Promise<ArrayBuffer> {
  const response = await fetch(BASE_URL + path, { signal: options?.signal });
  if (!response.ok) {
    const body = await response.text();
    if (isNotPairedBody(response.status, body)) notifyNotPaired();
    let detail = body;
    try {
      const parsed = JSON.parse(body);
      if (typeof parsed.detail === 'string') detail = parsed.detail;
    } catch {
      // not JSON — keep the raw body
    }
    throw new ApiError(response.status, detail);
  }
  return response.arrayBuffer();
}
