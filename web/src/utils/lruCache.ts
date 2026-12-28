// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * A Map with a least-recently-used cap, for the module-level caches that live
 * as long as the window. `get` and `set` make an entry the most recent;
 * `peek` does not. A key someone retains (the session on screen, a mounted
 * reader) is never evicted, even over the cap; the cap is applied again when
 * it is released.
 */

/** Sessions kept by each per-session chat cache: switching between the ones
 *  in use stays instant, an older one loads as on a first visit. */
export const RECENT_SESSIONS = 20;

export interface LruLimits<V> {
  maxEntries: number;
  /** Total size, by `sizeOf`. Unset: only the entry count is capped. */
  maxBytes?: number;
  sizeOf?: (value: V) => number;
}

export class LruCache<V> {
  /** Oldest use first (a Map iterates in insertion order). */
  private readonly entries = new Map<string, V>();
  private readonly retained = new Map<string, number>();
  private readonly limits: LruLimits<V>;
  private bytes = 0;

  constructor(limits: LruLimits<V>) {
    this.limits = limits;
  }

  get size(): number {
    return this.entries.size;
  }

  /** Read without counting as a use (safe during render). */
  peek(key: string): V | undefined {
    return this.entries.get(key);
  }

  get(key: string): V | undefined {
    const value = this.entries.get(key);
    if (value !== undefined) this.touch(key, value);
    return value;
  }

  set(key: string, value: V): void {
    const old = this.entries.get(key);
    if (old !== undefined) this.bytes -= this.sizeOf(old);
    this.bytes += this.sizeOf(value);
    this.touch(key, value);
    this.evict(key);
  }

  delete(key: string): void {
    const old = this.entries.get(key);
    if (old === undefined) return;
    this.bytes -= this.sizeOf(old);
    this.entries.delete(key);
  }

  /** Keep `key` (present now or set later) until the returned release. */
  retain(key: string): () => void {
    this.retained.set(key, (this.retained.get(key) ?? 0) + 1);
    this.get(key);
    let released = false;
    return () => {
      if (released) return;
      released = true;
      const left = (this.retained.get(key) ?? 1) - 1;
      if (left > 0) this.retained.set(key, left);
      else this.retained.delete(key);
      this.get(key); // it was in use until now
      this.evict();
    };
  }

  /** Drops the entries; whoever retains a key still retains it. */
  clear(): void {
    this.entries.clear();
    this.bytes = 0;
  }

  private sizeOf(value: V): number {
    return this.limits.sizeOf?.(value) ?? 0;
  }

  private touch(key: string, value: V): void {
    this.entries.delete(key);
    this.entries.set(key, value);
  }

  private over(): boolean {
    const { maxEntries, maxBytes = Infinity } = this.limits;
    return this.entries.size > maxEntries || this.bytes > maxBytes;
  }

  /** `justSet` stays: evicting what was only now stored helps nobody. */
  private evict(justSet?: string): void {
    if (!this.over()) return;
    for (const [key, value] of this.entries) {
      if (key === justSet || this.retained.has(key)) continue;
      this.entries.delete(key);
      this.bytes -= this.sizeOf(value);
      if (!this.over()) return;
    }
  }
}
