// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Spec 225 §5.3.6.5 — a card's thumbnail, drawn in the client from the bytes
 * the preview already fetches (no thumbnail route on the daemon; a phone
 * through the relay fetches bytes, never a bare `<img src>` at a daemon URL).
 *
 * Lazy: nothing is asked for until the card comes near the screen; at most
 * three are fetched at once; a drawn thumbnail is kept in memory by
 * `project + path + time`, so scrolling back or reopening the page draws it
 * at once. Any failure, and every format with no cheap engine, falls back to
 * the type's icon.
 *  - image: the file itself, up to 5 MB;
 *  - markdown: its first 40 lines, rendered by the chat's MarkdownContent;
 *  - html: the preview's sandboxed iframe (opaque origin, the same CSP),
 *    scaled down, mounted only while on screen, at most 12 at once;
 *  - pdf: its first page through the lazily loaded pdf.js;
 *  - xlsx / xls up to 2 MB: its first rows through SheetJS (the preview's
 *    worker);
 *  - docx, doc, decks and Apple formats: the icon.
 */

import { memo, useEffect, useRef, useState, type IframeHTMLAttributes, type ReactNode } from 'react';
import { File, FileText, Globe, Image as ImageIcon, Presentation, Sheet } from '../icons';
import { api, apiBytes } from '../../config';
import { fileContentPath } from '../../hooks/useFiles';
import type { FileContent } from '../../types';
import MarkdownContent from '../MarkdownContent';
import { LruCache } from '../../utils/lruCache';
import type { ArtifactItem, ArtifactKind } from './artifactsModel';

const IMAGE_MAX = 5 * 1024 * 1024;
const TEXT_MAX = 1024 * 1024;
const PDF_MAX = 20 * 1024 * 1024;
const SHEET_MAX = 2 * 1024 * 1024;
const MD_LINES = 40;
const LIVE_FRAMES = 12;
const CONCURRENCY = 3;
const HTML_IFRAME_CSP =
  "default-src 'none'; script-src 'unsafe-inline' https:; " +
  "style-src 'unsafe-inline'; img-src data: https:; font-src data:";

type ThumbData =
  | { k: 'img'; src: string }
  | { k: 'md'; text: string }
  | { k: 'html'; html: string }
  | { k: 'page'; src: string }
  | { k: 'sheet'; rows: string[][] }
  | { k: 'none' };

export function TypeIcon({ kind, size = 13 }: { kind: ArtifactKind; size?: number }) {
  const p = { size, 'aria-hidden': true as const };
  switch (kind) {
    case 'image': return <ImageIcon {...p} />;
    case 'html': return <Globe {...p} />;
    case 'deck': return <Presentation {...p} />;
    case 'sheet': return <Sheet {...p} />;
    case 'md': case 'pdf': case 'doc': return <FileText {...p} />;
    default: return <File {...p} />;
  }
}

// -- the cache and the queue ---------------------------------------------------

// The cap: a card near the screen redraws from here, so it must hold a full
// Artifacts grid and a long scroll back (a few dozen cards a screen). Most
// thumbnails are small and meet the count; the bytes are for large images
// (5 MB is ~7 MB as base64), which would otherwise add up to gigabytes. A
// mounted card holds its own data, so eviction never blanks one.
const CACHE_ENTRIES = 400;
const CACHE_BYTES = 128 * 1024 * 1024;

/** About what the entry holds in memory: text can take two bytes a character,
 *  a base64 image takes one. */
function thumbBytes(d: ThumbData): number {
  switch (d.k) {
    case 'img': case 'page': return d.src.length;
    case 'md': return d.text.length * 2;
    case 'html': return d.html.length * 2;
    case 'sheet': return d.rows.reduce((n, r) => n + r.reduce((m, c) => m + c.length * 2, 0), 0);
    default: return 0;
  }
}

const cache = new LruCache<ThumbData>({ maxEntries: CACHE_ENTRIES, maxBytes: CACHE_BYTES, sizeOf: thumbBytes });
const inflight = new Map<string, Promise<ThumbData>>();
let running = 0;
const waiting: Array<() => void> = [];

function slot<T>(work: () => Promise<T>): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    const go = () => {
      running += 1;
      work().then(resolve, reject).finally(() => {
        running -= 1;
        waiting.shift()?.();
      });
    };
    if (running < CONCURRENCY) go();
    else waiting.push(go);
  });
}

function keyOf(projectId: string, item: ArtifactItem): string {
  return `${projectId}\u0000${item.path}\u0000${item.at}\u0000${item.mtime}`;
}

function cachedThumb(projectId: string, item: ArtifactItem): ThumbData | undefined {
  return cache.get(keyOf(projectId, item));
}

function loadThumb(projectId: string, item: ArtifactItem): Promise<ThumbData> {
  const key = keyOf(projectId, item);
  const done = cache.get(key);
  if (done) return Promise.resolve(done);
  const running = inflight.get(key);
  if (running) return running;
  const p = slot(() => draw(projectId, item)).catch((): ThumbData => ({ k: 'none' })).then((d) => {
    cache.set(key, d);
    inflight.delete(key);
    return d;
  });
  inflight.set(key, p);
  return p;
}

async function envelope(projectId: string, path: string): Promise<FileContent> {
  return api<FileContent>(fileContentPath(projectId, path));
}

async function draw(projectId: string, item: ArtifactItem): Promise<ThumbData> {
  switch (item.kind) {
    case 'image': {
      if (item.size > IMAGE_MAX) return { k: 'none' };
      const fc = await envelope(projectId, item.path);
      if (fc.type !== 'image' || !fc.content) return { k: 'none' };
      return { k: 'img', src: `data:${fc.mime ?? 'image/png'};base64,${fc.content}` };
    }
    case 'md': {
      if (item.size > TEXT_MAX) return { k: 'none' };
      const fc = await envelope(projectId, item.path);
      const text = typeof fc.content === 'string' ? fc.content.split('\n').slice(0, MD_LINES).join('\n') : '';
      return text.trim() ? { k: 'md', text } : { k: 'none' };
    }
    case 'html': {
      if (item.size > TEXT_MAX) return { k: 'none' };
      const fc = await envelope(projectId, item.path);
      return fc.content ? { k: 'html', html: fc.content } : { k: 'none' };
    }
    case 'pdf': {
      if (item.size > PDF_MAX) return { k: 'none' };
      const fc = await envelope(projectId, item.path);
      if (!fc.preview_url || fc.preview_unavailable) return { k: 'none' };
      const bytes = await apiBytes(fc.preview_url);
      const src = await pdfFirstPage(bytes);
      return src ? { k: 'page', src } : { k: 'none' };
    }
    case 'sheet': {
      const low = item.name.toLowerCase();
      if (item.size > SHEET_MAX || !(low.endsWith('.xlsx') || low.endsWith('.xls'))) return { k: 'none' };
      const fc = await envelope(projectId, item.path);
      if (!fc.preview_url || fc.preview_unavailable) return { k: 'none' };
      const bytes = await apiBytes(fc.preview_url);
      const rows = await sheetFirstRows(bytes, low.endsWith('.xls') ? 'xls' : 'xlsx', item.name);
      return rows.length ? { k: 'sheet', rows } : { k: 'none' };
    }
    default:
      return { k: 'none' };
  }
}

// -- engines (loaded only when a thumbnail needs one) ---------------------------

type PdfModule = typeof import('pdfjs-dist/legacy/build/pdf.mjs');
let pdfReady: Promise<{ pdfjs: PdfModule; worker: unknown }> | null = null;

function pdfEngine() {
  if (!pdfReady) {
    pdfReady = (async () => {
      const pdfjs = await import('pdfjs-dist/legacy/build/pdf.mjs');
      const { default: PdfWorker } = await import('pdfjs-dist/legacy/build/pdf.worker.min.mjs?worker');
      const port = new PdfWorker();
      const worker = new pdfjs.PDFWorker({ port } as unknown as ConstructorParameters<typeof pdfjs.PDFWorker>[0]);
      return { pdfjs, worker };
    })();
  }
  return pdfReady;
}

async function pdfFirstPage(bytes: ArrayBuffer): Promise<string | null> {
  const { pdfjs, worker } = await pdfEngine();
  const { pdfDocumentOptions } = await import('../preview/pdfDocumentOptions');
  const base = new URL(`${import.meta.env.BASE_URL}pdfjs-${pdfjs.version}/`, window.location.href).href;
  const task = pdfjs.getDocument({ ...pdfDocumentOptions(new Uint8Array(bytes), base), worker } as Parameters<typeof pdfjs.getDocument>[0]);
  task.onPassword = () => { void task.destroy(); };
  try {
    const doc = await task.promise;
    const page = await doc.getPage(1);
    const unit = page.getViewport({ scale: 1 });
    const viewport = page.getViewport({ scale: 360 / unit.width });
    const canvas = document.createElement('canvas');
    canvas.width = Math.ceil(viewport.width);
    canvas.height = Math.ceil(viewport.height);
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    await page.render({ canvasContext: ctx, viewport, canvas } as unknown as Parameters<typeof page.render>[0]).promise;
    const src = canvas.toDataURL('image/png');
    void task.destroy();
    return src;
  } catch {
    return null;
  }
}

async function sheetFirstRows(bytes: ArrayBuffer, format: 'xlsx' | 'xls', name: string): Promise<string[][]> {
  const { default: SheetWorker } = await import('../preview/sheetWorker?worker');
  const worker: Worker = new SheetWorker();
  try {
    const res = await new Promise<import('../preview/sheetWorker').SheetWorkerResponse>((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('timeout')), 8000);
      worker.onmessage = (e) => { clearTimeout(timer); resolve(e.data); };
      worker.onerror = () => { clearTimeout(timer); reject(new Error('worker')); };
      worker.postMessage({ bytes, format, name }, [bytes]);
    });
    if (!res.ok) return [];
    const first = res.model.sheets[0];
    return first ? first.rows.slice(0, 6).map((r) => r.slice(0, 4)) : [];
  } finally {
    worker.terminate();
  }
}

// -- on screen ------------------------------------------------------------------

function useOnScreen(ref: React.RefObject<HTMLElement | null>, margin = '240px'): boolean {
  const [on, setOn] = useState(() => typeof IntersectionObserver === 'undefined');
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof IntersectionObserver === 'undefined') return;
    const io = new IntersectionObserver(([e]) => setOn(e.isIntersecting), { rootMargin: margin });
    io.observe(el);
    return () => io.disconnect();
  }, [ref, margin]);
  return on;
}

// Live HTML iframes: a few at once, the rest wait as icons.
const liveFrames = new Set<symbol>();
const frameWaiters = new Set<() => void>();
function claimFrame(id: symbol): boolean {
  if (liveFrames.has(id)) return true;
  if (liveFrames.size >= LIVE_FRAMES) return false;
  liveFrames.add(id);
  return true;
}
function releaseFrame(id: symbol) {
  if (liveFrames.delete(id)) frameWaiters.forEach((fn) => fn());
}

function HtmlFrame({ html, title }: { html: string; title: string }) {
  const box = useRef<HTMLDivElement>(null);
  const on = useOnScreen(box, '0px');
  const [scale, setScale] = useState(0.12);
  const [id] = useState(() => Symbol('frame'));
  const [live, setLive] = useState(false);
  useEffect(() => {
    if (!on) return;
    const tryClaim = () => setLive(claimFrame(id));
    tryClaim();
    frameWaiters.add(tryClaim);
    return () => { frameWaiters.delete(tryClaim); releaseFrame(id); };
  }, [on, id]);
  useEffect(() => {
    const el = box.current;
    if (!el || typeof ResizeObserver === 'undefined') return;
    const ro = new ResizeObserver(() => setScale(el.clientWidth / 1280 || 0.12));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return (
    <div ref={box} className="th-frame" aria-hidden="true">
      {on && live ? (
        <iframe
          title={title}
          srcDoc={html}
          sandbox="allow-scripts"
          referrerPolicy="no-referrer"
          tabIndex={-1}
          loading="lazy"
          style={{ transform: `scale(${scale})` }}
          {...({ csp: HTML_IFRAME_CSP } as unknown as IframeHTMLAttributes<HTMLIFrameElement>)}
        />
      ) : (
        <span className="th-icon"><Globe size={22} /></span>
      )}
    </div>
  );
}

function Drawn({ data, item }: { data: ThumbData; item: ArtifactItem }): ReactNode {
  switch (data.k) {
    case 'img':
      return <img className="th-img" src={data.src} alt="" draggable={false} />;
    case 'md':
      return (
        <div className="th-doc">
          <div className="th-md"><MarkdownContent content={data.text} /></div>
        </div>
      );
    case 'html':
      return <HtmlFrame html={data.html} title={item.name} />;
    case 'page':
      return <div className="th-page"><img src={data.src} alt="" draggable={false} /></div>;
    case 'sheet':
      return (
        <table className="th-sheet"><tbody>
          {data.rows.map((r, i) => (
            <tr key={i}>{Array.from({ length: 4 }, (_, c) => <td key={c}>{r[c] ?? ''}</td>)}</tr>
          ))}
        </tbody></table>
      );
    default:
      return <span className="th-icon"><TypeIcon kind={item.kind} size={22} /></span>;
  }
}

/** A thumbnail, lazy. `eager` skips the on-screen wait (the "+N" mosaic). */
export default memo(function Thumb({ projectId, item }: { projectId: string; item: ArtifactItem }) {
  const ref = useRef<HTMLDivElement>(null);
  const near = useOnScreen(ref);
  const [data, setData] = useState<ThumbData | undefined>(() => cachedThumb(projectId, item));
  useEffect(() => {
    if (data || !near) return;
    let live = true;
    void loadThumb(projectId, item).then((d) => { if (live) setData(d); });
    return () => { live = false; };
  }, [near, data, projectId, item]);
  return (
    <div ref={ref} className="th-box" data-kind={item.kind} data-drawn={data ? data.k : 'wait'} inert>
      {data ? <Drawn data={data} item={item} /> : null}
    </div>
  );
});
