// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/** Cap on the whole uploaded name, in UTF-8 bytes (well under the 255-byte
 *  name limit of APFS/ext4/NTFS-via-UTF-8). */
const MAX_FILENAME_LEN = 200;

/** The upload cap of a page that came through the mobile relay. The daemon
 *  enforces the same number (files_v2.MAX_UPLOAD_BYTES). */
export const RELAY_UPLOAD_BYTES = 10 * 1024 * 1024;

/** The largest file this page may upload: no limit when it talks to the
 *  daemon directly (desktop app, local browser, phone on the same Wi-Fi). */
export function uploadCap(): number {
  return typeof window !== 'undefined' && window.__ORBITAL_ANYWHERE__ === true
    ? RELAY_UPLOAD_BYTES : Infinity;
}

export function timestampedName(originalName: string): string {
  const now = new Date();
  const pad = (n: number) => String(n).padStart(2, '0');
  const ts = [
    now.getFullYear(),
    '-',
    pad(now.getMonth() + 1),
    '-',
    pad(now.getDate()),
    'T',
    pad(now.getHours()),
    pad(now.getMinutes()),
    pad(now.getSeconds()),
  ].join('');

  // Strip any directory components — backslashes, slashes, dots that would
  // climb. We never want a name like "../evil.txt" to slip into FormData.
  const justBasename = originalName
    .replace(/\\/g, '/')
    .split('/')
    .pop() ?? originalName;

  // Sanitize: keep letters, digits and combining marks in any script (so
  // "周度DAU与新增.csv" or "résumé.pdf" keep their names), plus ".", "-",
  // "_"; replace everything else — whitespace, punctuation, symbols/emoji,
  // control and format characters, and the characters Windows/macOS refuse
  // in names (<>:"|?* and NUL) — with "-". NFC first so a decomposed macOS
  // name ("e" + U+0301) keeps its accent as one character. Disallow leading
  // dots so ".." doesn't survive intact. Tidy up dangling separators around
  // the file extension so we don't ship names like "My-Photo-2-.jpg" —
  // split, scrub each part, rejoin.
  const normalized = justBasename.normalize('NFC');
  const lastDot = normalized.lastIndexOf('.');
  const rawBase = lastDot > 0 ? normalized.slice(0, lastDot) : normalized;
  const rawExt = lastDot > 0 ? normalized.slice(lastDot + 1) : '';

  const scrub = (s: string) =>
    s
      .replace(/\.{2,}/g, '-')
      .replace(/[^\p{L}\p{N}\p{M}._-]+/gu, '-')
      .replace(/-+/g, '-')
      .replace(/^[-.]+/, '')
      .replace(/[-.]+$/, '');

  const baseClean = scrub(rawBase);
  const extClean = scrub(rawExt);
  let sanitized = extClean ? `${baseClean}.${extClean}` : baseClean;
  if (!sanitized) sanitized = 'file';

  // The cap is in UTF-8 bytes (a CJK character is 3, an astral one 4):
  // file systems limit a name to 255 bytes, not 255 characters. For ASCII
  // bytes == characters, so ASCII names truncate exactly as before.
  let combined = `${ts}-${sanitized}`;
  if (utf8Bytes(combined) > MAX_FILENAME_LEN) {
    // Keep the extension if there is one.
    const dotIdx = sanitized.lastIndexOf('.');
    const ext = dotIdx >= 0 ? sanitized.slice(dotIdx) : '';
    const prefix = `${ts}-`;
    const room = MAX_FILENAME_LEN - prefix.length - utf8Bytes(ext);
    const base = truncateUtf8(
      sanitized.slice(0, dotIdx >= 0 ? dotIdx : sanitized.length),
      Math.max(1, room),
    );
    combined = `${prefix}${base}${ext}`;
    // An extension too long to keep: cut the whole name instead.
    if (utf8Bytes(combined) > MAX_FILENAME_LEN) {
      combined = truncateUtf8(combined, MAX_FILENAME_LEN);
    }
  }

  return combined;
}

const utf8Encoder = new TextEncoder();

function utf8Bytes(s: string): number {
  return utf8Encoder.encode(s).length;
}

/** Longest prefix of `s` that fits in `maxBytes` UTF-8 bytes, cut on a code
 *  point boundary (never half a surrogate pair). Always keeps at least the
 *  first code point, matching the old `slice(0, Math.max(1, room))`. */
function truncateUtf8(s: string, maxBytes: number): string {
  let out = '';
  let used = 0;
  for (const ch of s) {
    const n = utf8Bytes(ch);
    if (used + n > maxBytes && out) break;
    out += ch;
    used += n;
  }
  return out;
}

export function humanSize(bytesCount: number): string {
  if (bytesCount < 1024) return `${bytesCount} B`;
  if (bytesCount < 1024 * 1024) return `${(bytesCount / 1024).toFixed(1)} KB`;
  if (bytesCount < 1024 * 1024 * 1024) {
    return `${(bytesCount / (1024 * 1024)).toFixed(1)} MB`;
  }
  return `${(bytesCount / (1024 * 1024 * 1024)).toFixed(1)} GB`;
}

export interface UploadParams {
  projectId: string;
  file: File;
  baseUrl: string;
  onProgress?: (pct: number) => void;
}

export interface UploadResult {
  path: string;
  size: number;
}

/**
 * Upload a single file to <baseUrl>/api/v2/projects/<id>/files/upload?path=/uploads/.
 *
 * Uses XMLHttpRequest so we can fire progress events — fetch's upload-progress
 * support is not portable. The file is renamed to a timestamp-prefixed
 * filename before being added to the multipart form, so the server-side
 * file.filename is the sanitised, timestamped form.
 */
export function uploadFile(params: UploadParams): Promise<UploadResult> {
  const { projectId, file, baseUrl, onProgress } = params;
  return new Promise<UploadResult>((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    // notify=false: this is a chat-composer attachment. The file is delivered
    // inline in the outgoing message, so the server must NOT enqueue a separate
    // "read this file" queue item (that would double-process the file, and
    // orphans a task if the attachment is never sent). The file explorer uses
    // its own request without this flag and keeps the default notify=true.
    const url = `${baseUrl}/api/v2/projects/${encodeURIComponent(projectId)}/files/upload?path=/uploads/&notify=false`;
    xhr.open('POST', url);

    if (onProgress) {
      xhr.upload.onprogress = (e: ProgressEvent) => {
        if (e.lengthComputable && e.total > 0) {
          onProgress((e.loaded / e.total) * 100);
        }
      };
    }

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try {
          const body = JSON.parse(xhr.responseText) as UploadResult;
          resolve(body);
        } catch {
          reject(new Error(`Upload succeeded but response was not JSON (status ${xhr.status})`));
        }
        return;
      }
      let detail = xhr.responseText;
      try {
        const parsed = JSON.parse(xhr.responseText);
        detail = parsed.detail ?? xhr.responseText;
      } catch {
        // keep raw text
      }
      reject(new Error(`Upload failed (${xhr.status}): ${detail || 'unknown error'}`));
    };

    xhr.onerror = () => reject(new Error('Upload failed: network error'));
    xhr.onabort = () => reject(new Error('Upload aborted'));

    const renamed = timestampedName(file.name);
    const fd = new FormData();
    fd.append('file', file, renamed);
    xhr.send(fd);
  });
}
