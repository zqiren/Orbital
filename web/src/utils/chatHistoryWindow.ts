/**
 * The chat's history window over a session's stored rows.
 *
 * `GET /chat?limit&offset` pages from the END of the session log: `offset`
 * rows are skipped at the end and the `limit` rows before them come back,
 * with the log's stored-row count in `X-Total-Count`. ChatView holds
 * `(total, loadedOffset)` from its last fetch; together they name the
 * earliest stored row on screen, `total - loadedOffset`. That index, not the
 * pair, is what must survive a refetch: rows keep landing at the end while a
 * turn runs, so a refetch sized by the old `loadedOffset` alone comes back
 * starting later and the top of the chat drops out.
 *
 * The response can also carry synthetic rows the total does not count (the
 * daemon inlines sub-agent summaries), so the window is tracked by the total
 * and the requested sizes, never by `data.length`.
 */

export interface HistoryPage<T> {
  data: T[];
  /** The session's stored-row count when the page was read. */
  total: number;
}

export interface HistoryWindow<T> extends HistoryPage<T> {
  /** Stored rows from the end this window covers (the next `offset`). */
  loadedOffset: number;
}

/** Re-reads allowed when rows land between requests (a turn still writing). */
const MAX_ATTEMPTS = 3;

/** Index of the earliest stored row a `(total, loadedOffset)` window holds. */
export function earliestHeldIndex(total: number, loadedOffset: number): number {
  return Math.max(0, total - loadedOffset);
}

/** The tail size that reaches back to `earliest`, never under one page. */
export function tailLimitFrom(earliest: number, total: number, pageSize: number): number {
  return Math.max(pageSize, total - earliest);
}

/**
 * Fetch the tail of the session from stored row `earliest` to the end.
 *
 * The total is only known from a response, so the first request is sized by
 * `estimatedTotal` (what the view last saw). When the answer's total shows
 * more rows landed, the tail is read again at the size the answer implies,
 * before anything is applied, so the screen never shows the shorter window.
 * Rows landing between those reads are caught by the next attempt; after
 * `MAX_ATTEMPTS` the last answer is returned as is, still self-consistent
 * (its `loadedOffset` is exactly what was asked for).
 */
export async function fetchTailFrom<T>(
  fetchTail: (limit: number) => Promise<HistoryPage<T>>,
  earliest: number,
  estimatedTotal: number,
  pageSize: number,
): Promise<HistoryWindow<T>> {
  let limit = tailLimitFrom(earliest, estimatedTotal, pageSize);
  for (let attempt = 1; ; attempt++) {
    const page = await fetchTail(limit);
    const needed = tailLimitFrom(earliest, page.total, pageSize);
    if (needed <= limit || attempt >= MAX_ATTEMPTS) {
      return { data: page.data, total: page.total, loadedOffset: limit };
    }
    limit = needed;
  }
}

/**
 * Fetch the page of `pageSize` stored rows just before row `earliest`.
 *
 * `offset` counts from the end, so it depends on the CURRENT total: sized by a
 * stale total (live rows have landed since the last fetch) it would return
 * rows already on screen. The answer's total says whether the offset was
 * right; if not, the page is read again at the corrected offset.
 */
export async function fetchPageBefore<T>(
  fetchPage: (offset: number, limit: number) => Promise<HistoryPage<T>>,
  earliest: number,
  estimatedTotal: number,
  pageSize: number,
): Promise<HistoryWindow<T>> {
  let total = estimatedTotal;
  for (let attempt = 1; ; attempt++) {
    const offset = Math.max(0, total - earliest);
    const page = await fetchPage(offset, pageSize);
    if (page.total === total || attempt >= MAX_ATTEMPTS) {
      return { data: page.data, total: page.total, loadedOffset: offset + pageSize };
    }
    total = page.total;
  }
}
