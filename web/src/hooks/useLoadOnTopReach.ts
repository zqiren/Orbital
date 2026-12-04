import { useCallback, useLayoutEffect, useRef, type RefObject } from 'react';

/** How close (px) to the top of the transcript counts as reaching it. */
export const TOP_REACH_PX = 150;

/**
 * Load older history when the reader scrolls up to the top of the chat.
 *
 * Returns a handler for the scroll container's `onScroll` (beside the
 * auto-follow arbiter's). It calls `onReachTop` once per reach of the top, and
 * only for the reader's own move up:
 *
 * - the view must have moved UP since the previous scroll event: the pins
 *   (session load, auto-follow, the jump pill) and the prepend compensation
 *   all move it down;
 * - the content height must be the one the previous event saw: a session swap
 *   or shrinking content clamps `scrollTop` upward with no reader involved;
 * - after a fire it re-arms only once the view leaves the top zone, so a
 *   reader parked at the top never chain-loads the whole history. A chat
 *   shorter than its viewport cannot scroll and never fires; the
 *   "Load earlier" button stays for that.
 *
 * Plain scroll events and `scrollTop`/`scrollHeight`, so WKWebView behaves
 * like Chromium (iOS rubber-banding reports a negative `scrollTop`, which is
 * still the top).
 */
export function useLoadOnTopReach(
  scrollRef: RefObject<HTMLElement | null>,
  enabled: boolean,
  onReachTop: () => void,
): () => void {
  const enabledRef = useRef(enabled);
  const onReachTopRef = useRef(onReachTop);
  // Committed values for the scroll handler (it runs between renders).
  useLayoutEffect(() => {
    enabledRef.current = enabled;
    onReachTopRef.current = onReachTop;
  });
  const lastRef = useRef<{ top: number; height: number } | null>(null);
  const armedRef = useRef(true);

  return useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const top = el.scrollTop;
    const height = el.scrollHeight;
    const prev = lastRef.current;
    lastRef.current = { top, height };
    if (top > TOP_REACH_PX) {
      armedRef.current = true;
      return;
    }
    if (!prev || !armedRef.current || !enabledRef.current) return;
    if (height !== prev.height) return;
    if (top >= prev.top) return;
    armedRef.current = false;
    onReachTopRef.current();
  }, [scrollRef]);
}

export default useLoadOnTopReach;
