// SPDX-License-Identifier: GPL-3.0-or-later
//
// The galaxy scaled by the project's size: one continuous rule by its number
// of points n (files, edits, memory entries, memory files and sessions). The
// position t runs from 0 at n0 points to 1 at n1 on a log scale and is eased
// (smoothstep, so it is flat at both ends); e = ease(t). At and above n1
// (Orbital-marketing has about 3,000) every factor is exactly 1: the accepted
// look. A tiny project is a small crisp constellation; nothing is invented to
// fill its space.
//
//   share  the disc's width (97% of its points) as a share of the picture: share0 for the smallest, towards share1
//          at the large end; never narrower than the project already is, and the whole correction fades out between
//          t = fade and 1, so it is exactly none at the large end (`fix`)
//   glow   the drawn glow = the theme's glow x lerp(glow0, 1, e)
//   star   the crisp cores' size x lerp(star0, 1, e); bright: their alpha x lerp(bright0, 1, e)
//   core   a small core keeps one round group (coreTail, lob0, round0) and the sessions that wrote no file circle it
//          closer (ring0)
//
// The prototype's rule (round 6, as adjusted in round 7), numbers unchanged.

import { clamp, lerp, sstep } from './util.ts';

export const SC = { n0: 10, n1: 2500, share0: 0.45, share1: 0.80, fade: 0.96, glow0: 0.3, star0: 2.0, bright0: 1.5, zoomW: 1, coreTail: 0.5, lob0: 0.45, round0: 1.8, ring0: 0.55 } as const;

export interface SizeScale {
  n: number; t: number; e: number;
  share: number; fix: number; glow: number; star: number; bright: number;
}

export function sizeScale(n: number): SizeScale {
  const t = clamp(Math.log(Math.max(1, n) / SC.n0) / Math.log(SC.n1 / SC.n0), 0, 1), e = t * t * (3 - 2 * t);
  return { n, t, e, share: lerp(SC.share0, SC.share1, e), fix: 1 - sstep(SC.fade, 1, t), glow: lerp(SC.glow0, 1, e), star: lerp(SC.star0, 1, e), bright: lerp(SC.bright0, 1, e) };
}
