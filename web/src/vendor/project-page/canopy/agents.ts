// SPDX-License-Identifier: GPL-3.0-or-later
//
// The agents as the Tree draws them (prototypes/dashboard/concepts/graph-canopy,
// "agents"): each agent's colour on the tree (one hue, its lightness tuned per
// theme), its mark drawn on the canvas, and where its mark sits around the
// picture. Slot, colour and place are the agent's own (../agents.ts gives
// the slot), so they never change with which agents a user has. The name and
// the mark's image are the host's.

import { SLOTS, inSlotOrder, monogram, OTHER_SLOT } from '../agents.ts';

const CC_D = 'M4.709 15.955l4.72-2.647.08-.23-.08-.128H9.2l-.79-.048-2.698-.073-2.339-.097-2.266-.122-.571-.121L0 11.784l.055-.352.48-.321.686.06 1.52.103 2.278.158 1.652.097 2.449.255h.389l.055-.157-.134-.098-.103-.097-2.358-1.596-2.552-1.688-1.336-.972-.724-.491-.364-.462-.158-1.008.656-.722.881.06.225.061.893.686 1.908 1.476 2.491 1.833.365.304.145-.103.019-.073-.164-.274-1.355-2.446-1.446-2.49-.644-1.032-.17-.619a2.97 2.97 0 01-.104-.729L6.283.134 6.696 0l.996.134.42.364.62 1.414 1.002 2.229 1.555 3.03.456.898.243.832.091.255h.158V9.01l.128-1.706.237-2.095.23-2.695.08-.76.376-.91.747-.492.584.28.48.685-.067.444-.286 1.851-.559 2.903-.364 1.942h.212l.243-.242.985-1.306 1.652-2.064.73-.82.85-.904.547-.431h1.033l.76 1.129-.34 1.166-1.064 1.347-.881 1.142-1.264 1.7-.79 1.36.073.11.188-.02 2.856-.606 1.543-.28 1.841-.315.833.388.091.395-.328.807-1.969.486-2.309.462-3.439.813-.042.03.049.061 1.549.146.662.036h1.622l3.02.225.79.522.474.638-.079.485-1.215.62-1.64-.389-3.829-.91-1.312-.329h-.182v.11l1.093 1.068 2.006 1.81 2.509 2.33.127.578-.322.455-.34-.049-2.205-1.657-.851-.747-1.926-1.62h-.128v.17l.444.649 2.345 3.521.122 1.08-.17.353-.608.213-.668-.122-1.374-1.925-1.415-2.167-1.143-1.943-.14.08-.674 7.254-.316.37-.729.28-.607-.461-.322-.747.322-1.476.389-1.924.315-1.53.286-1.9.17-.632-.012-.042-.14.018-1.434 1.967-2.18 2.945-1.726 1.845-.414.164-.717-.37.067-.662.401-.589 2.388-3.036 1.44-1.882.93-1.086-.006-.158h-.055L4.132 18.56l-1.13.146-.487-.456.061-.746.231-.243 1.908-1.312-.006.006z';
const CX_D = 'M9.205 8.658v-2.26c0-.19.072-.333.238-.428l4.543-2.616c.619-.357 1.356-.523 2.117-.523 2.854 0 4.662 2.212 4.662 4.566 0 .167 0 .357-.024.547l-4.71-2.759a.797.797 0 00-.856 0l-5.97 3.473zm10.609 8.8V12.06c0-.333-.143-.57-.429-.737l-5.97-3.473 1.95-1.118a.433.433 0 01.476 0l4.543 2.617c1.309.76 2.189 2.378 2.189 3.948 0 1.808-1.07 3.473-2.76 4.163zM7.802 12.703l-1.95-1.142c-.167-.095-.239-.238-.239-.428V5.899c0-2.545 1.95-4.472 4.591-4.472 1 0 1.927.333 2.712.928L8.23 5.067c-.285.166-.428.404-.428.737v6.898zM12 15.128l-2.795-1.57v-3.33L12 8.658l2.795 1.57v3.33L12 15.128zm1.796 7.23c-1 0-1.927-.332-2.712-.927l4.686-2.712c.285-.166.428-.404.428-.737v-6.898l1.974 1.142c.167.095.238.238.238.428v5.233c0 2.545-1.974 4.472-4.614 4.472zm-5.637-5.303l-4.544-2.617c-1.308-.761-2.188-2.378-2.188-3.948A4.482 4.482 0 014.21 6.327v5.423c0 .333.143.571.428.738l5.947 3.449-1.95 1.118a.432.432 0 01-.476 0zm-.262 3.9c-2.688 0-4.662-2.021-4.662-4.519 0-.19.024-.38.047-.57l4.686 2.71c.286.167.571.167.856 0l5.97-3.448v2.26c0 .19-.07.333-.237.428l-4.543 2.616c-.619.357-1.356.523-2.117.523zm5.899 2.83a5.947 5.947 0 005.827-4.756C22.287 18.339 24 15.84 24 13.296c0-1.665-.713-3.282-1.998-4.448.119-.5.19-.999.19-1.498 0-3.401-2.759-5.947-5.946-5.947-.642 0-1.26.095-1.88.31A5.962 5.962 0 0010.205 0a5.947 5.947 0 00-5.827 4.757C1.713 5.447 0 7.945 0 10.49c0 1.666.713 3.283 1.998 4.448-.119.5-.19 1-.19 1.499 0 3.401 2.759 5.946 5.946 5.946.642 0 1.26-.095 1.88-.309a5.96 5.96 0 004.162 1.713z';
const MINIMAX_D = 'M16.278 2c1.156 0 2.093.927 2.093 2.07v12.501a.74.74 0 00.744.709.74.74 0 00.743-.709V9.099a2.06 2.06 0 012.071-2.049A2.06 2.06 0 0124 9.1v6.561a.649.649 0 01-.652.645.649.649 0 01-.653-.645V9.1a.762.762 0 00-.766-.758.762.762 0 00-.766.758v7.472a2.037 2.037 0 01-2.048 2.026 2.037 2.037 0 01-2.048-2.026v-12.5a.785.785 0 00-.788-.753.785.785 0 00-.789.752l-.001 15.904A2.037 2.037 0 0113.441 22a2.037 2.037 0 01-2.048-2.026V18.04c0-.356.292-.645.652-.645.36 0 .652.289.652.645v1.934c0 .263.142.506.372.638.23.131.514.131.744 0a.734.734 0 00.372-.638V4.07c0-1.143.937-2.07 2.093-2.07zm-5.674 0c1.156 0 2.093.927 2.093 2.07v11.523a.648.648 0 01-.652.645.648.648 0 01-.652-.645V4.07a.785.785 0 00-.789-.78.785.785 0 00-.789.78v14.013a2.06 2.06 0 01-2.07 2.048 2.06 2.06 0 01-2.071-2.048V9.1a.762.762 0 00-.766-.758.762.762 0 00-.766.758v3.8a2.06 2.06 0 01-2.071 2.049A2.06 2.06 0 010 12.9v-1.378c0-.357.292-.646.652-.646.36 0 .653.29.653.646V12.9c0 .418.343.757.766.757s.766-.339.766-.757V9.099a2.06 2.06 0 012.07-2.048 2.06 2.06 0 012.071 2.048v8.984c0 .419.343.758.767.758.423 0 .766-.339.766-.758V4.07c0-1.143.937-2.07 2.093-2.07z';
const PI_D = 'M1 1h16.5v11H12v5.5H6.5V23H1V1zm5.5 5.5V12H12V6.5H6.5zM17.5 12H23v11h-5.5V12z';

type RGB = [number, number, number];
interface Look {
  col: [RGB, RGB]; d: string | null; glyph: string;
  /** The leaves' opacity in dark (default .9), the links' [light, dark] (default .3), the mark's ink on a page with no tile. */
  leafDark?: number; link?: [number, number]; ink?: string;
}

/* Colours: [light, dark] (the prototype's, graph-canopy AG_ALL). The agents beyond these share one neutral, still known by their marks. */
const LOOK: Record<string, Look> = {
  'claude-code': { col: [[208, 104, 70], [224, 128, 96]], d: CC_D, glyph: '#D97757', leafDark: .92, link: [.32, .3] },
  codex: { col: [[24, 24, 34], [228, 224, 214]], d: CX_D, glyph: '#000000', leafDark: .84, link: [.22, .22], ink: '#1a1a2e' },
  'minimax-code': { col: [[196, 98, 128], [222, 138, 164]], d: MINIMAX_D, glyph: '#E2167E' },
  pi: { col: [[178, 140, 24], [220, 186, 76]], d: PI_D, glyph: '#111111' },
  // Orbital's own manager (the app's addition: the plugin draws no Orbital).
  orbital: { col: [[47, 111, 240], [110, 152, 246]], d: null, glyph: '#2F6FF0' },
};
export const NEUTRAL: [RGB, RGB] = [[146, 152, 160], [140, 146, 155]];

/** Where each slot's mark sits: an angle on an arch over the picture (degrees; 180 = left, 0 = right). Fixed per slot.
 *  The eight known agents' first, then the places an agent with no entry in ../agents.ts takes (see SPARE). */
export const SLOT_ANG = [180, 0, 90, 135, 45, 157.5, 22.5, 112.5, 67.5, 168.75, 11.25];

export interface TreeAgent {
  slug: string;
  name: string;
  /** The slot's index into SLOT_ANG. */
  slot: number;
  col: [RGB, RGB];
  neutral: boolean;
  glyph: string;
  /** The mark's ink where the page has no tile (light). */
  ink: string;
  /** The leaves' opacity in dark; the links' opacity [light, dark]. */
  leafDark: number;
  link: [number, number];
  path: Path2D | null;
  /** The mark as an image, for agents with no path here (drawn once it has loaded). */
  img: HTMLImageElement | null;
  /** No mark at all: its two letters (as the pages' tile shows them). */
  mono: string | null;
}

const imgs = new Map<string, HTMLImageElement>();

/* The places an agent with no entry in ../agents.ts may take: those after the known agents' slots first, then the
   ones no known agent has (Claude Code's and Codex's stay theirs when they are not shown, so nothing moves). Every
   known agent has a slot of its own, so the first list is never empty: an unknown agent always gets a place on the
   arch (it once got none, and its mark was not drawn). */
const KNOWN = new Set(Object.values(SLOTS).map((s) => s - 1));
const SPARE = [...SLOT_ANG.keys()].filter((i) => i >= OTHER_SLOT - 1).concat([...SLOT_ANG.keys()].filter((i) => i < OTHER_SLOT - 1 && !KNOWN.has(i)));

export function treeAgents(slugs: string[], iconOf: (slug: string) => string | undefined, onLoad: () => void,
  nameOf: (slug: string) => string = (s) => s): TreeAgent[] {
  let spare = 0;
  return inSlotOrder(slugs).map((slug) => {
    const look = LOOK[slug];
    // past every free place, the last one is shared
    const slot = SLOTS[slug] ? SLOTS[slug] - 1 : SPARE[Math.min(spare++, SPARE.length - 1)];
    let img: HTMLImageElement | null = null, mono: string | null = null;
    if (!look?.d) {
      const src = iconOf(slug);
      if (!src) mono = monogram(nameOf(slug), slug);
      if (src) {
        img = imgs.get(src) ?? null;
        if (!img) { img = new Image(); img.src = src; imgs.set(src, img); }
        if (!img.complete) img.addEventListener('load', onLoad, { once: true });
      }
    }
    return { slug, name: nameOf(slug), slot: Math.min(slot, SLOT_ANG.length - 1), col: look?.col ?? NEUTRAL,
      neutral: !look, glyph: look?.glyph ?? '#111111', ink: look?.ink ?? look?.glyph ?? '#111111',
      leafDark: look ? look.leafDark ?? .9 : .8, link: look ? look.link ?? [.3, .3] : [.24, .24],
      path: look?.d ? new Path2D(look.d) : null, img, mono };
  });
}
