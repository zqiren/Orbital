// SPDX-License-Identifier: GPL-3.0-or-later
//
// What a host imports. README.md says how the folder is shared.

export { default as ProjectPage } from './ProjectPage.tsx';
export type { AgentMark, PageTab, ProjectPageProps } from './host.ts';
export type { MemoryKey, PageArtifact, PageMemoryFile, PageSession, ProjectPageData } from './data.ts';
export { isBlank } from './model.ts';
export type { Picture } from './model.ts';
export type { Locale } from './strings.ts';
// The drawing, for a host's own pictures (the plugin's front page forest and its spheres).
export { Canopy } from './canopy/view.ts';
export { treeAgents, type TreeAgent } from './canopy/agents.ts';
export type { Words } from './canopy/render.ts';
export type { TreeIn, FileIn, Tree, CNode } from './canopy/scene.ts';
export * as sphere from './orbit/sphere.ts';
export { inSlotOrder, slotOf, SLOTS } from './agents.ts';
