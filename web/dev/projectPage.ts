// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Where `@orbital/project-page` points (vite.config.ts and vitest.config.ts).
// The project page's home is the Orbit plugin repo (web/src/project-page/);
// the app builds from its copy in src/vendor/project-page/ (written by
// scripts/sync_project_page.py). For working on the page in both hosts at
// once, ORBITAL_PROJECT_PAGE_SRC=<plugin checkout>/web/src/project-page points
// the import at the plugin's own folder instead (live reload); off by default.

import { realpathSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { searchForWorkspaceRoot, type AliasOptions, type ServerOptions } from 'vite'

const COPY = fileURLToPath(new URL('../src/vendor/project-page', import.meta.url))

export const projectPageDir = (): string => process.env.ORBITAL_PROJECT_PAGE_SRC || COPY

export const projectPageAlias = (): AliasOptions => [{ find: /^@orbital\/project-page/, replacement: projectPageDir() }]

/** The dev server's file access: as Vite decides by default, unless the page is a plugin checkout's (then that too). */
export function projectPageServed(): ServerOptions['fs'] {
  const src = process.env.ORBITAL_PROJECT_PAGE_SRC
  if (!src) return undefined
  const modules = realpathSync(fileURLToPath(new URL('../node_modules', import.meta.url)))
  return { allow: [searchForWorkspaceRoot(process.cwd()), modules, src] }
}

/** The packages the page imports, resolved once from the app (the plugin's folder would find its own React). */
export const projectPageDedupe = ['react', 'react-dom']
