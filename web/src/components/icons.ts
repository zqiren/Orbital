// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * The one place the app gets its line icons from (2026-12-21).
 *
 * Every lucide icon is re-exported here, wrapped so its line is drawn at a
 * fixed width on screen whatever the icon's size: `absoluteStrokeWidth` is on
 * and the width defaults to ICON_STROKE (1px). So a 12px chevron and a 20px
 * gear carry the same weight as the hand-drawn project folder (ProjectMark).
 *
 * Two weights only:
 * - ICON_STROKE (1px): every icon, the default. Pass nothing.
 * - ICON_STROKE_STRONG (1.5px): only a glyph drawn on a filled coloured
 *   surface (the send arrow on its filled button, the tick inside a filled
 *   checkbox or round badge). Pass `strokeWidth={ICON_STROKE_STRONG}`.
 *
 * `absoluteStrokeWidth` works from the `size` prop, so an icon must be given
 * its rendered size as `size` (a CSS `h-4 w-4` alone would leave lucide's 24
 * and draw the line at 16/24 of a pixel). `icons.test.ts` guards both rules:
 * nothing else imports 'lucide-react', and no other stroke width is passed.
 */

import { createElement, forwardRef } from 'react';
import * as L from 'lucide-react';
import type { LucideIcon, LucideProps } from 'lucide-react';

export type { LucideIcon, LucideProps };

/** The drawn line width of every icon, in screen pixels. */
export const ICON_STROKE = 1;
/** The drawn line width of a glyph on a filled coloured surface. */
export const ICON_STROKE_STRONG = 1.5;

/**
 * The `strokeWidth` a hand-drawn `<svg>` line icon needs so its line is drawn
 * at `px` screen pixels: viewBox units per rendered pixel × px.
 * `svgStroke(14)` = 24/14 for a 14px icon on the 24-grid.
 */
export function svgStroke(size: number, viewBox = 24, px: number = ICON_STROKE): number {
  return (px * viewBox) / size;
}

function line(Base: LucideIcon): LucideIcon {
  const Wrapped = forwardRef<SVGSVGElement, LucideProps>(({ strokeWidth = ICON_STROKE, ...rest }, ref) =>
    createElement(Base, { ...rest, ref, strokeWidth, absoluteStrokeWidth: true }),
  );
  Wrapped.displayName = Base.displayName;
  return Wrapped;
}

export const Activity = line(L.Activity);
export const AlertCircle = line(L.AlertCircle);
export const AlertTriangle = line(L.AlertTriangle);
export const ArrowDown = line(L.ArrowDown);
export const ArrowLeft = line(L.ArrowLeft);
export const ArrowRight = line(L.ArrowRight);
export const ArrowUp = line(L.ArrowUp);
export const ArrowUpRight = line(L.ArrowUpRight);
export const ArrowDownLeft = line(L.ArrowDownLeft);
export const Ban = line(L.Ban);
export const Bell = line(L.Bell);
export const Calendar = line(L.Calendar);
export const Check = line(L.Check);
export const CheckCheck = line(L.CheckCheck);
export const ChevronDown = line(L.ChevronDown);
export const ChevronLeft = line(L.ChevronLeft);
export const ChevronRight = line(L.ChevronRight);
export const ChevronUp = line(L.ChevronUp);
export const Circle = line(L.Circle);
export const CircleAlert = line(L.CircleAlert);
export const CircleCheck = line(L.CircleCheck);
export const CircleDashed = line(L.CircleDashed);
export const CircleDot = line(L.CircleDot);
export const ClipboardList = line(L.ClipboardList);
export const Clock = line(L.Clock);
export const Copy = line(L.Copy);
export const CornerDownLeft = line(L.CornerDownLeft);
export const Download = line(L.Download);
export const Ellipsis = line(L.Ellipsis);
export const ExternalLink = line(L.ExternalLink);
export const Eye = line(L.Eye);
export const EyeOff = line(L.EyeOff);
export const File = line(L.File);
export const FileText = line(L.FileText);
export const Files = line(L.Files);
export const Folder = line(L.Folder);
export const FolderInput = line(L.FolderInput);
export const FolderOpen = line(L.FolderOpen);
export const FolderPlus = line(L.FolderPlus);
export const FolderSearch = line(L.FolderSearch);
export const GitBranch = line(L.GitBranch);
export const GitBranchPlus = line(L.GitBranchPlus);
export const GitFork = line(L.GitFork);
export const Globe = line(L.Globe);
export const GripVertical = line(L.GripVertical);
export const Home = line(L.Home);
export const Hourglass = line(L.Hourglass);
export const Image = line(L.Image);
export const Info = line(L.Info);
export const Key = line(L.Key);
export const KeyRound = line(L.KeyRound);
export const Layers = line(L.Layers);
export const LayoutGrid = line(L.LayoutGrid);
export const Lightbulb = line(L.Lightbulb);
export const ListChecks = line(L.ListChecks);
export const ListFilter = line(L.ListFilter);
export const ListOrdered = line(L.ListOrdered);
export const ListTodo = line(L.ListTodo);
export const Loader2 = line(L.Loader2);
export const LogOut = line(L.LogOut);
export const Maximize2 = line(L.Maximize2);
export const MessageSquare = line(L.MessageSquare);
export const MessageSquarePlus = line(L.MessageSquarePlus);
export const MessageSquareQuote = line(L.MessageSquareQuote);
export const Mic = line(L.Mic);
export const Minimize2 = line(L.Minimize2);
export const Minus = line(L.Minus);
export const Monitor = line(L.Monitor);
export const MoreHorizontal = line(L.MoreHorizontal);
export const MoveHorizontal = line(L.MoveHorizontal);
export const PanelLeft = line(L.PanelLeft);
export const PanelRight = line(L.PanelRight);
export const PanelRightOpen = line(L.PanelRightOpen);
export const Paperclip = line(L.Paperclip);
export const Pause = line(L.Pause);
export const Pencil = line(L.Pencil);
export const Pin = line(L.Pin);
export const Play = line(L.Play);
export const Plus = line(L.Plus);
export const Presentation = line(L.Presentation);
export const RefreshCw = line(L.RefreshCw);
export const RotateCcw = line(L.RotateCcw);
export const RotateCw = line(L.RotateCw);
export const Search = line(L.Search);
export const Send = line(L.Send);
export const Server = line(L.Server);
export const Settings = line(L.Settings);
export const Settings2 = line(L.Settings2);
export const Sheet = line(L.Sheet);
export const ShieldAlert = line(L.ShieldAlert);
export const ShieldCheck = line(L.ShieldCheck);
export const Smartphone = line(L.Smartphone);
export const Sparkles = line(L.Sparkles);
export const SquareArrowOutUpRight = line(L.SquareArrowOutUpRight);
export const SquarePen = line(L.SquarePen);
export const Tag = line(L.Tag);
export const Trash = line(L.Trash);
export const Trash2 = line(L.Trash2);
export const Unplug = line(L.Unplug);
export const Upload = line(L.Upload);
export const User = line(L.User);
export const Users = line(L.Users);
export const Wifi = line(L.Wifi);
export const X = line(L.X);
export const Zap = line(L.Zap);
