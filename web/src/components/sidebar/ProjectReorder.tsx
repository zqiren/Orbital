// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

/**
 * Dragging a project to a new place in the list, for the desktop sidebar and
 * the phone's project list alike (spec 056).
 */

import type { ReactNode } from 'react';
import { useMemo } from 'react';
import {
  DndContext,
  MouseSensor,
  TouchSensor,
  closestCenter,
  useSensor,
  useSensors,
  type Announcements,
  type DragEndEvent,
} from '@dnd-kit/core';
import {
  SortableContext,
  arrayMove,
  useSortable,
  verticalListSortingStrategy,
} from '@dnd-kit/sortable';
import { GripVertical } from '../icons';

/** One draggable project row. The whole row is the drag target. */
export function SortableProjectRow({
  id,
  handleLabel,
  children,
  after,
}: {
  id: string;
  /** Draws the grip hint at the row's left edge, with this label. */
  handleLabel?: string;
  children: ReactNode;
  /** The project's conversations: they move with it, but are not part of the
   *  drag target (a press on one opens it). */
  after?: ReactNode;
}) {
  // `attributes` is deliberately NOT spread. It carries tabIndex=0,
  // role="button" and an aria-describedby pointing at dnd-kit's keyboard
  // instructions — all of which describe a keyboard lift/drop mode this app
  // does not have (spec 056 §6 decision 5 dropped the KeyboardSensor on
  // purpose). Advertising it would put a dead control in the tab order and
  // read the wrong instructions to a screen reader. Only the pointer
  // listeners are wired.
  //
  // The listeners sit on the project row itself (the activator). Its session
  // rows (`after`, 2026-12-10) ride in the sortable node below it, so a drag
  // carries them, but a press on one is just a click.
  const { listeners, setNodeRef, setActivatorNodeRef, transform, transition, isDragging } = useSortable({ id });
  return (
    <div
      ref={setNodeRef}
      style={{
        // x is zeroed rather than pulled in via @dnd-kit/modifiers'
        // restrictToVerticalAxis — same result for a one-column list, no
        // extra dependency.
        transform: transform ? `translate3d(0, ${Math.round(transform.y)}px, 0)` : undefined,
        transition,
      }}
      className={isDragging ? 'relative z-10 opacity-60' : undefined}
    >
      <div
        ref={setActivatorNodeRef}
        {...listeners}
        style={{
          // NOT `none`, which is what the old 20px handle could afford because it
          // was a sliver nobody scrolls over. The drag target is now the whole
          // row, and `none` there would stop the mobile project list from
          // scrolling under a normal swipe. `manipulation` is the pairing for a
          // delay-based TouchSensor: the 250ms long-press is what decides
          // between scroll and drag, and dnd-kit blocks touchmove itself once it
          // has decided.
          touchAction: 'manipulation',
        }}
        className="group relative flex items-center"
      >
        {/* A hint, not a target. The row is what listens, so this glyph needs no
            listeners of its own — a press on it bubbles like a press anywhere
            else on the row. That is what lets it stop reserving layout: it is
            absolutely positioned inside the row button's own left padding
            instead of pushing every project name 20px right of the Calendar and
            Workbench labels above it. */}
        {handleLabel && (
          <span
            data-testid={`project-drag-handle-${id}`}
            title={handleLabel}
            aria-hidden="true"
            className="absolute inset-y-0 left-0 flex w-3 items-center justify-center text-muted opacity-0 transition-opacity duration-150 cursor-grab active:cursor-grabbing group-hover:opacity-100 motion-reduce:transition-none max-md:opacity-100"
          >
            <GripVertical size={12} />
          </span>
        )}
        {children}
      </div>
      {after}
    </div>
  );
}

export default function ProjectReorder({ ids, onReorder, children }: {
  ids: string[];
  /** Receives the COMPLETE ordered id list; the caller applies it
   *  optimistically and reverts if the write fails. */
  onReorder: (orderedIds: string[]) => Promise<unknown>;
  children: ReactNode;
}) {
  // Two sensors, no KeyboardSensor (spec 056 §6 decision 5).
  //   Mouse: a 5px distance threshold, so a plain click on a project never
  //          becomes a drag.
  //   Touch: a 250ms long-press with an 8px slop, so the full-screen mobile
  //          project list still scrolls under a normal swipe.
  // MouseSensor rather than PointerSensor: PointerSensor also claims touch
  // input, which would beat TouchSensor to the gesture and take the
  // long-press delay with it.
  const sensors = useSensors(
    useSensor(MouseSensor, { activationConstraint: { distance: 5 } }),
    useSensor(TouchSensor, { activationConstraint: { delay: 250, tolerance: 8 } }),
  );

  // Silence dnd-kit's built-in live-region announcements. They exist to narrate
  // the keyboard lift/move/drop cycle; with no KeyboardSensor there is no such
  // cycle, and a screen reader has no way to reach this interaction anyway
  // (accepted in §6 decision 5). Announcing a drag nobody can perform is noise.
  const accessibility = useMemo(
    () => ({
      announcements: {
        onDragStart: () => undefined,
        onDragOver: () => undefined,
        onDragEnd: () => undefined,
        onDragCancel: () => undefined,
      } satisfies Announcements,
      screenReaderInstructions: { draggable: '' },
    }),
    [],
  );

  function handleDragEnd(event: DragEndEvent) {
    const { active, over } = event;
    if (!over || active.id === over.id) return;
    const from = ids.indexOf(String(active.id));
    const to = ids.indexOf(String(over.id));
    if (from < 0 || to < 0) return;
    Promise.resolve(onReorder(arrayMove(ids, from, to))).catch((e) => {
      // The caller restores the pre-drag order, so the snap-back is the
      // user-visible feedback. Caught here only so a failed write is never an
      // unhandled rejection.
      console.error('Failed to reorder projects', e);
    });
  }
  return (
    <DndContext
      sensors={sensors}
      collisionDetection={closestCenter}
      accessibility={accessibility}
      onDragEnd={handleDragEnd}
    >
      <SortableContext items={ids} strategy={verticalListSortingStrategy}>
        {children}
      </SortableContext>
    </DndContext>
  );
}
