// Orbital — An operating system for AI agents
// Copyright (C) 2026 Orbital Contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// @vitest-environment jsdom

import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('../FolderBrowserPanel', () => ({
  default: ({ onSelect }: { onSelect: (p: string) => void }) => (
    <div data-testid="fake-browser">
      <button type="button" data-testid="fake-pick" onClick={() => onSelect('/Users/me/Documents/发票整理')}>pick</button>
      <button type="button" data-testid="fake-pick-2" onClick={() => onSelect('/Users/me/Other')}>pick2</button>
      <input data-testid="fake-newfolder" />
    </div>
  ),
}));

vi.mock('../../config', () => {
  class ApiError extends Error {
    constructor(public status: number, public detail: string) { super(detail); }
  }
  return { api: vi.fn(), ApiError };
});

import NewProjectSheet from './NewProjectSheet';
import { SameProjectError } from './toProject';
import { ApiError } from '../../config';

afterEach(cleanup);

function setup(fileCount = 0, onCreate = vi.fn(async () => {})) {
  const anchor = document.createElement('div');
  document.body.appendChild(anchor);
  const onClose = vi.fn();
  render(<NewProjectSheet anchor={anchor} fileCount={fileCount} onCreate={onCreate} onClose={onClose} />);
  return { onCreate, onClose, anchor };
}

async function chooseFolder(id = 'fake-pick') {
  await userEvent.click(screen.getByTestId('new-project-choose'));
  await userEvent.click(screen.getByTestId(id));
}

describe('NewProjectSheet', () => {
  it('starts with no folder: Create is disabled; the folder browser opens from 选择…', async () => {
    setup();
    expect(screen.getByTestId('new-project-create')).toBeDisabled();
    expect(screen.getByTestId('new-project-folder')).not.toHaveTextContent('/');
    expect(screen.getByTestId('new-project-name')).toHaveValue('');
    expect(screen.queryByTestId('fake-browser')).toBeNull();
    await userEvent.click(screen.getByTestId('new-project-choose'));
    expect(screen.getByTestId('fake-browser')).toBeInTheDocument();
    expect(screen.getByTestId('new-project-sheet').className).toContain('is-browsing');
  });

  it('a chosen folder fills the name with its own name and enables Create', async () => {
    setup();
    await chooseFolder();
    expect(screen.queryByTestId('fake-browser')).toBeNull();
    expect(screen.getByTestId('new-project-folder')).toHaveTextContent('/Users/me/Documents/发票整理');
    expect(screen.getByTestId('new-project-name')).toHaveValue('发票整理');
    expect(screen.getByTestId('new-project-create')).toBeEnabled();
  });

  it('a typed name is kept when the folder changes; an emptied name disables Create', async () => {
    setup();
    await chooseFolder();
    const name = screen.getByTestId('new-project-name');
    await userEvent.clear(name);
    expect(screen.getByTestId('new-project-create')).toBeDisabled();
    await userEvent.type(name, 'Invoices');
    await chooseFolder('fake-pick-2');
    expect(name).toHaveValue('Invoices');
  });

  it('no files: no checkbox', () => {
    setup(0);
    expect(screen.queryByTestId('new-project-bring')).toBeNull();
  });

  it('files: one ticked checkbox with the count (singular for 1), which the user can untick', async () => {
    const { onCreate } = setup(1);
    expect(screen.getByTestId('new-project-bring')).toHaveTextContent('Bring 1 file');
    cleanup();
    const r = setup(13);
    const box = screen.getByTestId('new-project-bring').querySelector('input')!;
    expect(screen.getByTestId('new-project-bring')).toHaveTextContent('Bring 13 files');
    expect(box).toBeChecked();
    await userEvent.click(screen.getByTestId('new-project-bring'));
    expect(box).not.toBeChecked();
    await chooseFolder();
    await userEvent.click(screen.getByTestId('new-project-create'));
    expect(r.onCreate).toHaveBeenCalledWith({ folder: '/Users/me/Documents/发票整理', name: '发票整理', bring: false });
    expect(onCreate).not.toHaveBeenCalled();
  });

  it('Enter in the name creates (with the box ticked by default)', async () => {
    const { onCreate } = setup(2);
    await chooseFolder();
    await userEvent.type(screen.getByTestId('new-project-name'), '{Enter}');
    expect(onCreate).toHaveBeenCalledWith({ folder: '/Users/me/Documents/发票整理', name: '发票整理', bring: true });
  });

  it('Enter before a folder is chosen does nothing', async () => {
    const { onCreate } = setup();
    await userEvent.type(screen.getByTestId('new-project-name'), 'x{Enter}');
    expect(onCreate).not.toHaveBeenCalled();
  });

  it('Esc closes; Esc while browsing returns to the form; Esc in the browser’s own field is the browser’s', async () => {
    const { onClose } = setup();
    await userEvent.click(screen.getByTestId('new-project-choose'));
    fireEvent.keyDown(screen.getByTestId('fake-newfolder'), { key: 'Escape' });
    expect(screen.getByTestId('fake-browser')).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByTestId('fake-browser')).toBeNull();
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('a press outside closes; a press inside or on the anchor does not', () => {
    const { onClose, anchor } = setup();
    fireEvent.pointerDown(screen.getByTestId('new-project-name'));
    fireEvent.pointerDown(anchor);
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.pointerDown(document.body);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('its clicks and keys do not reach the row under it', async () => {
    const anchor = document.createElement('div');
    const onRow = vi.fn();
    render(
      <div onClick={onRow} onKeyDown={onRow}>
        <NewProjectSheet anchor={anchor} fileCount={0} onCreate={vi.fn(async () => {})} onClose={vi.fn()} />
      </div>,
    );
    await userEvent.click(screen.getByTestId('new-project-choose'));
    await userEvent.type(screen.getByTestId('new-project-name'), 'a{Enter}');
    expect(onRow).not.toHaveBeenCalled();
  });

  it('says why a create failed, and Create works again', async () => {
    let n = 0;
    const onCreate = vi.fn(async () => {
      n += 1;
      if (n === 1) throw new ApiError(409, "agent_name '发票整理' already in use");
      if (n === 2) throw new SameProjectError();
      throw new Error('500');
    });
    setup(0, onCreate);
    await chooseFolder();
    await userEvent.click(screen.getByTestId('new-project-create'));
    await waitFor(() => expect(screen.getByTestId('new-project-error')).toHaveTextContent('A project already has this name'));
    expect(screen.getByTestId('new-project-name')).toHaveAttribute('aria-invalid', 'true');
    await userEvent.click(screen.getByTestId('new-project-create'));
    await waitFor(() => expect(screen.getByTestId('new-project-error')).toHaveTextContent('already in this project'));
    await userEvent.click(screen.getByTestId('new-project-create'));
    await waitFor(() => expect(screen.getByTestId('new-project-error')).toHaveTextContent("Couldn't create the project"));
    expect(screen.getByTestId('new-project-create')).toBeEnabled();
  });
});
