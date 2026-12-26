"""The desktop bridge's folder window: picked, cancelled, or failed to open."""

import logging
import os

import pytest

pytest.importorskip("webview")

from agent_os.desktop.main import pick_folder_in  # noqa: E402


class FakeWindow:
    def __init__(self, answer=None, log=None):
        self.answer, self.log, self.calls = answer, log, []

    def create_file_dialog(self, kind, directory=""):
        self.calls.append((int(kind), directory))
        if self.log:
            logging.getLogger("pywebview").error(*self.log)
        return self.answer


def test_picked_folder_and_one_folder_only(tmp_path):
    import webview
    win = FakeWindow((str(tmp_path),))
    assert pick_folder_in(win) == str(tmp_path)
    assert win.calls == [(int(webview.FileDialog.FOLDER), os.path.expanduser("~"))]


def test_opens_at_the_current_folder(tmp_path):
    win = FakeWindow()
    pick_folder_in(win, str(tmp_path))
    assert win.calls[0][1] == str(tmp_path)


@pytest.mark.parametrize("start", ["", None, 3, "/no/such/folder"])
def test_a_missing_start_opens_at_home(start):
    win = FakeWindow()
    pick_folder_in(win, start)
    assert win.calls[0][1] == os.path.expanduser("~")


def test_cancel_is_none():
    assert pick_folder_in(FakeWindow(None)) is None


def test_a_failure_pywebview_swallows_raises():
    before = list(logging.getLogger("pywebview").handlers)
    with pytest.raises(RuntimeError):
        pick_folder_in(FakeWindow(None, ("Error invoking %s dialog", 20)))
    assert logging.getLogger("pywebview").handlers == before


def test_an_unrelated_pywebview_error_is_still_a_cancel():
    assert pick_folder_in(FakeWindow(None, ("something else",))) is None
