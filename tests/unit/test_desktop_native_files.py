# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pasted and dropped files with no path of their own (desktop, macOS).

The pasteboard tests use a real, private NSPasteboard (never the user's
clipboard); the rest runs on every platform.
"""

from __future__ import annotations

import os
import sys
import threading
from unittest.mock import MagicMock

import pytest

from agent_os.api.routes import files_v2
from agent_os.api.routes._attachment_formatter import format_prefix, validate_attachments
from agent_os.api.routes.agents_v2 import InjectAttachment
from agent_os.desktop import native_files as nf

mac = pytest.mark.skipif(sys.platform != "darwin", reason="NSPasteboard")


@pytest.fixture(autouse=True)
def _roots(tmp_path, monkeypatch):
    """pytest's folder is a temporary folder: only ``app/`` counts as another
    app's storage here."""
    app = tmp_path / "app"
    app.mkdir()
    monkeypatch.setattr(nf, "_passing_roots", lambda: [os.path.realpath(app)])
    monkeypatch.setattr(nf, "_drops", {})


@pytest.fixture
def project(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    store = MagicMock()
    store.get_project.side_effect = lambda pid: (
        {"project_id": pid, "workspace": str(ws)} if pid == "p" else None)
    old = files_v2._project_store
    files_v2.configure(store)
    yield ws
    files_v2.configure(old)


def _file(path, data=b"data"):
    path.write_bytes(data)
    return str(path)


class TestCollect:
    def test_a_lasting_file_keeps_its_own_path(self, tmp_path):
        f = _file(tmp_path / "名片.txt")
        out = nf.collect([nf.Item(path=f)])
        assert out == {"files": [{"path": os.path.realpath(f), "name": "名片.txt",
                                  "size": 4, "mime": "text/plain"}], "failed": 0}

    def test_a_file_in_another_apps_storage_is_copied(self, tmp_path):
        f = _file(tmp_path / "app" / "名片.jpg", b"jpeg")
        out = nf.collect([nf.Item(path=f)])
        entry = out["files"][0]
        assert entry["staged"] is True and entry["name"] == "名片.jpg"
        os.unlink(f)    # the other app cleans up
        assert open(entry["path"], "rb").read() == b"jpeg"

    def test_image_data_is_staged(self):
        out = nf.collect([nf.Item(image=("jpg", b"one")), nf.Item(image=("png", b"two"))])
        assert [(e["name"], e["mime"], e["staged"]) for e in out["files"]] == [
            ("image.jpg", "image/jpeg", True), ("image.png", "image/png", True)]
        assert out["files"][0]["path"] != out["files"][1]["path"]

    def test_a_vanished_file_falls_back_to_its_image_else_is_reported(self, tmp_path):
        gone = str(tmp_path / "gone.png")
        assert nf.collect([nf.Item(path=gone, image=("png", b"x"))])["failed"] == 0
        assert nf.collect([nf.Item(path=gone)]) == {"files": [], "failed": 1}

    def test_a_folder_is_reported_not_replaced_by_its_icon(self, tmp_path):
        out = nf.collect([nf.Item(path=str(tmp_path), image=("tiff", b"icon"))])
        assert out == {"files": [], "failed": 1}

    def test_plain_text_is_nothing(self):
        assert nf.collect([nf.Item()]) == {"files": [], "failed": 0}

    def test_copy_all_stages_a_lasting_file_too(self, tmp_path):
        out = nf.collect([nf.Item(path=_file(tmp_path / "a.txt"))], copy_all=True)
        assert out["files"][0]["staged"] is True


class TestSaveStaged:
    def test_saved_into_uploads_and_accepted_as_an_attachment(self, project):
        entry = nf.collect([nf.Item(image=("png", b"png bytes"))])["files"][0]
        name = "2026-12-22T141149-名片.png"
        saved = nf.save_staged(entry["path"], "p", name)
        assert saved == {"path": f"uploads/{name}", "size": 9}
        assert (project / "uploads" / name).read_bytes() == b"png bytes"
        assert not os.path.exists(entry["path"])
        att = InjectAttachment(path=saved["path"], mime=entry["mime"], size=saved["size"])
        rows = validate_attachments(str(project), [att])
        assert format_prefix(rows) == (
            f"<attached_files>\n- uploads/{name} (image/png, 9 B)\n</attached_files>\n\n")

    def test_never_overwrites_a_different_file(self, project):
        (project / "uploads").mkdir()
        (project / "uploads" / "a.png").write_bytes(b"other")
        entry = nf.collect([nf.Item(image=("png", b"mine"))])["files"][0]
        assert nf.save_staged(entry["path"], "p", "a.png")["path"] == "uploads/a-2.png"
        assert (project / "uploads" / "a.png").read_bytes() == b"other"

    def test_the_staged_file_survives_a_failure_for_the_retry(self, project):
        entry = nf.collect([nf.Item(image=("png", b"x"))])["files"][0]
        with pytest.raises(ValueError, match="Project not found"):
            nf.save_staged(entry["path"], "nope", "a.png")
        assert nf.save_staged(entry["path"], "p", "a.png")["path"] == "uploads/a.png"

    def test_only_staged_files_are_accepted(self, project, tmp_path):
        outside = _file(tmp_path / "secret.txt")
        with pytest.raises(ValueError):
            nf.save_staged(outside, "p", "x.txt")
        nf._staging_root()
        sneaky = os.path.join(nf._staging_root(), "..", os.path.basename(str(tmp_path)))
        with pytest.raises(ValueError):
            nf.save_staged(sneaky, "p", "x.txt")

    def test_the_name_cannot_leave_uploads(self, project):
        entry = nf.collect([nf.Item(image=("png", b"x"))])["files"][0]
        assert nf.save_staged(entry["path"], "p", "../../evil.png")["path"] == "uploads/evil.png"


class TestTakeDrop:
    def _promised(self, expected=1, items=()):
        drop = nf.Drop(items=list(items), folder=nf._new_stage_dir(), expected=expected)
        return drop, nf._keep(drop)

    def test_image_drop_once(self):
        token = nf._keep(nf.Drop(items=[nf.Item(image=("png", b"x"))]))
        assert nf.take_drop(token)["files"][0]["name"] == "image.png"
        assert nf.take_drop(token) == {"files": [], "failed": 1}

    def test_waits_for_the_promised_files(self, project):
        drop, token = self._promised(expected=2)

        def source_app():
            for n in ("一.jpg", "二.jpg"):
                p = os.path.join(drop.folder, n)
                with open(p, "wb") as f:
                    f.write(n.encode())
                drop.on_promise(p)
        threading.Timer(0.05, source_app).start()
        out = nf.take_drop(token, stall=5)
        assert [e["name"] for e in out["files"]] == ["一.jpg", "二.jpg"]
        assert out["failed"] == 0
        # Saving one leaves the other in place.
        for e in out["files"]:
            nf.save_staged(e["path"], "p", e["name"])
        assert sorted(os.listdir(project / "uploads")) == sorted(["一.jpg", "二.jpg"])

    def test_a_broken_promise_uses_the_image_data(self):
        drop, token = self._promised(items=[nf.Item(image=("jpg", b"x"))])
        drop.on_promise(None)
        assert [e["name"] for e in nf.take_drop(token)["files"]] == ["image.jpg"]

    def test_a_promise_never_kept_is_reported(self):
        _drop, token = self._promised(items=[nf.Item()])
        assert nf.take_drop(token, stall=0.05) == {"files": [], "failed": 1}

    def test_uncollected_drops_do_not_pile_up(self):
        for _ in range(20):
            nf._keep(nf.Drop(items=[]))
        assert len(nf._drops) == nf._KEEP_DROPS

    def test_drop_js_escapes_its_values(self):
        js = nf.drop_js('a"b', 1.5, 2)
        assert '(1.5,2,"a\\"b")' in js and "ev.orbitalDrop=token" in js


@mac
class TestPasteboard:
    @pytest.fixture
    def board(self):
        import AppKit
        pb = AppKit.NSPasteboard.pasteboardWithUniqueName()

        def put(*items):
            pb.clearContents()
            out = []
            for pairs in items:
                it = AppKit.NSPasteboardItem.alloc().init()
                for uti, value in pairs.items():
                    if isinstance(value, str):
                        it.setString_forType_(value, uti)
                    else:
                        it.setData_forType_(value, uti)
                out.append(it)
            pb.writeObjects_(out)
            return pb
        yield put
        pb.releaseGlobally()

    def _url(self, path):
        import Foundation
        return str(Foundation.NSURL.fileURLWithPath_(path).absoluteString())

    def _tiff(self):
        import AppKit
        rep = AppKit.NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(  # noqa: E501
            None, 4, 4, 8, 4, True, False, AppKit.NSDeviceRGBColorSpace, 0, 0)
        return bytes(rep.TIFFRepresentation())

    def test_finder_copy(self, board, tmp_path):
        f = _file(tmp_path / "名 片#1%20.txt")
        pb = board({nf.FILE_URL: self._url(f), nf.TEXT: "名 片#1%20.txt"})
        assert not nf.should_take(pb)
        out = nf.paste_files(pasteboard=pb)
        assert [e["path"] for e in out["files"]] == [os.path.realpath(f)]
        assert "staged" not in out["files"][0]

    def test_screenshot_copy_png_preferred(self, board):
        pb = board({"public.tiff": self._tiff(), "public.png": b"\x89PNG data"})
        assert nf.should_take(pb)
        out = nf.paste_files(pasteboard=pb)
        assert open(out["files"][0]["path"], "rb").read() == b"\x89PNG data"

    def test_tiff_becomes_png(self, board):
        entry = nf.paste_files(pasteboard=board({"public.tiff": self._tiff()}))["files"][0]
        assert entry["name"] == "image.png"
        assert open(entry["path"], "rb").read(8) == b"\x89PNG\r\n\x1a\n"

    def test_drag_of_text_or_link_is_left_alone(self, board):
        assert not nf.should_take(board({nf.TEXT: "hello"}))
        assert not nf.should_take(board({nf.TEXT: "hello", "public.tiff": self._tiff()}))
        assert not nf.should_take(board({"public.url": "https://example.com"}))
        assert nf.paste_files(pasteboard=board({nf.TEXT: "hello"})) == {"files": [], "failed": 0}

    def test_drag_from_another_apps_storage_is_taken(self, board, tmp_path):
        f = _file(tmp_path / "app" / "a.jpg")
        pb = board({nf.FILE_URL: self._url(f)})
        assert nf.should_take(pb)
        assert nf.take_drop(nf.begin_drop(pb))["files"][0]["staged"] is True

    def test_folder_drag_is_left_alone(self, board, tmp_path):
        assert not nf.should_take(board({nf.FILE_URL: self._url(str(tmp_path))}))

    def test_promise_types_are_taken(self, board):
        assert nf.should_take(board({"com.apple.pasteboard.promised-file-content-type": "public.jpeg"}))
