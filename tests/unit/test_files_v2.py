# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Unit tests for files_v2 endpoints."""
import base64
import os
import tempfile
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from fastapi import FastAPI

from agent_os.api.routes import files_v2

# Minimal valid 1x1 PNG
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


@pytest.fixture
def workspace(tmp_path):
    """Create a temp workspace with known files."""
    # Text file
    (tmp_path / "readme.txt").write_text("hello world", encoding="utf-8")

    # Image file
    (tmp_path / "icon.png").write_bytes(TINY_PNG)

    # PDF-like file (spec 090: a document type, previewed from raw bytes)
    (tmp_path / "doc.pdf").write_bytes(b"%PDF-1.4\x00\x80\x81\xff\xfe binary")

    # Binary file with no preview engine (non-UTF-8 bytes)
    (tmp_path / "blob.bin").write_bytes(b"\x00\x80\x81\xff\xfe binary")

    # Subdirectory with a file
    sub = tmp_path / "subdir"
    sub.mkdir()
    (sub / "nested.txt").write_text("nested content", encoding="utf-8")

    return tmp_path


@pytest.fixture
def client(workspace):
    """Create a TestClient with files_v2 routes configured."""
    app = FastAPI()

    mock_store = MagicMock()
    mock_store.get_project.return_value = {
        "project_id": "proj_1",
        "workspace": str(workspace),
    }

    files_v2.configure(mock_store)
    app.include_router(files_v2.router)

    return TestClient(app)


@pytest.fixture
def client_no_project(workspace):
    """Client where project lookup returns None."""
    app = FastAPI()

    mock_store = MagicMock()
    mock_store.get_project.return_value = None

    files_v2.configure(mock_store)
    app.include_router(files_v2.router)

    return TestClient(app)


class TestListFiles:
    def test_list_directory(self, client):
        resp = client.get("/api/v2/projects/proj_1/files")
        assert resp.status_code == 200
        data = resp.json()
        names = [e["name"] for e in data["entries"]]
        assert "readme.txt" in names
        assert "icon.png" in names
        assert "doc.pdf" in names
        assert "subdir" in names
        # Verify directory type
        subdir_entry = next(e for e in data["entries"] if e["name"] == "subdir")
        assert subdir_entry["type"] == "directory"
        # Verify file type
        txt_entry = next(e for e in data["entries"] if e["name"] == "readme.txt")
        assert txt_entry["type"] == "file"
        assert txt_entry["size"] > 0

    def test_list_subdirectory(self, client):
        resp = client.get("/api/v2/projects/proj_1/files?path=subdir")
        assert resp.status_code == 200
        data = resp.json()
        names = [e["name"] for e in data["entries"]]
        assert "nested.txt" in names

    def test_list_nonexistent_directory(self, client):
        resp = client.get("/api/v2/projects/proj_1/files?path=nonexistent")
        assert resp.status_code == 404

    def test_list_path_traversal(self, client):
        resp = client.get("/api/v2/projects/proj_1/files?path=../../etc/passwd")
        assert resp.status_code == 400
        assert "outside workspace" in resp.json()["detail"].lower()


class TestGetContent:
    def test_text_file_content(self, client):
        resp = client.get("/api/v2/projects/proj_1/files/content?path=readme.txt")
        assert resp.status_code == 200
        data = resp.json()
        assert data["type"] == "text"
        assert data["content"] == "hello world"
        assert data["size"] == 11
        assert data["path"] == "readme.txt"

    def test_image_file_content(self, client):
        resp = client.get("/api/v2/projects/proj_1/files/content?path=icon.png")
        assert resp.status_code == 200
        data = resp.json()
        assert data["type"] == "image"
        assert data["mime"] == "image/png"
        assert data["size"] == len(TINY_PNG)
        # Verify base64 roundtrips
        decoded = base64.b64decode(data["content"])
        assert decoded == TINY_PNG

    def test_pdf_is_a_document_envelope_when_requested(self, client):
        # Spec 090: a client that renders documents opts in and gets metadata
        # + a preview URL instead of base64.
        resp = client.get("/api/v2/projects/proj_1/files/content?path=doc.pdf&document_preview=1")
        assert resp.status_code == 200
        data = resp.json()
        assert data["type"] == "document"
        assert data["format"] == "pdf"
        assert data["content"] == ""
        assert "preview_url" in data

    def test_pdf_without_the_flag_keeps_the_pre_090_binary_shape(self, client):
        # Older frontends (the relay's own build, a cached SPA) never send the
        # flag and must keep getting the download-card shape.
        resp = client.get("/api/v2/projects/proj_1/files/content?path=doc.pdf")
        assert resp.status_code == 200
        data = resp.json()
        assert data["type"] == "binary"
        assert data["mime"] == "application/pdf"
        assert "download_url" in data
        assert base64.b64decode(data["content"]) == b"%PDF-1.4\x00\x80\x81\xff\xfe binary"

    def test_binary_file_content(self, client):
        resp = client.get("/api/v2/projects/proj_1/files/content?path=blob.bin")
        assert resp.status_code == 200
        data = resp.json()
        assert data["type"] == "binary"
        assert data["mime"] == "application/octet-stream"
        assert "download_url" in data
        assert "content" in data
        # Verify content is valid base64 of the binary file
        import base64
        decoded = base64.b64decode(data["content"])
        assert len(decoded) > 0

    def test_content_nonexistent_file(self, client):
        resp = client.get("/api/v2/projects/proj_1/files/content?path=missing.txt")
        assert resp.status_code == 404

    def test_content_path_traversal(self, client):
        resp = client.get("/api/v2/projects/proj_1/files/content?path=../../etc/passwd")
        assert resp.status_code == 400
        assert "outside workspace" in resp.json()["detail"].lower()


class TestUpload:
    def test_upload_file(self, client, workspace):
        content = b"uploaded data"
        resp = client.post(
            "/api/v2/projects/proj_1/files/upload",
            files={"file": ("test.txt", content, "text/plain")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["size"] == len(content)
        assert "test.txt" in data["path"]
        # Verify file was written
        uploaded = os.path.join(str(workspace), "uploads", "test.txt")
        assert os.path.isfile(uploaded)
        with open(uploaded, "rb") as f:
            assert f.read() == content

    def test_direct_upload_over_10mb_accepted_in_chunks(self, client, workspace, monkeypatch):
        content = os.urandom(1024) * (10 * 1024 + 1)
        # Streamed: nothing reads the upload whole.
        reads = []
        real = files_v2.shutil.copyfileobj

        def spy(src, dst, length=0):
            class Src:
                def read(self, n=-1):
                    reads.append(n)
                    return src.read(n)
            return real(Src(), dst, length)
        monkeypatch.setattr(files_v2.shutil, "copyfileobj", spy)
        resp = client.post(
            "/api/v2/projects/proj_1/files/upload",
            files={"file": ("big.bin", content, "application/octet-stream")},
        )
        assert resp.status_code == 200
        assert resp.json() == {"path": "uploads/big.bin", "size": len(content)}
        with open(os.path.join(str(workspace), "uploads", "big.bin"), "rb") as f:
            assert f.read() == content
        assert reads and all(0 < n <= 1024 * 1024 for n in reads)
        # A retry of the same large file is recognised, not copied.
        again = client.post(
            "/api/v2/projects/proj_1/files/upload",
            files={"file": ("big.bin", content, "application/octet-stream")},
        )
        assert again.json()["path"] == "uploads/big.bin"

    def _relayed(self, client):
        """The same app behind the relay endpoint's own wrapper."""
        from agent_os.relay.endpoint import RemoteApp
        return TestClient(RemoteApp(client.app, lambda: "testserver"))

    def test_relayed_upload_over_10mb_refused(self, client, workspace):
        content = b"x" * (10 * 1024 * 1024 + 1)
        resp = self._relayed(client).post(
            "/api/v2/projects/proj_1/files/upload",
            files={"file": ("big.bin", content, "application/octet-stream")},
        )
        assert resp.status_code == 413
        assert not os.path.exists(os.path.join(str(workspace), "uploads", "big.bin"))

    def test_relayed_upload_of_exactly_10mb_accepted(self, client):
        resp = self._relayed(client).post(
            "/api/v2/projects/proj_1/files/upload",
            files={"file": ("ok.bin", b"x" * (10 * 1024 * 1024), "application/octet-stream")},
        )
        assert resp.status_code == 200

    def test_upload_path_traversal(self, client):
        resp = client.post(
            "/api/v2/projects/proj_1/files/upload?path=../../etc",
            files={"file": ("evil.txt", b"hack", "text/plain")},
        )
        assert resp.status_code == 400

    def test_upload_custom_path(self, client, workspace):
        content = b"custom path data"
        resp = client.post(
            "/api/v2/projects/proj_1/files/upload?path=subdir",
            files={"file": ("custom.txt", content, "text/plain")},
        )
        assert resp.status_code == 200
        uploaded = os.path.join(str(workspace), "subdir", "custom.txt")
        assert os.path.isfile(uploaded)

    def test_upload_same_name_never_overwrites(self, client, workspace):
        """Two different files with one name both survive: the second lands
        under a suffixed name, and each response names the file it wrote."""
        r1 = client.post(
            "/api/v2/projects/proj_1/files/upload",
            files={"file": ("data.csv", b"first", "text/csv")},
        )
        r2 = client.post(
            "/api/v2/projects/proj_1/files/upload",
            files={"file": ("data.csv", b"second", "text/csv")},
        )
        r3 = client.post(
            "/api/v2/projects/proj_1/files/upload",
            files={"file": ("data.csv", b"third", "text/csv")},
        )
        assert [r.status_code for r in (r1, r2, r3)] == [200, 200, 200]
        paths = [r.json()["path"] for r in (r1, r2, r3)]
        assert paths == ["uploads/data.csv", "uploads/data-2.csv", "uploads/data-3.csv"]
        up = os.path.join(str(workspace), "uploads")
        for rel, body in zip(paths, (b"first", b"second", b"third")):
            with open(os.path.join(str(workspace), rel), "rb") as f:
                assert f.read() == body
        assert sorted(os.listdir(up)) == ["data-2.csv", "data-3.csv", "data.csv"]

    def test_upload_identical_retry_reuses_the_file(self, client, workspace):
        """A retry of the same bytes under the same name is the same file:
        no copy, same path (keeps the upload queue item's dedup working)."""
        for _ in range(2):
            r = client.post(
                "/api/v2/projects/proj_1/files/upload",
                files={"file": ("same.txt", b"same bytes", "text/plain")},
            )
            assert r.status_code == 200
            assert r.json()["path"] == "uploads/same.txt"
        assert os.listdir(os.path.join(str(workspace), "uploads")) == ["same.txt"]

    def test_upload_retry_of_a_suffixed_file_finds_it(self, client, workspace):
        for body in (b"one", b"two", b"two"):
            r = client.post(
                "/api/v2/projects/proj_1/files/upload",
                files={"file": ("r.txt", body, "text/plain")},
            )
        assert r.json()["path"] == "uploads/r-2.txt"
        assert sorted(os.listdir(os.path.join(str(workspace), "uploads"))) == ["r-2.txt", "r.txt"]

    def test_upload_chinese_filename_round_trips(self, client, workspace):
        name = "2026-12-21T161520-周度手动与自动设置事件.csv"
        body = "日期,次数\n2026-12-01,3\n".encode("utf-8")
        r = client.post(
            "/api/v2/projects/proj_1/files/upload",
            files={"file": (name, body, "text/csv")},
        )
        assert r.status_code == 200, r.text
        assert r.json()["path"] == f"uploads/{name}"
        with open(os.path.join(str(workspace), "uploads", name), "rb") as f:
            assert f.read() == body

    def test_upload_does_not_reuse_a_directory_of_that_name(self, client, workspace):
        os.makedirs(os.path.join(str(workspace), "uploads", "x.txt"))
        r = client.post(
            "/api/v2/projects/proj_1/files/upload",
            files={"file": ("x.txt", b"x", "text/plain")},
        )
        assert r.status_code == 200
        assert r.json()["path"] == "uploads/x-2.txt"

    def test_upload_concurrent_same_name_both_survive(self, workspace, monkeypatch):
        """The pick-and-create is atomic: a file that appears between the
        free-name check and the write is not clobbered."""
        from agent_os.api.routes import files_v2

        up = os.path.join(str(workspace), "uploads")
        os.makedirs(up, exist_ok=True)
        real_open = open
        raced = {"done": False}

        def racing_open(path, mode="r", *a, **kw):
            # Another upload creates race.csv right before ours opens it.
            if (not raced["done"] and "x" in mode
                    and os.path.basename(str(path)) == "race.csv"):
                raced["done"] = True
                with real_open(path, "wb") as other:
                    other.write(b"the other upload")
            return real_open(path, mode, *a, **kw)

        monkeypatch.setattr(files_v2, "open", racing_open, raising=False)
        name, dest = files_v2._write_upload_no_clobber(
            up, "race.csv", b"ours", os.path.realpath(str(workspace)))
        assert name == "race-2.csv"
        with real_open(os.path.join(up, "race.csv"), "rb") as f:
            assert f.read() == b"the other upload"
        with real_open(os.path.join(up, "race-2.csv"), "rb") as f:
            assert f.read() == b"ours"

    def test_upload_symlink_out_of_workspace_still_refused(self, client, workspace, tmp_path_factory):
        # ``workspace`` IS tmp_path, so the outside target needs its own dir.
        outside = tmp_path_factory.mktemp("outside") / "outside_target.txt"
        outside.write_bytes(b"secret")
        os.makedirs(os.path.join(str(workspace), "uploads"), exist_ok=True)
        os.symlink(str(outside), os.path.join(str(workspace), "uploads", "link.txt"))
        r = client.post(
            "/api/v2/projects/proj_1/files/upload",
            files={"file": ("link.txt", b"pwn", "text/plain")},
        )
        assert r.status_code == 400
        assert outside.read_bytes() == b"secret"


class TestDownload:
    def test_download_file(self, client):
        resp = client.get("/api/v2/projects/proj_1/files/download?path=readme.txt")
        assert resp.status_code == 200
        assert resp.content == b"hello world"

    def test_download_binary(self, client):
        resp = client.get("/api/v2/projects/proj_1/files/download?path=icon.png")
        assert resp.status_code == 200
        assert resp.content == TINY_PNG

    def test_download_nonexistent(self, client):
        resp = client.get("/api/v2/projects/proj_1/files/download?path=missing.bin")
        assert resp.status_code == 404

    def test_download_path_traversal(self, client):
        resp = client.get("/api/v2/projects/proj_1/files/download?path=../../etc/passwd")
        assert resp.status_code == 400


class TestProjectNotFound:
    def test_list_project_not_found(self, client_no_project):
        resp = client_no_project.get("/api/v2/projects/bad_id/files")
        assert resp.status_code == 404
        assert "project" in resp.json()["detail"].lower()

    def test_content_project_not_found(self, client_no_project):
        resp = client_no_project.get("/api/v2/projects/bad_id/files/content?path=x")
        assert resp.status_code == 404

    def test_upload_project_not_found(self, client_no_project):
        resp = client_no_project.post(
            "/api/v2/projects/bad_id/files/upload",
            files={"file": ("f.txt", b"data", "text/plain")},
        )
        assert resp.status_code == 404

    def test_download_project_not_found(self, client_no_project):
        resp = client_no_project.get("/api/v2/projects/bad_id/files/download?path=x")
        assert resp.status_code == 404
