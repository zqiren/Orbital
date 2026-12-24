# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""Pasted and dropped files the web view does not hand to the page (macOS).

A file with a lasting path (Finder) is attached by that path, never copied.
Everything else a person can paste or drag as a file has no such path: image
data (a screenshot, an image copied in WeChat or a browser), a file promise
(the source app writes the file only after the drop), or a file in another
app's own storage, which that app may delete and an agent may not be allowed
to read. Those are saved here first, in a temporary folder ("staged"). The
page then asks for the staged file to be moved into a project's ``uploads/``
(:func:`save_staged`), with the name and the retry it uses for any upload. The
Workbench composer does that at send time, when the project is known.

Why the shell does it, measured with a real WKWebView on macOS 15.6: a drag
that carries only image data reaches the page as a ``drop`` event with no
types and no files, and a drag whose file promise is not kept sends the page
no ``drop`` event at all.

* **Paste**: the page calls the bridge (:func:`paste_files`) when the paste is
  not plain text. A plain-text paste never comes here.
* **Drag**: :func:`install` hooks pywebview's web view class. A drag with a
  lasting path, or with nothing file-like, goes on to pywebview untouched. The
  others are taken here; the page gets a ``drop`` event at the same point that
  carries a token, and collects the result with :func:`take_drop`.

Windows and Linux: nothing here is installed; the page uploads as before.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)

FILE_URL = "public.file-url"
TEXT = "public.utf8-plain-text"

# Best first: an app usually offers one image in several of these.
IMAGE_TYPES = (
    ("public.png", "png"),
    ("public.jpeg", "jpg"),
    ("com.compuserve.gif", "gif"),
    ("org.webmproject.webp", "webp"),
    ("public.heic", "heic"),
    ("public.tiff", "tiff"),
)

# A file promise, new and old style (besides what NSFilePromiseReceiver lists).
PROMISE_TYPES = (
    "com.apple.NSFilePromiseItemMetaData",
    "com.apple.pasteboard.promised-file-content-type",
    "com.apple.pasteboard.promised-file-url",
    "Apple files promise pasteboard type",
)

# A promised file is given up on after this long without a byte arriving.
PROMISE_STALL_SECONDS = 30.0
MAIN_THREAD_SECONDS = 20.0
_KEEP_DROPS = 8


@dataclass
class Item:
    """One pasteboard item: a file path, image data, or neither."""
    path: str | None = None
    image: tuple[str, bytes] | None = None      # (extension, bytes)


# ── staging ─────────────────────────────────────────────────────────────────

_stage_lock = threading.Lock()
_stage_root: str | None = None


def _staging_root() -> str:
    global _stage_root
    with _stage_lock:
        if _stage_root is None or not os.path.isdir(_stage_root):
            _stage_root = os.path.realpath(tempfile.mkdtemp(prefix="orbital-attach-"))
        return _stage_root


def _new_stage_dir() -> str:
    path = os.path.join(_staging_root(), uuid.uuid4().hex)
    os.makedirs(path)
    return path


def _staged_entry(path: str) -> dict | None:
    from agent_os.desktop.main import local_file_entries
    entries = local_file_entries([path])
    return {**entries[0], "staged": True} if entries else None


def _stage_image(ext: str, data: bytes) -> dict | None:
    if ext == "tiff":
        ext, data = _tiff_to_png(data)
    path = os.path.join(_new_stage_dir(), f"image.{ext}")
    with open(path, "wb") as f:
        f.write(data)
    return _staged_entry(path)


def _stage_copy(src: str) -> dict | None:
    path = os.path.join(_new_stage_dir(), os.path.basename(src))
    shutil.copyfile(src, path)
    return _staged_entry(path)


def _tiff_to_png(data: bytes) -> tuple[str, bytes]:
    """TIFF is the macOS clipboard's raw image format; models read PNG."""
    try:
        import AppKit
        rep = AppKit.NSBitmapImageRep.imageRepWithData_(data)
        png = rep.representationUsingType_properties_(AppKit.NSBitmapImageFileTypePNG, {})
        if png:
            return "png", bytes(png)
    except Exception:
        logger.warning("could not convert a TIFF to PNG; keeping the TIFF", exc_info=True)
    return "tiff", data


def save_staged(path: str, project_id: str, name: str) -> dict:
    """Move a staged file into the project's ``uploads/`` as ``name``: the
    upload route's ``{path, size}``. The staged file stays when this fails,
    so the chip's retry works. Only a staged file is accepted."""
    from fastapi import HTTPException

    from agent_os.api.routes import files_v2

    real = os.path.realpath(path)
    if not real.startswith(_staging_root() + os.sep) or not os.path.isfile(real):
        raise ValueError("The file is no longer available")
    try:
        saved = files_v2.save_into_uploads(project_id, name, real)
    except HTTPException as exc:
        raise ValueError(str(exc.detail)) from exc
    shutil.rmtree(os.path.dirname(real), ignore_errors=True)
    return saved


# ── from pasteboard items to page entries ───────────────────────────────────


def _passing_roots() -> list[str]:
    """Folders whose files belong to another app and may vanish: app storage
    and the per-user temporary folder (a screenshot's floating thumbnail)."""
    home = os.path.expanduser("~")
    roots = (os.path.join(home, "Library", "Containers"),
             os.path.join(home, "Library", "Group Containers"),
             tempfile.gettempdir())
    return [os.path.realpath(r) for r in roots]


def is_lasting_file(path: str | None) -> bool:
    """A regular file the user keeps somewhere: attached by its own path."""
    if not path or not os.path.isfile(path):
        return False
    real = os.path.realpath(path)
    return not any(real.startswith(root + os.sep) for root in _passing_roots())


def collect(items: list[Item], copy_all: bool = False) -> dict:
    """``{files, failed}`` for the page: a path entry per lasting file, a
    staged entry for the rest, and how many could not be read. ``copy_all``
    (the queue composer, whose items hold project files only) stages all."""
    from agent_os.desktop.main import local_file_entries
    files: list[dict] = []
    failed = 0
    for item in items:
        if item.path is None and item.image is None:
            continue
        entry = None
        try:
            if item.path and os.path.isfile(item.path):
                if not copy_all and is_lasting_file(item.path):
                    entry = next(iter(local_file_entries([item.path])), None)
                else:
                    entry = _stage_copy(item.path)
        except OSError:
            logger.warning("could not copy a pasted or dropped file", exc_info=True)
        # A folder's icon is not the folder: no image stands in for it.
        if entry is None and item.image and not (item.path and os.path.isdir(item.path)):
            try:
                entry = _stage_image(*item.image)
            except OSError:
                logger.warning("could not save a pasted or dropped image", exc_info=True)
        if entry is None:
            failed += 1
        else:
            files.append(entry)
    return {"files": files, "failed": failed}


# ── reading NSPasteboard (main thread) ──────────────────────────────────────


def _path_of(url_string: Any) -> str | None:
    import Foundation
    url = Foundation.NSURL.URLWithString_(str(url_string))
    if url is None or not url.isFileURL():
        return None
    url = url.filePathURL() or url
    return str(url.path()) if url.path() else None


def _image_of(ns_item) -> tuple[str, bytes] | None:
    types = {str(t) for t in ns_item.types() or ()}
    for uti, ext in IMAGE_TYPES:
        if uti in types:
            data = ns_item.dataForType_(uti)
            if data is not None and len(data):
                return ext, bytes(data)
    return None


def read_items(pb) -> list[Item]:
    """The pasteboard's items: the file URL first, and image data as well when
    the item has no lasting file."""
    out: list[Item] = []
    for ns_item in pb.pasteboardItems() or ():
        url = ns_item.stringForType_(FILE_URL)
        item = Item(path=_path_of(url) if url else None)
        if not is_lasting_file(item.path):
            item.image = _image_of(ns_item)
        out.append(item)
    if not any(i.path for i in out):
        # Older apps put a plain list of paths on the pasteboard.
        names = pb.propertyListForType_("NSFilenamesPboardType")
        if names:
            return [Item(path=str(n)) for n in names]
    return out


def _call_on_main(func: Callable[[], Any], timeout: float = MAIN_THREAD_SECONDS) -> Any:
    """``func()`` on the AppKit main thread, waiting for its result. Bridge
    calls run on their own thread, so the main thread is free to answer."""
    import AppKit
    if AppKit.NSThread.isMainThread():
        return func()
    done = threading.Event()
    box: dict[str, Any] = {}

    def _run():
        try:
            box["value"] = func()
        except Exception as exc:  # noqa: BLE001 - re-raised on the caller's thread
            box["error"] = exc
        finally:
            done.set()

    AppKit.NSOperationQueue.mainQueue().addOperationWithBlock_(_run)
    if not done.wait(timeout):
        raise TimeoutError("the clipboard did not answer")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def paste_files(copy_all: bool = False, pasteboard=None) -> dict:
    """The clipboard's files and images, as :func:`collect` returns them."""
    def _read():
        import AppKit
        pb = pasteboard if pasteboard is not None else AppKit.NSPasteboard.generalPasteboard()
        return read_items(pb)

    return collect(_call_on_main(_read), copy_all)


# ── drops ───────────────────────────────────────────────────────────────────


@dataclass
class Drop:
    """One drop taken from the web view, until the page collects it."""
    items: list[Item]
    folder: str | None = None           # where the source app writes promises
    expected: int = 0
    received: list[str] = field(default_factory=list)
    errors: int = 0
    keep: Any = None                    # AppKit objects at work until then
    changed: threading.Condition = field(default_factory=threading.Condition)

    def on_promise(self, path: str | None) -> None:
        with self.changed:
            if path:
                self.received.append(path)
            else:
                self.errors += 1
            self.changed.notify_all()

    def _settled(self) -> bool:
        return len(self.received) + self.errors >= self.expected

    def wait(self, stall: float) -> None:
        """Until every promise is kept or broken, or nothing arrives for
        ``stall`` seconds (a large file keeps growing on disk meanwhile)."""
        last, since = -1, time.monotonic()
        with self.changed:
            while not self._settled():
                self.changed.wait(min(0.5, stall))
                size = _folder_size(self.folder) + len(self.received)
                if size != last:
                    last, since = size, time.monotonic()
                elif time.monotonic() - since >= stall:
                    return


def _folder_size(folder: str | None) -> int:
    total = 0
    for base, _dirs, names in os.walk(folder) if folder else ():
        for name in names:
            try:
                total += os.path.getsize(os.path.join(base, name))
            except OSError:
                pass
    return total


_drops: dict[str, Drop] = {}


def _keep(drop: Drop) -> str:
    token = uuid.uuid4().hex
    _drops[token] = drop
    # A drop that landed outside every composer is never collected.
    while len(_drops) > _KEEP_DROPS:
        _drops.pop(next(iter(_drops)), None)
    return token


def take_drop(token: str, copy_all: bool = False, stall: float | None = None) -> dict:
    """What a taken drop brought, once: the promised files when the source
    app wrote them, else the image data it also offered."""
    drop = _drops.pop(token, None)
    if drop is None:
        return {"files": [], "failed": 1}
    if not drop.expected:
        return collect(drop.items, copy_all)
    drop.wait(PROMISE_STALL_SECONDS if stall is None else stall)
    files = []
    for path in list(drop.received):
        entry = _staged_entry(_own_folder(path))
        if entry:
            files.append(entry)
    if files:
        return {"files": files, "failed": max(0, drop.expected - len(files))}
    fallback = collect(drop.items, copy_all)
    if not fallback["files"]:
        fallback["failed"] = max(1, fallback["failed"])
    return fallback


def _own_folder(path: str) -> str:
    """A promised file moved to a staging folder of its own (saving one file
    removes its folder, and the others must stay)."""
    try:
        dest = os.path.join(_new_stage_dir(), os.path.basename(path))
        os.rename(path, dest)
        return dest
    except OSError:
        return path


def _promise_types() -> list[str]:
    import AppKit
    listed = [str(t) for t in AppKit.NSFilePromiseReceiver.readableDraggedTypes()]
    return listed + [t for t in PROMISE_TYPES if t not in listed]


def should_take(pb) -> bool:
    """Does this drag need the shell? Read on every drag move: types and file
    URLs only, never the data."""
    items = pb.pasteboardItems() or ()
    paths = [_path_of(u) for u in (i.stringForType_(FILE_URL) for i in items) if u]
    if any(p and (is_lasting_file(p) or os.path.isdir(p)) for p in paths):
        return False    # Finder: pywebview hands the page the real paths
    if any(p and os.path.isfile(p) for p in paths):
        return True
    if not paths and pb.propertyListForType_("NSFilenamesPboardType"):
        return False
    if pb.availableTypeFromArray_(_promise_types()):
        return True
    if pb.availableTypeFromArray_([TEXT]):
        return False    # dragged text that also has a picture of itself
    return bool(pb.availableTypeFromArray_([uti for uti, _ in IMAGE_TYPES]))


def begin_drop(pb) -> str:
    """Take the drop's content now (the pasteboard is only good during the
    drop) and return its token."""
    drop = Drop(items=read_items(pb))
    if not any(i.path and os.path.isfile(i.path) for i in drop.items):
        _receive_promises(pb, drop)
    return _keep(drop)


def _receive_promises(pb, drop: Drop) -> None:
    import AppKit
    import Foundation
    receivers = pb.readObjectsForClasses_options_([AppKit.NSFilePromiseReceiver], None) or ()
    if not receivers:
        return
    drop.folder = _new_stage_dir()
    folder = Foundation.NSURL.fileURLWithPath_isDirectory_(drop.folder, True)

    def _reader(url, error):
        drop.on_promise(str(url.path()) if error is None and url is not None else None)

    queue = AppKit.NSOperationQueue.alloc().init()
    drop.keep = (receivers, queue)
    for receiver in receivers:
        drop.expected += max(1, len(receiver.fileTypes() or ()))
        receiver.receivePromisedFilesAtDestination_options_operationQueue_reader_(
            folder, {}, queue, _reader)


def drop_js(token: str, x: float, y: float) -> str:
    """JS: a ``drop`` event at the point of the drop, carrying the token. The
    composer under it handles it like any drop (``useAttachments``)."""
    return (
        "(function(x,y,token){"
        "var el=document.elementFromPoint(x,y)||document.body;"
        "var ev=new DragEvent('drop',{bubbles:true,cancelable:true,clientX:x,clientY:y,"
        "dataTransfer:new DataTransfer()});"
        "ev.orbitalDrop=token;el.dispatchEvent(ev);"
        f"}})({json.dumps(x)},{json.dumps(y)},{json.dumps(token)})"
    )


# ── the web view ────────────────────────────────────────────────────────────

_COPY = 1   # NSDragOperationCopy


def install(run_js: Callable[[str], Any], cocoa=None) -> bool:
    """Hook pywebview's web view class, before ``webview.start``. ``run_js``
    runs a script in the window. Methods are added to the class, not to a
    subclass, as ``context_menu.install_macos`` explains."""
    try:
        import objc
        if cocoa is None:
            from webview.platforms import cocoa  # noqa: PLW0621
        cls = cocoa.BrowserView.WebKitHost
        original = cls.__dict__["performDragOperation_"].callable
    except Exception:
        logger.exception("could not install the drop handler (macOS)")
        return False

    def _ours(sender) -> bool:
        try:
            return sender.draggingSource() is None and should_take(sender.draggingPasteboard())
        except Exception:
            logger.exception("could not read the drag; the web view handles it")
            return False

    # The web view refuses a drag whose types it (or the page) does not know;
    # then no drop would come at all.
    def draggingEntered_(self, sender):
        op = objc.super(cls, self).draggingEntered_(sender)
        return op or (_COPY if _ours(sender) else 0)

    def draggingUpdated_(self, sender):
        op = objc.super(cls, self).draggingUpdated_(sender)
        return op or (_COPY if _ours(sender) else 0)

    def performDragOperation_(self, sender):
        if not _ours(sender):
            return original(self, sender)
        try:
            point = self.convertPoint_fromView_(sender.draggingLocation(), None)
            zoom = float(self.pageZoom() or 1.0)
            token = begin_drop(sender.draggingPasteboard())
        except Exception:
            logger.exception("could not take the drop; the web view handles it")
            return original(self, sender)
        # For the page the drag is over; the drop comes as its own event.
        objc.super(cls, self).draggingExited_(sender)
        script = drop_js(token, point.x / zoom, point.y / zoom)
        # evaluate_js waits for the main thread, which is this one.
        threading.Thread(target=run_js, args=(script,), daemon=True).start()
        return True

    try:
        objc.classAddMethods(cls, [
            objc.selector(draggingEntered_, selector=b"draggingEntered:", signature=b"Q@:@"),
            objc.selector(draggingUpdated_, selector=b"draggingUpdated:", signature=b"Q@:@"),
            objc.selector(performDragOperation_, selector=b"performDragOperation:",
                          signature=objc._C_NSBOOL + b"@:@"),
        ])
        return True
    except Exception:
        logger.exception("could not install the drop handler (macOS)")
        return False


def register_types(window) -> None:
    """Let the web view receive the kinds of drag it does not register for
    itself (new-style promises, JPEG, HEIC). On ``loaded``, main thread."""
    try:
        from webview.platforms import cocoa
        view = cocoa.BrowserView.instances[window.uid].webview
        wanted = [str(t) for t in view.registeredDraggedTypes()]
        for t in [*_promise_types(), *(uti for uti, _ in IMAGE_TYPES)]:
            if t not in wanted:
                wanted.append(t)
        view.registerForDraggedTypes_(wanted)
    except Exception:
        logger.exception("could not register the extra drag types (macOS)")
