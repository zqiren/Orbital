# -*- mode: python ; coding: utf-8 -*-

import importlib.util
import os
import sys

from PyInstaller.utils.hooks import collect_all, collect_submodules

block_cipher = None
project_root = os.path.abspath(os.path.join(SPECPATH, '..', '..'))

# httptools is a C-extension package (uvicorn's default HTTP parser). PyInstaller
# 6.x ships no hook for it, so plain analysis bundles only the compiled .so leaves
# and drops the pure-Python package glue (httptools/__init__.py,
# httptools/parser/__init__.py). At runtime `import httptools` then resolves to a
# PEP 420 namespace package and `httptools.HttpRequestParser` is undefined, so
# uvicorn crashes on startup. collect_all() pulls in the package modules + binaries.
_httptools_datas, _httptools_binaries, _httptools_hiddenimports = collect_all('httptools')

# Dictation (agent_os/voice) runs sherpa-onnx: a C extension that loads
# libonnxruntime from its own sherpa_onnx/lib folder (@loader_path / the
# .pyd's folder). collect_all keeps that layout. The C and C++ API libraries
# beside it are for other languages' bindings (the extension never links
# them): left out, ~8 MB.
def _sherpa_keep(entry):
    src = entry[0].replace('\\', '/')
    return ('sherpa-onnx-c-api' not in src and 'sherpa-onnx-cxx-api' not in src
            and '/include/' not in src)


_sherpa_datas, _sherpa_binaries, _sherpa_hiddenimports = collect_all('sherpa_onnx')
_sherpa_datas = [d for d in _sherpa_datas if _sherpa_keep(d)]
_sherpa_binaries = [b for b in _sherpa_binaries if _sherpa_keep(b)]

# Locate patchright driver for browser tool support.
# Without this, async_playwright().start() fails with FileNotFoundError.
_patchright_datas = []
_pr_spec = importlib.util.find_spec("patchright")
if _pr_spec and _pr_spec.submodule_search_locations:
    _pr_pkg = _pr_spec.submodule_search_locations[0]
    _driver = os.path.join(_pr_pkg, "driver")
    if os.path.isdir(_driver):
        _patchright_datas.append((_driver, "patchright/driver"))

a = Analysis(
    [os.path.join(project_root, 'agent_os', 'desktop', 'main.py')],
    pathex=[project_root],
    binaries=_httptools_binaries + _sherpa_binaries,
    datas=[
        (os.path.join(project_root, 'agent_os', 'agents', 'manifests'), 'agent_os/agents/manifests'),
        # Per-agent assets: dsh's per-spawn patch template (read in place by
        # the renderer), Pi's dispatch extension (passed to pi with -e) and
        # whatever the on-demand installer stages.
        (os.path.join(project_root, 'agent_os', 'agents', 'assets'), 'agent_os/agents/assets'),
        (os.path.join(project_root, 'agent_os', 'config'), 'agent_os/config'),
        # install.sh --project looks for this file (Contents/Resources/agent_os/
        # desktop/) before it starts the app held back for the agent
        # (open_project.py).
        (os.path.join(project_root, 'agent_os', 'desktop', 'AGENT_SETUP'), 'agent_os/desktop'),
        # Bundled ripgrep — both macOS archs; runtime picks via platform.machine().
        # Must use datas= (not binaries=) so PyInstaller does not rewrite the binary.
        (os.path.join(project_root, 'agent_os', 'vendor', 'rg', 'macos-arm64', 'rg'), 'agent_os/vendor/rg/macos-arm64'),
        (os.path.join(project_root, 'agent_os', 'vendor', 'rg', 'macos-x86_64', 'rg'), 'agent_os/vendor/rg/macos-x86_64'),
    ] + _patchright_datas + _httptools_datas + _sherpa_datas,
    hiddenimports=[
        # macOS EventKit calendar source (spec 011) — pyobjc framework is
        # imported lazily at runtime, so PyInstaller needs the explicit hint.
        'EventKit',
        # The app's own notifications (agent_os/desktop/notify.py), the same.
        'UserNotifications',
        'uvicorn.logging',
        'uvicorn.loops',
        'uvicorn.loops.auto',
        'uvicorn.protocols',
        'uvicorn.protocols.http',
        'uvicorn.protocols.http.auto',
        'uvicorn.protocols.websockets',
        'uvicorn.protocols.websockets.auto',
        'uvicorn.lifespan',
        'uvicorn.lifespan.on',
        'agent_os.api.app',
        'agent_os.platform.macos',
        'agent_os.platform.macos.provider',
        'agent_os.platform.macos.sandbox',
        'agent_os.desktop.migration',
        'agent_os.desktop.tray',
        'multipart',
        'claude_agent_sdk',
        'claude_agent_sdk.types',
        # Codex .jsonl.zst rollouts (spec 138 readers); its C backend is
        # imported by name inside the package.
        'zstandard',
        'zstandard.backend_c',
    ] + _httptools_hiddenimports + _sherpa_hiddenimports
      # Spec 138 history readers are imported by name (onboarding.sources),
      # which analysis cannot see: the rc DMG shipped without claude_code + codex.
      + collect_submodules('agent_os.onboarding.sources')
      # Task-source adapters are imported by type name (sources/registry.py).
      + collect_submodules('agent_os.sources.adapters'),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter', 'matplotlib', 'scipy', 'IPython'],
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Orbital',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=os.path.join(project_root, 'assets', 'icon.icns'),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name='Orbital',
)

# macOS .app bundle
app = BUNDLE(
    coll,
    name='Orbital.app',
    icon=os.path.join(project_root, 'assets', 'icon.icns'),
    bundle_identifier='com.orbital.desktop',
    info_plist={
        'CFBundleShortVersionString': '0.29.0',
        'CFBundleVersion': '0.29.0',
        'NSHighResolutionCapable': True,
        'LSMinimumSystemVersion': '13.0',
        'CFBundleDisplayName': 'Orbital',
        'NSHumanReadableCopyright': 'Copyright © 2026 Orbital. GPL-3.0.',
        # The Calendar task source reads events through EventKit inside this
        # process (the daemon runs in-process). macOS shows the Calendar
        # prompt only when the bundle carries a usage string: the FullAccess
        # key on macOS 14+, the plain one on macOS 13.
        'NSCalendarsFullAccessUsageDescription': 'Orbital reads the calendars you choose to turn events into tasks.',
        'NSCalendarsUsageDescription': 'Orbital reads the calendars you choose to turn events into tasks.',
        # Dictation in the composer records in the window (getUserMedia in
        # WKWebView). macOS asks for the microphone only when the bundle
        # carries this string; without it the request is refused outright.
        'NSMicrophoneUsageDescription': 'Orbital listens while you dictate a message and turns your words into text on this Mac.',
    },
)
