# Orbital — An operating system for AI agents
# Copyright (C) 2026 Orbital Contributors
# SPDX-License-Identifier: GPL-3.0-or-later

"""No test may run an agent CLI installed on this machine.

Twice on 2026-12-29 a test set off Orbital's status check of the installed
agents (``claude auth status``, ``codex login status``, ``agy models``, every
agent's ``--version``). Those commands use the owner's logins and network.

``install()`` (called once by ``tests/conftest.py``) adds an interpreter audit
hook. Python announces every process start there, whichever function asked:
``subprocess``, ``asyncio.create_subprocess_*``, a third-party SDK, ``os.*``.

The rule is where the program lives, not what it is called, so an agent added
next year is covered: a program runs only if it is a stand-in (temp folder or
this repo), part of the operating system, a Python, or a tool in ``TOOLS``.
Python and node are no agents; the script or module they are given is judged.
site-packages is not allowed (claude_agent_sdk ships a ``claude`` there), only
the one driver folder in ``_drivers``.
Everything else raises ``AgentCliBlocked``. Orbital's checks catch most
exceptions, so each refusal is also remembered and fails the test at teardown.

``without_installed_agents`` gives ``create_app()`` an engine that does not
see installed agents: tests that build the real app get "no agent installed"
instead of a refusal. Stand-ins are still found.

Not covered: what a started program starts itself (a child Python does not
inherit the hook), ``ctypes`` process creation, scripts run outside pytest,
and ``live_daemon`` tests that were explicitly opted into.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import sys
import sysconfig
import tempfile
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

#: Developer tools the suite really runs, wherever they are installed. npm,
#: npx and brew are left out on purpose: they download, and npx runs agents.
TOOLS = {"git", "node", "rg"}

#: A Python interpreter, wherever it is installed: python, python3, python3.13.
_PYTHON = re.compile(r"pythonw?[\d.]*")
#: ``-c``/``-m``, alone or after other one-letter flags (``-Im``).
_PYTHON_CODE = re.compile(r"-[bBdEiIOPqRsSuvx]*([cm])(.*)")

_SHELLS = {"sh", "bash", "zsh", "dash", "ksh"}
#: Programs that start the program named in their arguments, with the options
#: of theirs that take a value.
_LAUNCHERS = {
    "sandbox-exec": {"-p", "-f", "-n", "-D"}, "env": {"-u", "-C", "-S"},
    "nohup": set(), "nice": {"-n"}, "time": set(), "timeout": {"-s", "-k"},
    "setsid": set(), "exec": {"-a"}, "command": set(), "builtin": set(),
}
_SHELL_WORDS = {"if", "then", "else", "elif", "do", "while", "until", "!", "{", "call", "&"}
_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\'[^\']*\'|[;&|\n(){}`]|(?:\\.|[^\s;&|(){}`"\'])+')
_ASSIGNMENT = re.compile(r"^[A-Za-z_]\w*=")

# Taken now: tests replace these (and ``sys.platform``) under the guard's feet.
_WINDOWS = sys.platform == "win32"
_isfile, _access, _realpath = os.path.isfile, os.access, os.path.realpath

#: Folders the guard's own tests want treated as "installed on this machine".
treat_as_installed: list[str] = []


class AgentCliBlocked(RuntimeError):
    """A test tried to run a program installed on this machine."""


# ---------------------------------------------------------------------------
# Which programs may run
# ---------------------------------------------------------------------------

def _under(path: str, roots) -> bool:
    path = os.path.normcase(path)
    return any(path.startswith(os.path.normcase(str(r)).rstrip("\\/") + os.sep)
               for r in roots if r)


def _both(path) -> set[str]:
    return {os.path.abspath(str(path)), _realpath(str(path))}


def _stem(path: str) -> str:
    name = re.split(r"[\\/]", path)[-1].lower()
    return re.sub(r"\.(exe|cmd|bat|com)$", "", name)


def _system_roots() -> list[str]:
    if _WINDOWS:
        git = shutil.which("git")
        # Git for Windows brings sh, sleep and the rest: <root>\cmd\git.exe.
        return [os.environ.get("SystemRoot") or r"C:\Windows",
                *([str(Path(git).parent.parent)] if git else [])]
    return ["/bin", "/sbin", "/usr/bin", "/usr/sbin", "/usr/libexec", "/System",
            "/private/var/select"]


def _agent_commands() -> set[str]:
    """Commands Orbital's own manifests declare: refused even in /usr/bin,
    where a Linux package can put them."""
    out = set()
    for path in (REPO / "agent_os" / "agents" / "manifests").glob("*.yaml"):
        out.update(re.findall(r'^  command: "([^"]+)"', path.read_text(encoding="utf-8"), re.M))
    return out


_temp_roots = _both(tempfile.gettempdir())
_pythons = set().union(*(_both(p) for p in (
    sys.executable, getattr(sys, "_base_executable", None)) if p))
#: The browser driver of patchright, a dependency Orbital declares, in this
#: Python's own environment: its bundled node runs its ``package/cli.js``.
_drivers = set().union(*(_both(os.path.join(sysconfig.get_path(kind), "patchright", "driver"))
                         for kind in ("purelib", "platlib")))
_system = _system_roots()
_agents = _agent_commands()


def allow_temp_root(path) -> None:
    """pytest's own temp folder, when ``--basetemp`` puts it elsewhere."""
    _temp_roots.update(_both(path))


def _place_ok(path: str) -> bool:
    if _under(path, treat_as_installed):
        return False
    if _under(path, _temp_roots) or _under(path, _drivers) or path in _pythons:
        return True
    if _under(path, [REPO]):
        parts = Path(path).parts
        return ".venv" not in parts and "node_modules" not in parts
    stem = _stem(path)
    if stem in TOOLS or _PYTHON.fullmatch(stem):
        return True
    return _under(path, _system) and stem not in _agents


def is_installed_program(path: str) -> bool:
    """``path`` exists on this machine and is neither a stand-in nor a tool
    the suite may run. A link is judged by both ends."""
    if not _isfile(path):
        return False
    return not (_place_ok(os.path.abspath(path)) and
                (_stem(path) in TOOLS or _place_ok(_realpath(path))))


def _find(program: str, env, cwd) -> str | None:
    """The file a bare name or path stands for; not ``shutil.which``, which
    tests replace."""
    if re.search(r"[\\/]", program):
        folders, program = [cwd or os.getcwd()], os.path.expanduser(program)
    else:
        path = (os.environ if env is None else env).get("PATH") or os.defpath
        folders = [os.path.join(cwd or os.getcwd(), d) for d in path.split(os.pathsep)]
    endings = [""]
    if _WINDOWS:
        endings += os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(";")
    for folder in folders:
        for ending in endings:
            path = os.path.join(folder, program + ending)
            if _isfile(path) and _access(path, os.X_OK):
                return path
    return None


def refused_program(argv: list[str], env=None, cwd=None, *, login=False) -> str | None:
    """The installed program this command line would run, or None.

    A program that does not exist is let through: nothing can run, and the
    caller gets the ordinary "not found". Only a login shell, which rebuilds
    PATH, is refused by the agent's name alone.
    """
    if not argv:
        return None
    program, rest = argv[0], argv[1:]
    stem = _stem(program)
    found = _find(program, env, cwd)
    if found is None:
        if login and stem in _agents:
            return program
    elif is_installed_program(found):
        return found

    def inner(words):
        return refused_program(words, env, cwd, login=login)

    if stem in _LAUNCHERS:
        takes_value, i = _LAUNCHERS[stem], 0
        if stem == "command" and rest[:1] in (["-v"], ["-V"]):
            return None  # asks where a program is
        while i < len(rest) and (rest[i].startswith("-") or _ASSIGNMENT.match(rest[i])
                                 or (stem == "timeout" and rest[i][:1].isdigit())):
            i += 2 if rest[i] in takes_value else 1
        return inner(rest[i:])
    if stem == "cmd":
        for i, word in enumerate(rest):
            if word.lower() in ("/c", "/k"):
                return refused_in_shell(" ".join(rest[i + 1:]), env, cwd)
        return None
    python = _PYTHON.fullmatch(stem)
    if stem in _SHELLS or stem == "node" or python:
        for i, word in enumerate(rest):
            if stem in _SHELLS and re.fullmatch(r"-[a-z]*c[a-z]*", word):
                flags = "".join(w for w in rest[:i + 1] if w.startswith("-"))
                text = next((w for w in rest[i + 1:] if not w.startswith("-")), "")
                return refused_in_shell(text, env, cwd,
                                        login=login or "l" in flags or "i" in flags)
            code = _PYTHON_CODE.fullmatch(word) if python else None
            if code:
                module = (code[2] or "".join(rest[i + 1:i + 2])).split(".")[0]
                # Another Python's own packages can be an agent
                # (``~/.agent/venv/bin/python -m agent``).
                foreign = found is not None and os.path.dirname(
                    os.path.abspath(found)) not in map(os.path.dirname, _pythons)
                if code[1] == "m" and foreign and module not in sys.stdlib_module_names:
                    return f"{found} -m {module}"
                return None
            if stem == "node" and word in ("-e", "--eval", "-p", "--print"):
                return None
            # The first word that is a file is the script; one that is not is
            # an option's value (``-X utf8``).
            script = os.path.join(cwd or os.getcwd(), word)
            if not word.startswith("-") and _isfile(script):
                return script if is_installed_program(script) else None
    return None


def refused_in_shell(text: str, env=None, cwd=None, *, login=False) -> str | None:
    """``refused_program`` for every simple command in a shell string."""
    words: list[str] = []

    def check():
        while words and (_ASSIGNMENT.match(words[0]) or words[0] in _SHELL_WORDS):
            words.pop(0)
        hit = refused_program(list(words), env, cwd, login=login) if words else None
        words.clear()
        return hit

    for token in _TOKEN.findall(text):
        if len(token) == 1 and token in ";&|\n(){}`":
            hit = check()
        elif token[0] in "\"'":
            words.append(token[1:-1])
            hit = (refused_in_shell(token[1:-1], env, cwd, login=login)
                   if token[0] == '"' and ("$(" in token or "`" in token) else None)
        else:
            words.append(token if _WINDOWS else re.sub(r"\\(.)", r"\1", token))
            hit = None
        if hit:
            return hit
    return check()


# ---------------------------------------------------------------------------
# The hook
# ---------------------------------------------------------------------------

_installed = False
_lifted = False
_refusals: list[str] = []


def _text(value) -> str:
    return os.fsdecode(value) if isinstance(value, (bytes, os.PathLike)) else str(value)


def _words(args) -> list[str]:
    if isinstance(args, (str, bytes, os.PathLike)):
        line = _text(args)  # Windows: one command line
        return [t[1:-1] if t[0] == '"' else t for t in re.findall(r'"[^"]*"|[^\s"]+', line)]
    return [_text(a) for a in args]


def _env(env):
    return None if env is None else {_text(k): _text(v) for k, v in dict(env).items()}


def _hook(event: str, args: tuple) -> None:
    if event == "subprocess.Popen":
        executable, argv, cwd, env = args
        words = _words(argv)
        if executable is not None and words and _stem(_text(executable)) != _stem(words[0]):
            words[0] = _text(executable)
        cwd = None if cwd is None else _text(cwd)
    elif event == "os.system":
        words, cwd, env = ["sh", "-c", _text(args[0])], None, None
    elif event in ("os.posix_spawn", "os.exec"):
        path, argv, env = args
        words, cwd = [_text(path), *_words(argv)[1:]], None
    elif event == "os.spawn":
        _mode, path, argv, env = args
        words, cwd = [_text(path), *_words(argv)[1:]], None
    elif event == "pty.spawn":
        words, cwd, env = _words(args[0]), None, None
    else:
        return
    if _lifted:
        return
    program = refused_program(words, _env(env), cwd)
    if program is None:
        return
    message = (f"A test tried to run a program installed on this machine: {program}\n"
               f"  command: {' '.join(words)[:400]}\n"
               f"  during: {os.environ.get('PYTEST_CURRENT_TEST', 'collection')} "
               f"(thread {threading.current_thread().name})\n"
               "  Tests must not run agent CLIs. Use a stand-in: a script in tmp_path, or a "
               "patched spawn. See tests/agent_cli_guard.py.")
    _refusals.append(message)
    raise AgentCliBlocked(message)


def install() -> None:
    global _installed
    if not _installed:
        _installed = True
        sys.addaudithook(_hook)


def set_live(live: bool) -> None:
    """Lift the guard for a ``live_daemon`` test someone opted into."""
    global _lifted
    _lifted = live


def fail_on_refusals() -> None:
    """Fail the current test if anything was refused, even if the code under
    test swallowed the exception."""
    if _refusals:
        text = "\n".join(_refusals)
        _refusals.clear()
        pytest.fail(text, pytrace=False)


def unreported() -> list[str]:
    return list(_refusals)


@contextlib.contextmanager
def expected():
    """For the guard's own tests: collect refusals instead of failing."""
    before = len(_refusals)
    caught: list[str] = []
    try:
        yield caught
    finally:
        caught.extend(_refusals[before:])
        del _refusals[before:]


# ---------------------------------------------------------------------------
# create_app() without the machine's agents
# ---------------------------------------------------------------------------

def without_installed_agents(engine_class):
    """``SetupEngine`` for the real app under test: a copy of an agent that is
    installed on this machine counts as one that does not start, and no check
    command is run on it."""

    class SetupEngineWithoutInstalledAgents(engine_class):
        def _starts(self, manifest, binary, **kwargs):
            return not is_installed_program(binary) and super()._starts(
                manifest, binary, **kwargs)

        def _run_check_command(self, command, env=None):
            if refused_in_shell(command, env):
                return None
            return super()._run_check_command(command, env)

    return SetupEngineWithoutInstalledAgents
