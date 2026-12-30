"""Two People services joined in process (spec 226): each other's network is a
function call that checks the signature exactly as the daemon does."""

import json

import pytest

from agent_os.people import wire
from agent_os.people.service import CONNECT_PATH, PeopleError, PeopleService


class Net:
    def __init__(self):
        self.by_url, self.codes, self.down = {}, {}, set()

    async def post(self, url, raw, headers):
        base, path = url.split("/api/", 1)
        svc = self.by_url[base]
        if base in self.down:
            raise ConnectionError(base)
        path = "/api/" + path
        scope = {"type": "http", "method": "POST", "path": path,
                 "headers": [(k.encode(), v.encode()) for k, v in headers.items()]}
        peer = svc.peer_of(scope)
        if peer is None:
            return 401, {}
        body = json.loads(raw)
        try:
            if path == CONNECT_PATH:
                return 200, svc.peer_connect(peer, body, headers.get(wire.H_INVITE))
            return 200, await svc.peer_message(peer, body)
        except PeopleError as e:
            return e.status, {"detail": {"code": e.code}}


class FakeHost:
    def __init__(self, net, name, tmp, projects):
        self.net, self.name = net, name
        self.projects = {}
        for pid in projects:
            (tmp / pid).mkdir(parents=True)
            self.projects[pid] = {"project_id": pid, "name": pid, "workspace": str(tmp / pid)}
        self.at_work = False
        self.events, self.runs, self.notes, self.marks = [], [], [], []
        self.sessions, self.pick, self.agent, self.names = set(), None, "codex", {}

    def my_name(self): return self.name
    def zone(self): return None
    def cut_off(self): return None
    async def turn_on(self): pass
    async def check_reach(self): pass
    def broadcast(self, e): self.events.append(e)
    def project(self, pid): return self.projects.get(pid)
    def workspace(self, pid): return (self.projects.get(pid) or {}).get("workspace", "")
    async def pick_project(self, text, allowed): return self.pick
    async def reading_agent(self, pid, preferred): return self.agent

    async def new_session(self, pid):
        sid = f"{self.name}-s{len(self.sessions) + 1}"
        self.sessions.add(sid)
        return sid

    async def session_exists(self, pid, sid): return sid in self.sessions

    async def run(self, pid, sid, text, meta, *, files=None, agent=None):
        self.runs.append({"pid": pid, "sid": sid, "text": text, "meta": meta, "files": files or []})

    async def note(self, pid, sid, text, meta, *, files=None, agent=None, first=False):
        self.notes.append({"pid": pid, "sid": sid, "text": text, "meta": meta, "files": files or []})

    async def busy(self, pid, sid): return self.at_work

    def name_session(self, pid, sid, name): self.names[sid] = name

    async def mark(self, pid, sid, text, meta):
        self.marks.append({"sid": sid, "meta": meta})

    async def http_post(self, url, raw, headers, *, direct):
        return await self.net.post(url, raw, headers)

    async def rendezvous_put(self, name, blob, ttl):
        self.net.codes[name] = blob
        return True

    async def rendezvous_get(self, name): return self.net.codes.get(name)


class Pair:
    def __init__(self, tmp, monkeypatch):
        self.net, self.tmp, self.mp = Net(), tmp, monkeypatch
        self.a = self.make("Lin", ["boss"])
        self.b = self.make("Wang", ["design", "other"])

    def make(self, name, projects):
        base = f"http://{name.lower()}"
        self.mp.setenv("AGENT_OS_PEOPLE_BASE_URL", base)
        svc = PeopleService(self.tmp / name / "data", FakeHost(self.net, name, self.tmp / name, projects))
        real = svc._card
        def card():
            self.mp.setenv("AGENT_OS_PEOPLE_BASE_URL", base)
            return real()
        svc._card = card
        self.net.by_url[base] = svc
        return svc

    async def connect(self, projects=("design",)):
        inv = await self.a.invite()
        await self.b.join(code=inv["code"])
        self.a.accept_contact(self.b.identity().id)
        await self.quiet()
        self.b.edit_contact(self.a.identity().id, {"projects": list(projects)})

    async def quiet(self):
        import asyncio
        for _ in range(6):
            for s in (self.a, self.b):
                await s.settle()
                for t in list(s.outbox._tasks.values()):
                    if not (s.outbox._files() and self.net.down):
                        await asyncio.wait({t}, timeout=2)

    async def tool(self, svc, sid, **args):
        """The tool as an agent in session ``sid`` calls it, already approved."""
        r = svc.store.request_of_session(sid)
        pid = r["project_id"] if r else next(iter(svc.host.projects))
        out = await svc.execute(svc.plan(pid, sid, args), pid, sid, "codex")
        await self.quiet()
        return out

    async def open(self, **kw):
        """Lin's agent sends the first request; (Lin's id, Wang's copy)."""
        self.a.host.sessions.add("chat")
        out = await self.tool(self.a, "chat", to="Wang", title="January poster",
                              message="Please draft the poster, due Tuesday.",
                              notes_for_my_side="The launch is Wednesday.", **kw)
        rid = out["request_id"]
        return self.a.store.requests[rid], self.b.store.requests.get(rid)


@pytest.fixture
async def pair(tmp_path, monkeypatch):
    p = Pair(tmp_path, monkeypatch)
    yield p
    for s in (p.a, p.b):
        await s.stop()
