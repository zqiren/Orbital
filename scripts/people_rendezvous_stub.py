#!/usr/bin/env python3
"""Stand-in for the relay's People rendezvous (spec 226), for a local rig.

Two calls: PUT /{name} {"blob", "ttl"} keeps a sealed invite; GET /{name}
gives it back until it expires. It never sees a code or an invite in clear.

  .venv/bin/python scripts/people_rendezvous_stub.py --port 8640
"""
import argparse
import re
import time

import uvicorn
from fastapi import FastAPI, HTTPException, Request

NAME = re.compile(r"^[0-9a-f]{64}$")
MAX_BLOB, MAX_TTL, MAX_ITEMS = 4096, 600, 10_000
app = FastAPI()
kept: dict[str, tuple[float, str]] = {}


@app.put("/{name}")
async def put(name: str, request: Request):
    body = await request.json()
    blob, ttl = body.get("blob"), body.get("ttl")
    if not NAME.match(name) or not isinstance(blob, str) or len(blob) > MAX_BLOB:
        raise HTTPException(400)
    now = time.time()
    for k in [k for k, (exp, _) in kept.items() if exp <= now]:
        del kept[k]
    if len(kept) >= MAX_ITEMS or name in kept:
        raise HTTPException(409)
    kept[name] = (now + min(int(ttl or MAX_TTL), MAX_TTL), blob)
    return {"ok": True}


@app.get("/{name}")
async def get(name: str):
    exp, blob = kept.get(name, (0, ""))
    if exp <= time.time():
        raise HTTPException(404)
    return {"blob": blob}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8640)
    uvicorn.run(app, host="127.0.0.1", port=p.parse_args().port, log_level="info")
