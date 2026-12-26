"""WS-03.F5 probe app (not a test module): every POST is answered with a small JSON body.

`test_ws03f5_keepalive.py` serves it with a real uvicorn to time an idle keep-alive connection.
"""
from __future__ import annotations

from fastapi import FastAPI

app = FastAPI()


@app.get("/live")
def live() -> dict:
    return {"ok": True}


@app.post("/{path:path}")
def accept(path: str) -> dict:
    return {"ok": True}
