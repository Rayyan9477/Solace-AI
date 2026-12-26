"""WS-03.F5 probe app, served inside a service image with that image's own uvicorn flags (not a test module)."""
from __future__ import annotations

import asyncio

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse

app = FastAPI()


@app.get("/live")
def live() -> dict:
    return {"ok": True}


@app.get("/slow")
async def slow(seconds: float = 1.0) -> dict:
    await asyncio.sleep(seconds)
    return {"ok": True}


@app.get("/stream")
async def stream() -> StreamingResponse:
    async def parts():
        for i in range(4):
            yield f"part-{i};"
            await asyncio.sleep(2)

    return StreamingResponse(parts(), media_type="text/event-stream")


@app.websocket("/ws")
async def echo(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            await ws.send_text(await ws.receive_text())
    except WebSocketDisconnect:
        return
