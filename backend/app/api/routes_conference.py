"""Multiplayer case conference over WebSockets.

Everyone in a room sees the same case. Messages are small JSON objects relayed to
the other participants; the room remembers the latest camera, patches and
annotations so late joiners catch up.

Message types (client -> server -> others):
  {"type": "hello", "name": "Dr. A", "color": "#..."}
  {"type": "camera", "position": [..], "target": [..]}
  {"type": "annotation", "id": "...", "point": [x,y,z], "text": "..."}
  {"type": "annotation_remove", "id": "..."}
  {"type": "patches", "patches": [[[x,y,z], ...], ...]}
  {"type": "pointer", "point": [x,y,z]}
Server -> client: {"type": "state", ...} on join, {"type": "presence", "participants": [...]}

Rooms live in memory (single server process). For multi-server deployments, replace
``ROOMS`` with Redis pub/sub.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter(tags=["conference"])

MAX_MESSAGE_BYTES = 64_000


@dataclass
class Room:
    case_id: str
    clients: dict[str, WebSocket] = field(default_factory=dict)
    names: dict[str, dict] = field(default_factory=dict)
    camera: dict | None = None
    patches: list = field(default_factory=list)
    annotations: dict[str, dict] = field(default_factory=dict)

    async def broadcast(self, message: dict, exclude: str | None = None) -> None:
        dead = []
        for cid, ws in self.clients.items():
            if cid == exclude:
                continue
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(cid)
        for cid in dead:
            self.clients.pop(cid, None)
            self.names.pop(cid, None)

    def presence(self) -> dict:
        return {"type": "presence", "participants": [{"id": k, **v} for k, v in self.names.items()]}


ROOMS: dict[str, Room] = {}


@router.websocket("/ws/rooms/{room_id}")
async def conference(ws: WebSocket, room_id: str, case_id: str = ""):
    await ws.accept()
    room = ROOMS.setdefault(room_id, Room(case_id=case_id))
    client_id = uuid.uuid4().hex[:8]
    room.clients[client_id] = ws
    room.names[client_id] = {"name": f"Guest {client_id[:4]}", "color": "#9bb7ff"}
    await ws.send_json({"type": "state", "you": client_id, "case_id": room.case_id, "camera": room.camera,
                        "patches": room.patches, "annotations": list(room.annotations.values())})
    await room.broadcast(room.presence())
    try:
        while True:
            raw = await ws.receive_text()
            if len(raw) > MAX_MESSAGE_BYTES:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            kind = msg.get("type")
            msg["from"] = client_id
            if kind == "hello":
                room.names[client_id] = {"name": str(msg.get("name", ""))[:40] or room.names[client_id]["name"],
                                         "color": str(msg.get("color", "#9bb7ff"))[:9]}
                await room.broadcast(room.presence())
                continue
            if kind == "camera":
                room.camera = {"position": msg.get("position"), "target": msg.get("target")}
            elif kind == "patches":
                room.patches = msg.get("patches", [])
            elif kind == "annotation" and msg.get("id"):
                room.annotations[msg["id"]] = {k: msg.get(k) for k in ("id", "point", "text", "from")}
            elif kind == "annotation_remove":
                room.annotations.pop(msg.get("id"), None)
            elif kind != "pointer":
                continue
            await room.broadcast(msg, exclude=client_id)
    except WebSocketDisconnect:
        pass
    finally:
        room.clients.pop(client_id, None)
        room.names.pop(client_id, None)
        if room.clients:
            await room.broadcast(room.presence())
        else:
            ROOMS.pop(room_id, None)
