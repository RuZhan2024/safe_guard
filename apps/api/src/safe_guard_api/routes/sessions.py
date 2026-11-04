"""Monitoring sessions and the frame stream (tasks M4-05 to M4-07).

WebSocket protocol, version 1 (all messages are JSON objects with ``type`` and ``v``):

Client to server
    ``{"type": "frames", "v": 1, "frames": [{"t_ms", "landmarks", "visibility"}, ...]}``
        ``t_ms``: client clock in ms (increasing); ``landmarks``: 33 x [x, y, z] in
        normalised image coordinates, or ``null`` when no person was detected;
        ``visibility``: 33 numbers.
    ``{"type": "ping", "v": 1}``

Server to client
    ``{"type": "hello", ...}`` once after connecting.
    ``{"type": "status", "t_ms", "p", "smoothed", "state", "spread", "event_id",
        "dropped"}`` per scored window (every stride); ``state`` is ``normal | watch | fall``;
        ``spread`` is how much an ensemble's members disagree (0 for a single model).
    ``{"type": "event", "event_id", "phase": "started" | "ended", "stream_t_s"}``
    ``{"type": "pong"}``; ``{"type": "error", "code", "detail"}``.

Close codes: 4401 not logged in, 4404 unknown session, 4409 replaced by a newer connection.
Reconnecting to the same session continues its state.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from typing import Any

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, status

from safe_guard_api.deps import CurrentUser, State, user_from_cookie
from safe_guard_api.pipeline import Output, parse_frame
from safe_guard_api.schemas import SessionClosed, SessionIn, SessionOut
from safe_guard_api.sessions import MonitorSession, TooManySessionsError
from safe_guard_api.state import AppState
from safe_guard_api.store import create_event, end_event, save_clip

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/sessions", tags=["sessions"])
PROTOCOL = 1


@router.post("", status_code=status.HTTP_201_CREATED)
def create_session(body: SessionIn, user: CurrentUser, state: State) -> SessionOut:
    try:
        session = state.sessions.create(user.id, body.source, body.width / body.height)
    except TooManySessionsError:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "too many active sessions"
        ) from None
    spec = state.bundle.spec
    return SessionOut(
        session_id=session.id,
        stream_path=f"/api/sessions/{session.id}/stream",
        model_version=state.model_version,
        window_s=spec.window_s,
        stride_s=spec.stride_s,
    )


@router.delete("/{session_id}")
async def close_session(session_id: str, user: CurrentUser, state: State) -> SessionClosed:
    """End a session. An alert still waiting for confirmation is raised now."""
    session = state.sessions.get(session_id, user.id)
    if session is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "session not found")
    await finish_session(state, session)
    return SessionClosed(event_ids=sorted(session.event_ids.values()))


async def finish_session(state: AppState, session: MonitorSession) -> None:
    """End a session: raise or close its events and store unfinished clips."""
    async with session.lock:
        if session.closed:
            return
        state.sessions.remove(session.id)
        out = session.pipeline.close()
        await persist(state, session, out)
        steps = sorted(session.step_ms)
        if steps:
            log.info(
                "session %s closed: %d windows scored, scoring p50 %.1f ms, p95 %.1f ms, "
                "%d events, %d messages dropped",
                session.id,
                session.pipeline.windows_scored,
                steps[len(steps) // 2],
                steps[int(0.95 * (len(steps) - 1))],
                len(session.event_ids),
                session.dropped_messages,
            )


async def persist(state: AppState, session: MonitorSession, out: Output) -> list[dict[str, Any]]:
    """Store what the pipeline reported; returns the event messages for the client."""
    messages: list[dict[str, Any]] = []
    notify = False
    for started in out.started:
        event_id, queued = await asyncio.to_thread(
            create_event,
            state.db,
            session_id=session.id,
            source=session.source,
            started=started,
            model_version=state.model_version,
            preset=state.preset,
            notify=True,
        )
        notify = notify or queued > 0
        session.event_ids[started.key] = event_id
        session.open_event = event_id
        log.info("fall event %s started (session %s)", event_id, session.id)
        messages.append(
            {
                "type": "event",
                "v": PROTOCOL,
                "event_id": event_id,
                "phase": "started",
                "stream_t_s": started.stream_t_s,
            }
        )
    for clip in out.clips:
        event_id = session.event_ids.get(clip.key)
        if event_id is not None:
            await asyncio.to_thread(save_clip, state.db, event_id, clip.frames, clip.complete)
    for ended in out.ended:
        event_id = session.event_ids.get(ended.key)
        if event_id is not None:
            await asyncio.to_thread(end_event, state.db, event_id, ended.peak)
            if session.open_event == event_id:
                session.open_event = None
            messages.append(
                {
                    "type": "event",
                    "v": PROTOCOL,
                    "event_id": event_id,
                    "phase": "ended",
                    "stream_t_s": ended.stream_t_s,
                }
            )
    if notify:
        state.outbox.wake.set()
    return messages


def _error(code: str, detail: str) -> dict[str, Any]:
    return {"type": "error", "v": PROTOCOL, "code": code, "detail": detail}


@router.websocket("/{session_id}/stream")
async def stream(websocket: WebSocket, session_id: str) -> None:
    state: AppState = websocket.app.state.sg
    user = await asyncio.to_thread(
        user_from_cookie, state, websocket.cookies.get(state.settings.cookie_name)
    )
    if user is None:
        await websocket.close(code=4401, reason="not logged in")
        return
    session = state.sessions.get(session_id, user.id)
    if session is None:
        await websocket.close(code=4404, reason="unknown session")
        return
    await websocket.accept()
    session.connection += 1
    me = session.connection
    session.touch()
    await websocket.send_json(
        {
            "type": "hello",
            "v": PROTOCOL,
            "session_id": session.id,
            "model_version": state.model_version,
            "preset": state.preset,
            "window_s": state.bundle.spec.window_s,
            "stride_s": state.bundle.spec.stride_s,
        }
    )
    queue: deque[str] = deque(maxlen=state.settings.queue_messages)
    ready = asyncio.Event()

    async def receive() -> None:
        while True:
            text = await websocket.receive_text()
            if len(queue) == queue.maxlen:
                session.dropped_messages += 1  # under load the oldest frames are dropped
            queue.append(text)
            ready.set()

    async def process() -> None:
        while True:
            await ready.wait()
            ready.clear()
            while queue:
                if session.connection != me or session.closed:
                    return
                for msg in await handle(state, session, queue.popleft()):
                    await websocket.send_json(msg)

    receiver = asyncio.create_task(receive())
    processor = asyncio.create_task(process())
    try:
        done, _pending = await asyncio.wait(
            {receiver, processor}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in done:
            exc = task.exception()
            if exc is not None and not isinstance(exc, WebSocketDisconnect):
                raise exc
        if session.connection != me:
            await websocket.close(code=4409, reason="replaced by a newer connection")
        elif session.closed:
            await websocket.close(code=1000, reason="session closed")
    except WebSocketDisconnect:
        pass
    finally:
        receiver.cancel()
        processor.cancel()


async def handle(state: AppState, session: MonitorSession, text: str) -> list[dict[str, Any]]:
    """Process one client message; returns the messages to send back."""
    try:
        msg: Any = json.loads(text)
    except json.JSONDecodeError:
        return [_error("bad_json", "message is not valid JSON")]
    if not isinstance(msg, dict):
        return [_error("bad_message", "message must be a JSON object")]
    body: dict[str, Any] = msg  # pyright: ignore[reportUnknownVariableType]
    kind = body.get("type")
    if kind == "ping":
        session.touch()
        return [{"type": "pong", "v": PROTOCOL}]
    if kind != "frames":
        return [_error("bad_message", f"unknown message type {kind!r}")]
    raw: Any = body.get("frames")
    if not isinstance(raw, list):
        return [_error("bad_message", "frames must be a list")]
    frames_raw: list[Any] = raw  # pyright: ignore[reportUnknownVariableType]
    if len(frames_raw) > state.settings.max_frames_per_message:
        return [
            _error(
                "too_many_frames",
                f"at most {state.settings.max_frames_per_message} frames per message",
            )
        ]
    try:
        frames = [parse_frame(f) for f in frames_raw]
    except ValueError as exc:
        return [_error("bad_frame", str(exc))]
    session.touch()

    async with session.lock:
        if session.closed:
            return []

        def run() -> Output:
            out = Output()
            for f in frames:
                t0 = time.perf_counter()
                step = session.pipeline.push(f)
                if step.statuses:  # this frame completed a window: a scoring step
                    session.step_ms.append((time.perf_counter() - t0) * 1000.0)
                out.extend(step)
            return out

        out = await asyncio.to_thread(run)
        messages = await persist(state, session, out)
    replies: list[dict[str, Any]] = []
    for st in out.statuses:
        open_id = session.open_event if st.state == "fall" else None
        replies.append(
            {
                "type": "status",
                "v": PROTOCOL,
                "t_ms": st.t_ms,
                "p": round(st.p, 4),
                "smoothed": round(st.smoothed, 4),
                "state": st.state,
                "spread": round(st.spread, 4),
                "event_id": open_id,
                "dropped": session.dropped_messages,
            }
        )
    return replies + messages
