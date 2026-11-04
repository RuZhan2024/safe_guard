"""Monitoring sessions: one ``SessionPipeline`` per browser stream (task M4-05)."""

from __future__ import annotations

import asyncio
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

from safe_guard_api.pipeline import Predictor, SessionPipeline
from safe_guard_core.features import FeatureSpec
from safe_guard_core.policy import PolicyConfig

Source = Literal["live", "replay"]


class TooManySessionsError(Exception):
    pass


@dataclass
class MonitorSession:
    id: str
    user_id: int
    source: Source
    pipeline: SessionPipeline
    created: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    #: pipeline event key -> database event id
    event_ids: dict[int, int] = field(default_factory=dict[int, int])
    open_event: int | None = None
    #: increases with every WebSocket connection; an older connection stops when it changes
    connection: int = 0
    dropped_messages: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    closed: bool = False
    #: Time of each scoring step (features + model + policy) in ms, for latency reporting.
    step_ms: deque[float] = field(default_factory=lambda: deque[float](maxlen=20_000))

    def touch(self) -> None:
        self.last_seen = time.monotonic()


class SessionRegistry:
    def __init__(
        self,
        predict: Predictor,
        spec: FeatureSpec,
        policy: PolicyConfig,
        *,
        max_sessions: int,
        idle_timeout_s: float,
        pre_s: float,
        post_s: float,
    ) -> None:
        self.predict = predict
        self.spec = spec
        self.policy = policy
        self.max_sessions = max_sessions
        self.idle_timeout_s = idle_timeout_s
        self.pre_s = pre_s
        self.post_s = post_s
        self._sessions: dict[str, MonitorSession] = {}

    def __len__(self) -> int:
        return len(self._sessions)

    def create(self, user_id: int, source: Source, aspect: float) -> MonitorSession:
        if len(self._sessions) >= self.max_sessions:
            raise TooManySessionsError
        pipeline = SessionPipeline(
            self.predict, self.spec, self.policy, aspect, pre_s=self.pre_s, post_s=self.post_s
        )
        session = MonitorSession(secrets.token_urlsafe(16), user_id, source, pipeline)
        self._sessions[session.id] = session
        return session

    def get(self, session_id: str, user_id: int) -> MonitorSession | None:
        s = self._sessions.get(session_id)
        return s if s is not None and s.user_id == user_id and not s.closed else None

    def remove(self, session_id: str) -> MonitorSession | None:
        s = self._sessions.pop(session_id, None)
        if s is not None:
            s.closed = True
        return s

    def idle(self) -> list[MonitorSession]:
        now = time.monotonic()
        return [s for s in self._sessions.values() if now - s.last_seen > self.idle_timeout_s]

    def all(self) -> list[MonitorSession]:
        return list(self._sessions.values())
