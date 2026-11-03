"""Database operations used by the stream handler and the routes."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import select

from safe_guard_api.db import Database, utcnow
from safe_guard_api.models import AppSettings, Caregiver, Event, EventClip, Notification, User
from safe_guard_api.pipeline import EventStarted, Frame, encode_clip
from safe_guard_api.security import hash_password


def ensure_admin(db: Database, email: str, password: str) -> None:
    """Create the admin account on first start (ADR 0001)."""
    with db.session() as s:
        if s.scalar(select(User.id).limit(1)) is None:
            s.add(User(email=email.lower(), password_hash=hash_password(password)))


def app_settings(db: Database) -> AppSettings:
    with db.session() as s:
        row = s.get(AppSettings, 1)
        if row is None:
            row = AppSettings(id=1, notifications_enabled=True)
            s.add(row)
            s.flush()
        return row


def create_event(
    db: Database,
    *,
    session_id: str,
    source: str,
    started: EventStarted,
    model_version: str,
    preset: str,
    notify: bool,
) -> tuple[int, int]:
    """Store a new event and queue one notification per enabled caregiver.

    Returns ``(event id, notifications queued)``.
    """
    with db.session() as s:
        ev = Event(
            session_id=session_id,
            source=source,
            started_at=utcnow(),
            stream_start_s=started.stream_t_s,
            peak=started.smoothed,
            model_version=model_version,
            preset=preset,
        )
        s.add(ev)
        s.flush()
        queued = 0
        settings = s.get(AppSettings, 1)
        if notify and (settings is None or settings.notifications_enabled):
            for cg in s.scalars(select(Caregiver).where(Caregiver.enabled)):
                s.add(Notification(event_id=ev.id, caregiver_id=cg.id, channel="telegram"))
                queued += 1
        return ev.id, queued


def end_event(db: Database, event_id: int, peak: float) -> None:
    with db.session() as s:
        ev = s.get(Event, event_id)
        if ev is not None and ev.ended_at is None:
            ev.ended_at = datetime.now(UTC)
            ev.peak = max(ev.peak, peak)


def save_clip(db: Database, event_id: int, frames: list[Frame], complete: bool) -> None:
    with db.session() as s:
        clip = s.get(EventClip, event_id)
        data = encode_clip(frames)
        if clip is None:
            s.add(EventClip(event_id=event_id, n_frames=len(frames), data=data, complete=complete))
        else:
            clip.n_frames, clip.data, clip.complete = len(frames), data, complete
