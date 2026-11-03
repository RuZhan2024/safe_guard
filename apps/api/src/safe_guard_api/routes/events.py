from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status
from sqlalchemy import func, select

from safe_guard_api.db import utcnow
from safe_guard_api.deps import CurrentUser, State
from safe_guard_api.models import Event, EventClip, ReviewStatus
from safe_guard_api.pipeline import decode_clip
from safe_guard_api.schemas import EventOut, EventPage, EventReview, Skeleton, SkeletonFrame
from safe_guard_core.skeleton import CONNECTIONS

router = APIRouter(prefix="/api/events", tags=["events"])


@router.get("")
def list_events(
    _user: CurrentUser,
    state: State,
    review_status: Annotated[ReviewStatus | None, Query()] = None,
    since: Annotated[datetime | None, Query()] = None,
    until: Annotated[datetime | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> EventPage:
    q = select(Event)
    if review_status is not None:
        q = q.where(Event.review_status == review_status)
    if since is not None:
        q = q.where(Event.started_at >= since)
    if until is not None:
        q = q.where(Event.started_at < until)
    with state.db.session() as s:
        total = s.scalar(select(func.count()).select_from(q.subquery())) or 0
        rows = s.scalars(
            q.order_by(Event.started_at.desc(), Event.id.desc()).limit(limit).offset(offset)
        )
        return EventPage(items=[EventOut.model_validate(r) for r in rows], total=total)


def _get(state: State, event_id: int) -> EventOut:
    with state.db.session() as s:
        ev = s.get(Event, event_id)
        if ev is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "event not found")
        return EventOut.model_validate(ev)


@router.get("/{event_id}")
def get_event(event_id: int, _user: CurrentUser, state: State) -> EventOut:
    return _get(state, event_id)


@router.get("/{event_id}/skeleton")
def get_skeleton(event_id: int, _user: CurrentUser, state: State) -> Skeleton:
    with state.db.session() as s:
        ev = s.get(Event, event_id)
        clip = s.get(EventClip, event_id)
        if ev is None or clip is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "no skeleton clip for this event")
        frames = [SkeletonFrame.model_validate(f) for f in decode_clip(clip.data)]
        return Skeleton(
            event_id=event_id,
            complete=clip.complete,
            stream_start_s=ev.stream_start_s,
            connections=[(a, b) for a, b in CONNECTIONS],
            frames=frames,
        )


@router.patch("/{event_id}")
def review_event(event_id: int, body: EventReview, _user: CurrentUser, state: State) -> EventOut:
    with state.db.session() as s:
        ev = s.get(Event, event_id)
        if ev is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "event not found")
        ev.review_status = body.review_status
        ev.review_note = body.review_note
        ev.reviewed_at = None if body.review_status == ReviewStatus.unreviewed else utcnow()
        s.flush()
        return EventOut.model_validate(ev)
