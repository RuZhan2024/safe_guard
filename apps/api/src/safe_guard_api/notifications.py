"""Caregiver notifications through an outbox (task M4-10).

Detecting a fall writes one outbox row per enabled caregiver in the same transaction as the
event. A background worker delivers due rows with retries and backoff. Scoring never waits
for delivery, so a slow or failing Telegram cannot slow down or break monitoring.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import timedelta
from typing import Protocol

import httpx
from sqlalchemy import select

from safe_guard_api.db import Database, utcnow
from safe_guard_api.models import Caregiver, DeliveryStatus, Event, Notification

log = logging.getLogger(__name__)


class Notifier(Protocol):
    async def send(self, chat_id: str, text: str) -> None: ...


class NotificationError(Exception):
    pass


class TelegramNotifier:
    def __init__(self, token: str, base_url: str, timeout_s: float) -> None:
        self._url = f"{base_url.rstrip('/')}/bot{token}/sendMessage"
        self._timeout = timeout_s

    async def send(self, chat_id: str, text: str) -> None:
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                r = await client.post(self._url, json={"chat_id": chat_id, "text": text})
        except httpx.HTTPError as exc:
            raise NotificationError(f"Telegram request failed: {type(exc).__name__}") from exc
        if r.status_code != 200:
            raise NotificationError(f"Telegram answered {r.status_code}: {r.text[:200]}")


def event_text(event: Event) -> str:
    when = event.started_at.strftime("%Y-%m-%d %H:%M:%S UTC")
    return (
        f"Safe Guard: possible fall detected at {when} (event #{event.id}). "
        "Please check on them and review the event in the app."
    )


def backoff(attempts: int) -> timedelta:
    return timedelta(seconds=min(5 * 2 ** (attempts - 1), 600))


class OutboxWorker:
    def __init__(
        self,
        db: Database,
        notifier: Notifier | None,
        *,
        poll_s: float,
        timeout_s: float,
        max_attempts: int,
    ) -> None:
        self.db = db
        self.notifier = notifier
        self.poll_s = poll_s
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self.wake = asyncio.Event()

    async def run(self) -> None:
        while True:
            try:
                await self.deliver_due()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("notification worker iteration failed")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.wake.wait(), timeout=self.poll_s)
            self.wake.clear()

    def _due(self) -> list[tuple[int, str, str]]:
        with self.db.session() as s:
            rows = s.execute(
                select(Notification, Caregiver, Event)
                .join(Caregiver, Notification.caregiver_id == Caregiver.id)
                .join(Event, Notification.event_id == Event.id)
                .where(Notification.status == DeliveryStatus.pending)
                .where(Notification.next_attempt_at <= utcnow())
                .order_by(Notification.id)
                .limit(20)
            ).all()
            return [(n.id, c.telegram_chat_id, event_text(e)) for n, c, e in rows]

    def _record(self, notification_id: int, error: str | None) -> None:
        with self.db.session() as s:
            n = s.get(Notification, notification_id)
            if n is None:
                return
            n.attempts += 1
            if error is None:
                n.status = DeliveryStatus.sent
                n.sent_at = utcnow()
                n.last_error = None
            else:
                n.last_error = error
                if n.attempts >= self.max_attempts:
                    n.status = DeliveryStatus.failed
                else:
                    n.next_attempt_at = utcnow() + backoff(n.attempts)

    async def deliver_due(self) -> int:
        """Try every due notification once; returns how many were attempted."""
        if self.notifier is None:
            return 0
        due = await asyncio.to_thread(self._due)
        for notification_id, chat_id, text in due:
            error: str | None = None
            try:
                await asyncio.wait_for(self.notifier.send(chat_id, text), timeout=self.timeout_s)
            except TimeoutError:
                error = "timed out"
            except Exception as exc:
                error = str(exc) or type(exc).__name__
            if error:
                log.warning("notification %s failed: %s", notification_id, error)
            await asyncio.to_thread(self._record, notification_id, error)
        return len(due)
