from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, status
from sqlalchemy import select

from safe_guard_api.deps import CurrentUser, State
from safe_guard_api.models import AppSettings, Caregiver
from safe_guard_api.schemas import (
    CaregiverIn,
    CaregiverOut,
    CaregiverPatch,
    SettingsIn,
    SettingsOut,
    TestResult,
)
from safe_guard_api.store import app_settings

router = APIRouter(prefix="/api", tags=["settings"])


def _settings_out(state: State, enabled: bool) -> SettingsOut:
    return SettingsOut(
        notifications_enabled=enabled,
        telegram_configured=state.outbox.notifier is not None,
        preset=state.preset,
    )


@router.get("/settings")
def get_settings(_user: CurrentUser, state: State) -> SettingsOut:
    return _settings_out(state, app_settings(state.db).notifications_enabled)


@router.put("/settings")
def put_settings(body: SettingsIn, _user: CurrentUser, state: State) -> SettingsOut:
    app_settings(state.db)
    with state.db.session() as s:
        row = s.get(AppSettings, 1)
        assert row is not None
        row.notifications_enabled = body.notifications_enabled
    return _settings_out(state, body.notifications_enabled)


@router.get("/caregivers")
def list_caregivers(_user: CurrentUser, state: State) -> list[CaregiverOut]:
    with state.db.session() as s:
        return [
            CaregiverOut.model_validate(c)
            for c in s.scalars(select(Caregiver).order_by(Caregiver.id))
        ]


@router.post("/caregivers", status_code=status.HTTP_201_CREATED)
def add_caregiver(body: CaregiverIn, _user: CurrentUser, state: State) -> CaregiverOut:
    with state.db.session() as s:
        cg = Caregiver(**body.model_dump())
        s.add(cg)
        s.flush()
        return CaregiverOut.model_validate(cg)


@router.patch("/caregivers/{caregiver_id}")
def update_caregiver(
    caregiver_id: int, body: CaregiverPatch, _user: CurrentUser, state: State
) -> CaregiverOut:
    with state.db.session() as s:
        cg = s.get(Caregiver, caregiver_id)
        if cg is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "caregiver not found")
        for key, value in body.model_dump(exclude_unset=True).items():
            if value is not None:
                setattr(cg, key, value)
        s.flush()
        return CaregiverOut.model_validate(cg)


@router.delete("/caregivers/{caregiver_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_caregiver(caregiver_id: int, _user: CurrentUser, state: State) -> None:
    with state.db.session() as s:
        cg = s.get(Caregiver, caregiver_id)
        if cg is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "caregiver not found")
        s.delete(cg)


@router.post("/notifications/test")
async def send_test_notification(_user: CurrentUser, state: State) -> list[TestResult]:
    """Send a test message to every enabled caregiver now."""
    notifier = state.outbox.notifier
    if notifier is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Telegram is not configured (SG_TELEGRAM_BOT_TOKEN)"
        )

    def enabled() -> list[tuple[int, str]]:
        with state.db.session() as s:
            return [
                (c.id, c.telegram_chat_id)
                for c in s.scalars(select(Caregiver).where(Caregiver.enabled))
            ]

    results: list[TestResult] = []
    for cid, chat in await asyncio.to_thread(enabled):
        try:
            await asyncio.wait_for(
                notifier.send(chat, "Safe Guard test message: notifications are working."),
                timeout=state.settings.notification_timeout_s,
            )
            results.append(TestResult(caregiver_id=cid, ok=True))
        except Exception as exc:
            results.append(
                TestResult(caregiver_id=cid, ok=False, error=str(exc) or type(exc).__name__)
            )
    return results
