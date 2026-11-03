from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response, status
from sqlalchemy import select

from safe_guard_api.deps import CurrentUser, State
from safe_guard_api.models import User
from safe_guard_api.schemas import LoginIn, Me
from safe_guard_api.security import verify_password

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login")
def login(body: LoginIn, request: Request, response: Response, state: State) -> Me:
    client = request.client.host if request.client else "unknown"
    if not state.login_limiter.allow(client):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "too many login attempts")
    with state.db.session() as s:
        user = s.scalar(select(User).where(User.email == body.email.strip().lower()))
        ok = user is not None and verify_password(body.password, user.password_hash)
        if not ok or user is None:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "wrong email or password")
        cookie = state.signer.dumps(user.id, user.session_epoch, state.settings.session_max_age_s)
        email = user.email
    state.login_limiter.reset(client)
    response.set_cookie(
        state.settings.cookie_name,
        cookie,
        max_age=state.settings.session_max_age_s,
        httponly=True,
        samesite="lax",
        secure=state.settings.cookie_secure,
        path="/",
    )
    return Me(email=email)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(user: CurrentUser, response: Response, state: State) -> None:
    with state.db.session() as s:
        row = s.get(User, user.id)
        if row is not None:
            row.session_epoch += 1  # every cookie issued so far stops working
    response.delete_cookie(state.settings.cookie_name, path="/")


@router.get("/me")
def me(user: CurrentUser) -> Me:
    return Me(email=user.email)
