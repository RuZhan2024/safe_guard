"""FastAPI dependencies: shared state and the logged-in user."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request, status
from starlette.requests import HTTPConnection

from safe_guard_api.models import User
from safe_guard_api.state import AppState


def get_state(conn: HTTPConnection) -> AppState:
    state: AppState = conn.app.state.sg
    return state


State = Annotated[AppState, Depends(get_state)]


def user_from_cookie(state: AppState, value: str | None) -> User | None:
    if not value:
        return None
    token = state.signer.loads(value)
    if token is None:
        return None
    with state.db.session() as s:
        user = s.get(User, token.user_id)
        if user is None or user.session_epoch != token.epoch:
            return None
        return user


def current_user(request: Request, state: State) -> User:
    user = user_from_cookie(state, request.cookies.get(state.settings.cookie_name))
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "not logged in")
    return user


CurrentUser = Annotated[User, Depends(current_user)]
