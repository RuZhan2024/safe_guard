"""Passwords, session cookies and login rate limiting (ADR 0001).

Passwords are hashed with scrypt from the standard library (memory-hard, no native
dependency). Session cookies are ``<user id>.<epoch>.<expiry>.<signature>`` signed with
HMAC-SHA256; logging out increments the user's epoch, which invalidates every cookie
issued before.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_LEN = 32


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=SCRYPT_LEN
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt, digest = stored.split("$")
        if algo != "scrypt":
            return False
        want = _unb64(digest)
        got = hashlib.scrypt(
            password.encode(), salt=_unb64(salt), n=int(n), r=int(r), p=int(p), dklen=len(want)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got, want)


@dataclass(frozen=True)
class SessionToken:
    user_id: int
    epoch: int
    expires: int


class CookieSigner:
    def __init__(self, secret: str) -> None:
        self._key = hashlib.sha256(b"sg-session:" + secret.encode()).digest()

    def _sig(self, payload: str) -> str:
        return _b64(hmac.new(self._key, payload.encode(), hashlib.sha256).digest())

    def dumps(self, user_id: int, epoch: int, max_age_s: int) -> str:
        payload = f"{user_id}.{epoch}.{int(time.time()) + max_age_s}"
        return f"{payload}.{self._sig(payload)}"

    def loads(self, value: str) -> SessionToken | None:
        try:
            user, epoch, expires, sig = value.split(".")
            payload = f"{user}.{epoch}.{expires}"
            if not hmac.compare_digest(sig, self._sig(payload)):
                return None
            token = SessionToken(int(user), int(epoch), int(expires))
        except ValueError:
            return None
        return token if token.expires > time.time() else None


class RateLimiter:
    """At most ``limit`` attempts per key within ``window_s`` (in memory, per process)."""

    def __init__(self, limit: int, window_s: float = 60.0) -> None:
        self.limit = limit
        self.window_s = window_s
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] > self.window_s:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True

    def reset(self, key: str) -> None:
        with self._lock:
            self._hits.pop(key, None)
