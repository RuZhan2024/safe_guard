"""Objects shared by the whole app, stored on ``app.state.sg``."""

from __future__ import annotations

from dataclasses import dataclass

from safe_guard_api.db import Database
from safe_guard_api.notifications import OutboxWorker
from safe_guard_api.security import CookieSigner, RateLimiter
from safe_guard_api.sessions import SessionRegistry
from safe_guard_api.settings import Settings
from safe_guard_core.bundle import ModelBundle


@dataclass
class AppState:
    settings: Settings
    db: Database
    bundle: ModelBundle
    sessions: SessionRegistry
    signer: CookieSigner
    login_limiter: RateLimiter
    outbox: OutboxWorker

    @property
    def model_version(self) -> str:
        return f"{self.bundle.manifest.name}-{self.bundle.manifest.version}"

    @property
    def preset(self) -> str:
        return self.bundle.manifest.default_preset
