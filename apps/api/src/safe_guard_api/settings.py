"""Configuration from ``SG_*`` environment variables (and a ``.env`` file)."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

INSECURE = {"", "change-me"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SG_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    env: Literal["development", "production", "test"] = "development"
    log_level: str = "INFO"
    log_json: bool | None = Field(default=None, description="JSON logs; default: production only")

    database_url: str = "sqlite:///./data/safeguard.sqlite3"
    model_bundle_path: Path = Path("models")
    #: Built web app (apps/web/dist) to serve at / from the same origin; unset in development.
    web_dist: Path | None = None
    #: Recorded test clips offered on the Monitor page (served to logged-in users only).
    replay_clips_dir: Path = Path("data/replay_clips")
    replay_clips_config: Path = Path("configs/datasets/replay.yaml")

    cors_origins: list[str] = Field(default_factory=list[str])
    secret_key: SecretStr = SecretStr("")
    admin_email: str = "admin@example.com"
    admin_password: SecretStr = SecretStr("")
    cookie_name: str = "sg_session"
    secure_cookies: bool | None = Field(
        default=None, description="Secure cookie flag; default: on in production"
    )
    session_max_age_s: int = Field(default=7 * 24 * 3600, gt=0)
    login_attempts_per_minute: int = Field(default=5, gt=0)

    session_idle_timeout_s: float = Field(default=60.0, gt=0)
    max_sessions: int = Field(default=16, gt=0)
    max_frames_per_message: int = Field(default=120, gt=0)
    queue_messages: int = Field(default=64, gt=0)
    event_pre_s: float = Field(default=5.0, ge=0)
    event_post_s: float = Field(default=10.0, ge=0)

    telegram_bot_token: SecretStr = SecretStr("")
    telegram_api_base: str = "https://api.telegram.org"
    notification_poll_s: float = Field(default=2.0, gt=0)
    notification_timeout_s: float = Field(default=5.0, gt=0)
    notification_max_attempts: int = Field(default=5, gt=0)

    @field_validator("database_url")
    @classmethod
    def _driver(cls, v: str) -> str:
        # Hosting providers hand out postgres:// URLs; SQLAlchemy needs the driver named.
        for prefix in ("postgres://", "postgresql://"):
            if v.startswith(prefix):
                return "postgresql+psycopg://" + v[len(prefix) :]
        return v

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split(cls, v: object) -> object:
        if isinstance(v, str):
            return [s.strip() for s in v.split(",") if s.strip()]
        return v

    @model_validator(mode="after")
    def _secrets(self) -> Settings:
        if self.env == "production":
            if self.secret_key.get_secret_value() in INSECURE:
                raise ValueError("SG_SECRET_KEY must be set in production")
            if self.admin_password.get_secret_value() in INSECURE:
                raise ValueError("SG_ADMIN_PASSWORD must be set in production")
        elif self.secret_key.get_secret_value() in INSECURE:
            # Development: a random key per process (sessions end on restart).
            object.__setattr__(self, "secret_key", SecretStr(secrets.token_urlsafe(48)))
        return self

    @property
    def json_logs(self) -> bool:
        return self.log_json if self.log_json is not None else self.env == "production"

    @property
    def cookie_secure(self) -> bool:
        return self.secure_cookies if self.secure_cookies is not None else self.env == "production"
