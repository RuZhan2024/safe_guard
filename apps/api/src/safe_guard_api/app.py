"""Application factory (task M4-01)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

import safe_guard_api
from safe_guard_api.db import Database, migrate
from safe_guard_api.logging_setup import configure_logging
from safe_guard_api.notifications import Notifier, OutboxWorker, TelegramNotifier
from safe_guard_api.pipeline import Predictor
from safe_guard_api.routes import auth, events, replay, sessions, system
from safe_guard_api.routes import settings as settings_routes
from safe_guard_api.routes.sessions import finish_session
from safe_guard_api.security import CookieSigner, RateLimiter
from safe_guard_api.sessions import SessionRegistry
from safe_guard_api.settings import Settings
from safe_guard_api.state import AppState
from safe_guard_api.store import app_settings, ensure_admin
from safe_guard_api.web import mount_web
from safe_guard_core.bundle import MANIFEST, BundleManifest, ModelBundle

log = logging.getLogger("safe_guard_api")

PredictorFactory = Callable[[ModelBundle], Predictor]


def resolve_bundle(path: Path) -> Path:
    """``path`` itself if it is a bundle, else the newest bundle inside it."""
    if (path / MANIFEST).is_file():
        return path
    if path.is_dir():
        found = [p for p in path.iterdir() if (p / MANIFEST).is_file()]
        if found:
            return max(found, key=lambda p: BundleManifest.read(p).created_utc)
    raise FileNotFoundError(f"no model bundle at {path} (set SG_MODEL_BUNDLE_PATH)")


def load_bundle(
    path: Path, predictor_factory: PredictorFactory | None
) -> tuple[ModelBundle, Predictor]:
    bundle = ModelBundle.load(resolve_bundle(path))
    if predictor_factory is not None:
        return bundle, predictor_factory(bundle)
    bundle.check_golden()  # fail at startup if ONNX Runtime does not reproduce the export
    return bundle, bundle.predictor()


async def _sweep_idle(state: AppState, every_s: float) -> None:
    while True:
        await asyncio.sleep(every_s)
        for session in state.sessions.idle():
            log.info("closing idle session %s", session.id)
            try:
                await finish_session(state, session)
            except Exception:
                log.exception("closing session %s failed", session.id)


def create_app(
    settings: Settings | None = None,
    *,
    predictor_factory: PredictorFactory | None = None,
    notifier: Notifier | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    configure_logging(cfg.log_level, cfg.json_logs)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        bundle, predict = load_bundle(cfg.model_bundle_path, predictor_factory)
        await asyncio.to_thread(migrate, cfg.database_url)
        db = Database(cfg.database_url)
        password = cfg.admin_password.get_secret_value()
        if not password:
            password = "admin"
            log.warning("SG_ADMIN_PASSWORD is not set: the admin password is 'admin' (dev only)")
        ensure_admin(db, cfg.admin_email, password)
        app_settings(db)
        token = cfg.telegram_bot_token.get_secret_value()
        sender = notifier or (
            TelegramNotifier(token, cfg.telegram_api_base, cfg.notification_timeout_s)
            if token
            else None
        )
        state = AppState(
            settings=cfg,
            db=db,
            bundle=bundle,
            sessions=SessionRegistry(
                predict,
                bundle.spec,
                bundle.policy(),
                max_sessions=cfg.max_sessions,
                idle_timeout_s=cfg.session_idle_timeout_s,
                pre_s=cfg.event_pre_s,
                post_s=cfg.event_post_s,
            ),
            signer=CookieSigner(cfg.secret_key.get_secret_value()),
            login_limiter=RateLimiter(cfg.login_attempts_per_minute),
            outbox=OutboxWorker(
                db,
                sender,
                poll_s=cfg.notification_poll_s,
                timeout_s=cfg.notification_timeout_s,
                max_attempts=cfg.notification_max_attempts,
            ),
        )
        app.state.sg = state
        log.info(
            "serving %s (preset %s); notifications %s",
            state.model_version,
            state.preset,
            "on" if sender else "off (no Telegram token)",
        )
        tasks = [
            asyncio.create_task(state.outbox.run()),
            asyncio.create_task(_sweep_idle(state, min(5.0, cfg.session_idle_timeout_s / 2))),
        ]
        try:
            yield
        finally:
            for t in tasks:
                t.cancel()
            for t in tasks:
                with contextlib.suppress(asyncio.CancelledError):
                    await t
            for session in state.sessions.all():
                with contextlib.suppress(Exception):
                    await finish_session(state, session)
            db.dispose()

    app = FastAPI(
        title="Safe Guard API",
        version=safe_guard_api.__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
    )
    if cfg.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    access = logging.getLogger("safe_guard_api.access")

    @app.middleware("http")
    async def _access_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:  # pyright: ignore[reportUnusedFunction]
        t0 = time.perf_counter()
        response = await call_next(request)
        path = request.url.path
        if path.startswith("/api/") and path != "/api/health":
            access.info(
                "%s %s %d %.1f ms",
                request.method,
                path,
                response.status_code,
                (time.perf_counter() - t0) * 1000.0,
            )
        return response

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:  # pyright: ignore[reportUnusedFunction]
        log.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse({"detail": "internal error"}, status_code=500)

    for module in (system, auth, sessions, events, settings_routes, replay):
        app.include_router(module.router)
    if cfg.web_dist is not None:
        mount_web(app, cfg.web_dist)  # last: its catch-all must not shadow the API
    return app
