"""The Alembic migrations build the same schema as the ORM, on SQLite and on Postgres."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect, text

from safe_guard_api.db import Base, migrate
from safe_guard_api.models import User  # noqa: F401  (registers the tables)

TABLES = {"users", "app_settings", "caregivers", "events", "event_clips", "notifications"}


def _check(url: str) -> None:
    migrate(url)
    migrate(url)  # idempotent
    engine = create_engine(url)
    try:
        insp = inspect(engine)
        assert set(insp.get_table_names()) >= TABLES
        for table in Base.metadata.sorted_tables:
            got = {c["name"] for c in insp.get_columns(table.name)}
            assert got == {c.name for c in table.columns}, table.name
    finally:
        engine.dispose()


def test_sqlite(tmp_path: Path) -> None:
    _check(f"sqlite:///{(tmp_path / 'm.sqlite3').as_posix()}")


@pytest.mark.skipif(not os.environ.get("SG_TEST_POSTGRES_URL"), reason="no Postgres (CI only)")
def test_postgres() -> None:
    url = os.environ["SG_TEST_POSTGRES_URL"]
    engine = create_engine(url)
    with engine.begin() as conn:  # start from an empty schema
        conn.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public"))
    engine.dispose()
    _check(url)
