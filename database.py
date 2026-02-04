from collections.abc import AsyncGenerator
import os
from typing import Dict, Set

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlmodel import SQLModel

from models.sql.async_presentation_generation_status import (
    AsyncPresentationGenerationTaskModel,
)
from models.sql.image_asset import ImageAsset
from models.sql.key_value import KeyValueSqlModel
from models.sql.ollama_pull_status import OllamaPullStatus
from models.sql.presentation import PresentationModel
from models.sql.slide import SlideModel
from models.sql.presentation_layout_code import PresentationLayoutCodeModel
from models.sql.template import TemplateModel
from models.sql.webhook_subscription import WebhookSubscription
from utils.db_utils import get_user_sqlite_url_and_connect_args, normalize_user_id
from pathlib import Path

USER_DB_TABLES = [
    PresentationModel.__table__,
    SlideModel.__table__,
    KeyValueSqlModel.__table__,
    ImageAsset.__table__,
    PresentationLayoutCodeModel.__table__,
    TemplateModel.__table__,
    WebhookSubscription.__table__,
    AsyncPresentationGenerationTaskModel.__table__,
]

_user_engines: Dict[str, AsyncEngine] = {}
_user_session_makers: Dict[str, async_sessionmaker] = {}
_initialized_user_ids: Set[str] = set()


def _get_or_create_user_engine(user_id: str) -> AsyncEngine:
    safe_user_id = normalize_user_id(user_id)
    engine = _user_engines.get(safe_user_id)
    if engine:
        return engine

    database_url, connect_args = get_user_sqlite_url_and_connect_args(safe_user_id)
    engine = create_async_engine(database_url, connect_args=connect_args)
    _user_engines[safe_user_id] = engine
    _user_session_makers[safe_user_id] = async_sessionmaker(
        engine, expire_on_commit=False
    )
    return engine


async def _ensure_user_db_initialized(user_id: str) -> None:
    safe_user_id = normalize_user_id(user_id)
    if safe_user_id in _initialized_user_ids:
        return

    engine = _get_or_create_user_engine(safe_user_id)
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda sync_conn: SQLModel.metadata.create_all(
                sync_conn,
                tables=USER_DB_TABLES,
            )
        )
    _initialized_user_ids.add(safe_user_id)


def _get_request_user_id(request: Request) -> str:
    header_value = request.headers.get("X-User-Id", "")
    return normalize_user_id(header_value)


async def get_async_session(
    user_id: str = Depends(_get_request_user_id),
) -> AsyncGenerator[AsyncSession, None]:
    await _ensure_user_db_initialized(user_id)
    session_maker = _user_session_makers[normalize_user_id(user_id)]
    async with session_maker() as session:
        yield session


# Container DB (Lives inside the container)
APP_DATA_DIR = Path.home() / ".presenton"
APP_DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = APP_DATA_DIR / "presenton.db"

# 2️⃣ SQLite URL（必须 3 个 /）
container_db_url = f"sqlite+aiosqlite:///{DB_PATH}"
# container_db_url = "sqlite+aiosqlite:////app/container.db"
container_db_engine: AsyncEngine = create_async_engine(
    container_db_url, connect_args={"check_same_thread": False}
)
container_db_async_session_maker = async_sessionmaker(
    container_db_engine, expire_on_commit=False
)


async def get_container_db_async_session() -> AsyncGenerator[AsyncSession, None]:
    async with container_db_async_session_maker() as session:
        yield session


# Create Database and Tables
async def create_db_and_tables():
    await _ensure_user_db_initialized("anonymous")

    async with container_db_engine.begin() as conn:
        await conn.run_sync(
            lambda sync_conn: SQLModel.metadata.create_all(
                sync_conn,
                tables=[OllamaPullStatus.__table__],
            )
        )
