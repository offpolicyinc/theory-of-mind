from __future__ import annotations

from sqlalchemy import event
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.core.config import settings, settingsReadOnly

engine = create_async_engine(settings.DATABASE_URL.__str__(), pool_pre_ping=True)


@event.listens_for(engine.sync_engine, "connect")
def _enable_sqlite_fk(dbapi_connection, _connection_record) -> None:
    if "sqlite" in settings.DATABASE_URL.__str__():
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


SessionLocal = async_sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
engineReadOnly = engine
SessionLocalRo = SessionLocal
