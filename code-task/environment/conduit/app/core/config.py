from __future__ import annotations

import os
import secrets

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    DEBUG: bool = False
    API_PREFIX: str = "/api"
    JWT_SECRET_KEY: str = secrets.token_urlsafe(32)
    JWT_EXPIRE: int = 60 * 24 * 8
    DATABASE_URL: str = (
        "sqlite+aiosqlite:///./test_conduit.db"
        if os.getenv("PYTHON_ENVIRONNEMENT") == "testing"
        else "sqlite+aiosqlite:///./conduit.db"
    )
    DATABASE_RO_URL: str = DATABASE_URL

    model_config = SettingsConfigDict(
        env_file=(".env.testing" if os.getenv("PYTHON_ENVIRONNEMENT") == "testing" else ".env"),
        extra="allow",
    )


settings = Settings()
settingsReadOnly = settings
