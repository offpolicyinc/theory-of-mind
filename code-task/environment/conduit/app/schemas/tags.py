from __future__ import annotations

from app.schemas.base import BaseModel


class TagsResponse(BaseModel):
    tags: list[str]
