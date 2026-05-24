"""Async Postgres checkpointer construction.

Built on top of a shared psycopg AsyncConnectionPool so the FastAPI lifespan
owns connection management. setup() creates the LangGraph checkpoint tables
the first time it runs and is idempotent on later boots.
"""

from __future__ import annotations

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool


async def build_checkpointer(pool: AsyncConnectionPool) -> AsyncPostgresSaver:
    saver = AsyncPostgresSaver(conn=pool)
    await saver.setup()
    return saver
