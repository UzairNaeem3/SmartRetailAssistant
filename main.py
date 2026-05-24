"""FastAPI entrypoint.

Run locally with:
    uv run uvicorn main:app --reload

Lifespan responsibilities:
  * configure logging
  * open the psycopg AsyncConnectionPool and Redis client
  * ensure Postgres schema + seed data (when REPO_BACKEND=postgres)
  * construct repositories, LLM client, LangGraph + checkpointer
  * register CORS, request-context middleware, and all routers
  * teardown in reverse order
"""

from __future__ import annotations

import logging as _stdlib_logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from psycopg_pool import AsyncConnectionPool

from app.agent.checkpointer import build_checkpointer
from app.agent.graph import build_graph
from app.agent.nodes import GraphDeps
from app.api.middleware import RequestContextMiddleware
from app.api.routes import catalog, chat, health, sessions
from app.config import get_settings
from app.llm.client import LLMClient
from app.logging import configure_logging, get_logger
from app.memory.redis_cache import RedisCache
from app.repositories.json_file import (
    InMemoryReturnRepository,
    JsonOrderRepository,
    JsonProductRepository,
)
from app.repositories.postgres import (
    PostgresOrderRepository,
    PostgresProductRepository,
    PostgresReturnRepository,
    ensure_schema,
    seed_if_empty,
)


def _strip_psycopg_driver(url: str) -> str:
    # SQLAlchemy-style "+asyncpg" / "+psycopg" suffixes confuse psycopg.
    return url.replace("postgresql+asyncpg://", "postgresql://").replace(
        "postgresql+psycopg://", "postgresql://"
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    log = get_logger("lifespan")

    # Quiet noisy libs at INFO.
    _stdlib_logging.getLogger("openai").setLevel(_stdlib_logging.WARNING)
    _stdlib_logging.getLogger("httpx").setLevel(_stdlib_logging.WARNING)

    # ---- Redis ----
    redis = RedisCache(settings.redis_url)
    await redis.ping()
    app.state.redis = redis
    log.info("redis_ready", url=settings.redis_url)

    # ---- Postgres pool (always — checkpointer needs it; repos may or may not) ----
    pool = AsyncConnectionPool(
        conninfo=_strip_psycopg_driver(settings.database_url),
        max_size=10,
        min_size=1,
        open=False,
        kwargs={"autocommit": True},
    )
    await pool.open()
    await pool.wait()
    app.state.pg_pool = pool
    log.info("pg_pool_ready", url=settings.database_url)

    # ---- Repositories ----
    if settings.repo_backend == "postgres":
        await ensure_schema(pool)
        if settings.seed_on_boot:
            await seed_if_empty(pool, settings.seeds_dir)
        products = PostgresProductRepository(pool, openai_api_key=settings.openai_api_key, embedding_model=settings.openai_embedding_model)
        orders = PostgresOrderRepository(pool)
        returns = PostgresReturnRepository(pool)
        log.info("repos_ready", backend="postgres")
    else:
        products = JsonProductRepository(f"{settings.seeds_dir}/products.json", openai_api_key=settings.openai_api_key, embedding_model=settings.openai_embedding_model)
        orders = JsonOrderRepository(f"{settings.seeds_dir}/orders.json")
        returns = InMemoryReturnRepository()
        log.info("repos_ready", backend="json_file")

    app.state.products = products
    app.state.orders = orders
    app.state.returns = returns

    # ---- LLM ----
    llm = LLMClient(api_key=settings.openai_api_key, timeout_s=settings.openai_request_timeout_s)
    app.state.llm = llm

    # ---- Graph (Postgres checkpointer is always Postgres-backed) ----
    checkpointer = await build_checkpointer(pool)
    deps = GraphDeps(
        llm=llm, products=products, orders=orders, returns=returns, settings=settings
    )
    graph = build_graph(deps, checkpointer)
    app.state.graph = graph
    log.info("graph_compiled")

    try:
        yield
    finally:
        log.info("shutting_down")
        try:
            await llm.close()
        except Exception:
            pass
        try:
            await pool.close()
        except Exception:
            pass
        try:
            await redis.close()
        except Exception:
            pass


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Smart Retail Assistant",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(RequestContextMiddleware)
    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["x-request-id"],
    )

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(sessions.router)
    if settings.debug_endpoints:
        app.include_router(catalog.router)

    return app


app = create_app()
