"""FastAPI dependency providers.

All runtime singletons (graph, llm, repos, redis, settings) live on
`app.state` and are exposed through these getters so route handlers and
tests can swap them out independently.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import Depends, Request

from app.config import Settings, get_settings

if TYPE_CHECKING:
    from app.llm.client import LLMClient
    from app.memory.redis_cache import RedisCache
    from app.repositories.base import OrderRepository, ProductRepository


def settings_dep() -> Settings:
    return get_settings()


def graph_dep(request: Request) -> Any:
    return request.app.state.graph


def llm_dep(request: Request) -> "LLMClient":
    return request.app.state.llm


def redis_dep(request: Request) -> "RedisCache":
    return request.app.state.redis


def products_dep(request: Request) -> "ProductRepository":
    return request.app.state.products


def orders_dep(request: Request) -> "OrderRepository":
    return request.app.state.orders


SettingsDep = Depends(settings_dep)
GraphDep = Depends(graph_dep)
LLMDep = Depends(llm_dep)
RedisDep = Depends(redis_dep)
ProductsDep = Depends(products_dep)
OrdersDep = Depends(orders_dep)
