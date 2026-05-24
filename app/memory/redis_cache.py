"""Redis used for two distinct concerns:

1. **Per-thread turn lock** — serialises concurrent requests on the same session
   so the LangGraph checkpoint cannot be raced.
2. **Rate-limit counters** — coarse fixed-window per-thread/per-IP budget.

Conversation state itself is NOT cached here — the LangGraph PostgresSaver is
the source of truth and is fast enough on a single round trip. Adding a
read-through cache in front of the checkpointer would force us to mirror its
schema; we keep the boundary clean instead.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

import redis.asyncio as aioredis


class RedisCache:
    def __init__(self, url: str):
        self._client: aioredis.Redis = aioredis.from_url(url, decode_responses=True)

    async def close(self) -> None:
        await self._client.aclose()

    async def ping(self) -> bool:
        return bool(await self._client.ping())

    @asynccontextmanager
    async def turn_lock(self, thread_id: str, ttl_ms: int) -> AsyncIterator[None]:
        """Best-effort lock. Raises RuntimeError if the session is busy."""

        key = f"sra:turnlock:{thread_id}"
        token = uuid.uuid4().hex
        acquired = await self._client.set(key, token, nx=True, px=ttl_ms)
        if not acquired:
            raise RuntimeError(f"session {thread_id} is busy")
        try:
            yield
        finally:
            # Compare-and-delete so we never release someone else's lock if ours expired.
            script = (
                "if redis.call('get', KEYS[1]) == ARGV[1] then "
                "return redis.call('del', KEYS[1]) else return 0 end"
            )
            try:
                await self._client.eval(script, 1, key, token)
            except Exception:  # pragma: no cover - best-effort cleanup
                pass

    async def incr_window(self, key: str, window_s: int) -> int:
        """Atomic INCR with EXPIRE-on-first-write. Used by rate limiter."""

        pipe = self._client.pipeline()
        pipe.incr(key)
        pipe.expire(key, window_s, nx=True)
        count, _ = await pipe.execute()
        return int(count)

    async def delete_session(self, thread_id: str) -> None:
        await self._client.delete(f"sra:turnlock:{thread_id}")
