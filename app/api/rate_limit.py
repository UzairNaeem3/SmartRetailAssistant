from fastapi import HTTPException, Request, status

from app.api.deps import RedisDep, SettingsDep
from app.config import Settings
from app.memory.redis_cache import RedisCache


async def rate_limit(
    request: Request,
    redis: RedisCache = RedisDep,
    settings: Settings = SettingsDep,
) -> None:
    """Fixed-window per-IP limiter. Cheap and good enough; swap to token-bucket if needed."""

    if settings.rate_limit_per_minute <= 0:
        return
    ip = request.client.host if request.client else "unknown"
    key = f"sra:rl:{ip}"
    n = await redis.incr_window(key, window_s=60)
    if n > settings.rate_limit_per_minute:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="rate limit exceeded",
        )
