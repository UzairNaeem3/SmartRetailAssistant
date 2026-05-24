from fastapi import APIRouter, Request

router = APIRouter(tags=["health"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request) -> dict[str, object]:
    checks: dict[str, object] = {}
    ok = True

    redis = getattr(request.app.state, "redis", None)
    if redis is not None:
        try:
            await redis.ping()
            checks["redis"] = "ok"
        except Exception as e:
            checks["redis"] = f"error: {e}"
            ok = False
    else:
        checks["redis"] = "missing"
        ok = False

    pool = getattr(request.app.state, "pg_pool", None)
    if pool is not None:
        try:
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute("SELECT 1")
                await cur.fetchone()
            checks["postgres"] = "ok"
        except Exception as e:
            checks["postgres"] = f"error: {e}"
            ok = False
    else:
        checks["postgres"] = "missing"
        ok = False

    graph = getattr(request.app.state, "graph", None)
    checks["graph"] = "ok" if graph is not None else "missing"
    if graph is None:
        ok = False

    return {"status": "ok" if ok else "degraded", "checks": checks}
