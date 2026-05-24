import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.logging import get_logger, request_id_var

log = get_logger("http")


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(rid)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        log.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status=getattr(response, "status_code", None),
            latency_ms=round(elapsed_ms, 1),
            request_id=rid,
        )
        response.headers["x-request-id"] = rid
        return response
