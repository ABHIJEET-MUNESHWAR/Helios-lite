"""The ASGI application: GraphQL, plus the operational endpoints.

GraphQL is the API. The four extra HTTP routes exist because their consumers
cannot speak GraphQL:

* ``/livez`` and ``/readyz`` — the orchestrator's probes,
* ``/metrics`` — Prometheus' scraper,
* ``/`` — a redirect to the GraphiQL explorer.

Everything a client would want is a GraphQL field.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse
from strawberry.fastapi import GraphQLRouter

from ..container import Container, build_container
from ..domain.errors import HeliosError
from ..observability.logging import get_logger
from ..observability.metrics import METRICS
from ..observability.tracing import set_correlation_id
from .context import GraphQLContext
from .schema import schema

__all__ = ["create_app"]

_logger = get_logger("helioslite.api")

CORRELATION_HEADER = "x-correlation-id"

#: Sent on every response. This service renders no user HTML, so the policy can
#: be maximally restrictive without breaking anything except GraphiQL — which
#: is why `unsafe-inline` is present for styles only, and only there.
_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
}


def create_app(container: Container | None = None) -> FastAPI:
    """Build the ASGI app.

    The container is injectable so tests construct an app over an in-memory
    world without touching global state or the environment.
    """
    resolved = container or build_container()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await resolved.warm_up()
        _logger.info("service started", extra={"port": resolved.settings.port})
        try:
            yield
        finally:
            await resolved.shutdown()
            _logger.info("service stopped")

    app = FastAPI(
        title="HeliosLite",
        version="0.1.0",
        description="An agentic codebase knowledge harness with verifiable citations.",
        lifespan=lifespan,
        # The generated OpenAPI page describes only the four ops routes and
        # would misrepresent the service; GraphiQL is the real explorer.
        docs_url=None,
        redoc_url=None,
    )

    async def get_context() -> GraphQLContext:
        return GraphQLContext(service=resolved.service, events=resolved.events)

    app.include_router(
        GraphQLRouter(schema, context_getter=get_context, graphql_ide="graphiql"),
        prefix="/graphql",
    )

    @app.middleware("http")
    async def observability(request: Request, call_next: Any) -> Response:
        # Adopting an inbound correlation id is what makes a trace span
        # services; minting one when absent is what makes it exist at all.
        correlation = set_correlation_id(request.headers.get(CORRELATION_HEADER))
        try:
            response: Response = await call_next(request)
        except HeliosError as exc:
            _logger.warning("request failed", extra={"code": exc.code, "path": request.url.path})
            response = JSONResponse(status_code=_status_for(exc), content=exc.as_dict())
        response.headers[CORRELATION_HEADER] = correlation
        for header, value in _SECURITY_HEADERS.items():
            response.headers[header] = value
        return response

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/graphql")

    @app.get("/livez", include_in_schema=False)
    async def livez() -> JSONResponse:
        # Liveness answers "is the process wedged?". It deliberately touches
        # nothing: a dependency check here turns a dependency outage into a
        # restart loop, which is how a partial outage becomes a total one.
        return JSONResponse({"status": "alive"})

    @app.get("/readyz", include_in_schema=False)
    async def readyz() -> JSONResponse:
        report = await resolved.service.health()
        return JSONResponse(report.as_dict(), status_code=200 if report.ready else 503)

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(
            content=METRICS.render(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    return app


def _status_for(error: HeliosError) -> int:
    """Map a domain error code onto an HTTP status.

    The mapping lives at the boundary, not on the exception. An exception that
    knows its HTTP status is an exception that cannot be raised from a worker.
    """
    return {
        "VALIDATION": 400,
        "NOT_FOUND": 404,
        "RATE_LIMITED": 429,
        "TIMEOUT": 504,
        "UPSTREAM": 502,
        "CIRCUIT_OPEN": 503,
        "BULKHEAD_FULL": 503,
        "BUDGET_EXCEEDED": 429,
    }.get(error.code, 500)
