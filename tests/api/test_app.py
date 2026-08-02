"""The HTTP surface: ops routes, middleware, and error mapping."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from helioslite.api.app import _SECURITY_HEADERS, CORRELATION_HEADER, _status_for, create_app
from helioslite.domain.errors import (
    BudgetExceededError,
    BulkheadFullError,
    CircuitOpenError,
    HeliosError,
    NotFoundError,
    RateLimitedError,
    TimeoutError_,
    UpstreamError,
    ValidationError,
)


@pytest.fixture
def client(container):
    # The container is injectable precisely so tests get an app over an
    # in-memory world, with no environment and no global state.
    with TestClient(create_app(container)) as test_client:
        yield test_client


class TestOpsRoutes:
    def test_liveness_touches_nothing(self, client: TestClient) -> None:
        # A dependency check in liveness turns a dependency outage into a
        # restart loop, which is how a partial outage becomes a total one.
        response = client.get("/livez")
        assert response.status_code == 200
        assert response.json()["status"] == "alive"

    def test_readiness_reports_the_index(self, client: TestClient) -> None:
        response = client.get("/readyz")
        assert response.status_code == 200
        assert response.json()["indexed_chunks"] > 0

    def test_readiness_is_503_when_the_index_is_not_warm(self, container, monkeypatch) -> None:
        # Readiness is how a rollout knows not to send traffic yet. Reporting
        # 200 with an empty index serves confidently wrong answers to the first
        # users of every deploy.
        from helioslite.app.dto import HealthReport
        from helioslite.app.service import KnowledgeService

        async def not_ready(_self) -> HealthReport:
            return HealthReport(healthy=True, ready=False, indexed_chunks=0, indexed_documents=0, model="scripted")

        # Patched on the class: KnowledgeService uses ``slots=True``, so its
        # instances have no per-object attribute to shadow.
        monkeypatch.setattr(KnowledgeService, "health", not_ready)
        with TestClient(create_app(container)) as cold:
            response = cold.get("/readyz")
        assert response.status_code == 503

    def test_liveness_stays_200_while_not_ready(self, container, monkeypatch) -> None:
        # Liveness and readiness answer different questions. Restarting a
        # healthy process because its index is still warming turns a rollout
        # into an outage.
        from helioslite.app.dto import HealthReport
        from helioslite.app.service import KnowledgeService

        async def not_ready(_self) -> HealthReport:
            return HealthReport(healthy=True, ready=False, indexed_chunks=0, indexed_documents=0, model="scripted")

        # Patched on the class: KnowledgeService uses ``slots=True``, so its
        # instances have no per-object attribute to shadow.
        monkeypatch.setattr(KnowledgeService, "health", not_ready)
        with TestClient(create_app(container)) as cold:
            assert cold.get("/livez").status_code == 200

    def test_metrics_are_exposed_in_prometheus_format(self, client: TestClient) -> None:
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "helioslite_queries_total" in response.text

    def test_metrics_use_the_prometheus_content_type(self, client: TestClient) -> None:
        # The wrong content type makes Prometheus drop the scrape silently.
        assert "text/plain" in client.get("/metrics").headers["content-type"]

    def test_the_root_redirects_to_graphql(self, client: TestClient) -> None:
        response = client.get("/", follow_redirects=False)
        assert response.status_code in (302, 307)
        assert response.headers["location"] == "/graphql"

    def test_the_openapi_docs_are_disabled(self, client: TestClient) -> None:
        # The generated page would describe only the ops routes and
        # misrepresent a GraphQL service.
        assert client.get("/docs").status_code == 404


class TestMiddleware:
    def test_an_inbound_correlation_id_is_adopted(self, client: TestClient) -> None:
        # Adopting the caller's id is what makes a trace span services.
        response = client.get("/livez", headers={CORRELATION_HEADER: "req-123"})
        assert response.headers[CORRELATION_HEADER] == "req-123"

    def test_a_correlation_id_is_minted_when_absent(self, client: TestClient) -> None:
        # Minting one when absent is what makes the trace exist at all.
        assert client.get("/livez").headers[CORRELATION_HEADER]

    def test_correlation_ids_differ_between_requests(self, client: TestClient) -> None:
        first = client.get("/livez").headers[CORRELATION_HEADER]
        second = client.get("/livez").headers[CORRELATION_HEADER]
        assert first != second

    @pytest.mark.parametrize("header", sorted(_SECURITY_HEADERS))
    def test_security_headers_are_always_present(self, client: TestClient, header: str) -> None:
        assert client.get("/livez").headers[header] == _SECURITY_HEADERS[header]


class TestErrorMapping:
    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            (ValidationError("bad"), 400),
            (NotFoundError("gone"), 404),
            (RateLimitedError("slow down"), 429),
            (BudgetExceededError("too many steps"), 429),
            (TimeoutError_("slow"), 504),
            (UpstreamError("provider down"), 502),
            (CircuitOpenError("open"), 503),
            (BulkheadFullError("saturated"), 503),
        ],
    )
    def test_domain_errors_map_to_the_right_status(self, error: HeliosError, expected: int) -> None:
        # The mapping lives at the boundary, not on the exception: an exception
        # that knows its HTTP status cannot be raised from a worker.
        assert _status_for(error) == expected

    def test_an_unmapped_error_is_a_500(self) -> None:
        # Defaulting to 500 is the honest answer for a failure the boundary
        # does not recognise; defaulting to 400 would blame the caller.
        class Weird(HeliosError):
            code = "WEIRD"

        assert _status_for(Weird("?")) == 500
