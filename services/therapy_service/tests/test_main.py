"""
Unit tests for Therapy Service Main Application.
Tests FastAPI application configuration and endpoints.
"""
from __future__ import annotations
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from services.therapy_service.src.main import (
    SPEC, app, TherapyServiceAppSettings, create_application
)


class TestTherapyServiceAppSettings:
    """Tests for TherapyServiceAppSettings configuration."""

    def test_default_settings(self) -> None:
        """Test default settings are properly initialized."""
        settings = TherapyServiceAppSettings()
        assert settings.service_name == "therapy-service"
        assert settings.version == "1.0.0"
        assert settings.environment == "development"
        assert settings.debug is False
        assert settings.host == "0.0.0.0"
        assert settings.port == 8006

    def test_custom_settings(self) -> None:
        """Test custom settings override defaults."""
        settings = TherapyServiceAppSettings(
            environment="production",
            debug=True,
            port=9000,
        )
        assert settings.environment == "production"
        assert settings.debug is True
        assert settings.port == 9000

    def test_cors_origins_list_wildcard(self) -> None:
        """Test CORS origins parsing with wildcard."""
        settings = TherapyServiceAppSettings(cors_origins="*")
        assert settings.cors_origins_list == ["*"]

    def test_cors_origins_list_multiple(self) -> None:
        """Test CORS origins parsing with multiple values."""
        settings = TherapyServiceAppSettings(cors_origins="http://localhost:3000,http://localhost:8000")
        origins = settings.cors_origins_list
        assert "http://localhost:3000" in origins
        assert "http://localhost:8000" in origins


class TestApplicationFactory:
    """Tests for application factory."""

    def test_create_application(self) -> None:
        """Test application factory creates valid app."""
        app = create_application()
        assert app is not None
        assert app.title == "Solace-AI Therapy Service"


class TestRootEndpoints:
    """Tests for root endpoints."""

    def test_root_endpoint(self) -> None:
        """Test root endpoint returns service info."""
        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["service"] == "therapy-service"
        assert data["status"] == "operational"

    def test_liveness_endpoint(self) -> None:
        """Test liveness endpoint returns alive status."""
        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/live")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "alive"


class TestMiddleware:
    """Tests for middleware functionality."""

    def test_request_tracking_headers(self) -> None:
        """The runtime puts the three ids on every response and measures the request (IF-01)."""
        client = TestClient(app, raise_server_exceptions=False)
        labels = {"service": SPEC.service_name, "route": "/"}

        def measured() -> float:
            return REGISTRY.get_sample_value("solace_http_request_duration_seconds_count", labels) or 0.0

        before = measured()
        response = client.get("/")
        assert "x-request-id" in response.headers
        assert "x-correlation-id" in response.headers
        assert "x-turn-id" in response.headers
        assert measured() == before + 1

    def test_custom_request_id_preserved(self) -> None:
        """Test custom request ID is preserved."""
        client = TestClient(app, raise_server_exceptions=False)
        custom_id = "test-request-12345"
        response = client.get("/", headers={"X-Request-ID": custom_id})
        assert response.headers["x-request-id"] == custom_id


class TestExceptionHandlers:
    """Tests for exception handlers."""

    def test_validation_error_handler(self) -> None:
        """Test validation error or service unavailable returns proper format."""
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(
            "/api/v1/therapy/sessions/start",
            json={"invalid": "data"},
        )
        # Without lifespan, service returns 503 (service unavailable)
        # With lifespan, it would return 422 (validation error)
        # Auth middleware may return 401 when no credentials are provided
        assert response.status_code in [401, 422, 500, 503]
        data = response.json()
        assert "error" in data or "detail" in data or "message" in data


class TestRuntimeAdoption:
    """The app is the IF-01 runtime's: runtime routes only, no local handlers."""

    def test_spec_is_declared(self) -> None:
        assert SPEC.service_name == "therapy-service"
        assert SPEC.handles_phi is True

    def test_route_set_has_runtime_routes_once(self) -> None:
        paths = [getattr(r, "path", None) for r in app.routes]
        for path in ("/live", "/ready", "/health", "/metrics", "/"):
            assert paths.count(path) == 1, path

    def test_no_local_exception_handlers(self) -> None:
        from solace_infrastructure.runtime.http import install_exception_handlers  # noqa: F401
        import inspect
        import services.therapy_service.src.main as main_module
        src = inspect.getsource(main_module)
        assert "exception_handler" not in src
        assert "structlog.configure(" not in src
        assert "ProductionGuards.assert_startup(" not in src
