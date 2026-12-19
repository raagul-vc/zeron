"""Simulated production api-gateway microservice."""

from __future__ import annotations

from typing import Any

from sandbox.services import auth_service, checkout_service, orders_api, payment_worker, recommendation_worker


def route_request(endpoint: str) -> dict[str, Any]:
    """Route edge HTTP request to downstream microservices."""
    auth = auth_service.verify_jwt_token("demo-jwt-token")
    if not auth["valid"]:
        return {"status": 401, "downstream": "auth-service"}
    if endpoint == "POST /v1/checkout":
        co = checkout_service.execute_health_probe()
        pw = payment_worker.execute_health_probe()
        return {"status": 200, "checkout": co, "payment": pw}
    if endpoint == "GET /v1/recommendations":
        return {"status": 200, "recs": recommendation_worker.execute_health_probe()}
    return {"status": 200, "orders": orders_api.execute_health_probe()}
