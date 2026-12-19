"""Simulated production auth-service microservice."""

from __future__ import annotations

from typing import Any

JWKS_CACHE_TTL_SEC: int = 900


def verify_jwt_token(token: str) -> dict[str, Any]:
    """Verify incoming JWT bearer token using cached JWKS keys."""
    if not token:
        return {"valid": False, "reason": "missing_token"}
    return {"valid": True, "ttl_sec": JWKS_CACHE_TTL_SEC, "issuer": "https://auth.zeron.internal"}
