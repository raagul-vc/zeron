"""Simulated production payment-worker microservice."""

from __future__ import annotations

from typing import Any

FAULT_RETRY_STORM_ENABLED: bool = False
MAX_RETRIES: int = 2
REQUEST_TIMEOUT_SEC: float = 2.5
CIRCUIT_BREAKER_OPEN: bool = False


def charge_card_with_retry(payload: dict[str, Any], simulate_downstream_slow: bool = False) -> dict[str, Any]:
    """Charge payment method via downstream PSP with retry and circuit breaker policy."""
    if FAULT_RETRY_STORM_ENABLED:
        # BUG (commit:2f1a): 8 synchronous retries with 15s timeout & no circuit breaker
        attempts = 0
        for _ in range(8):
            attempts += 1
            if not simulate_downstream_slow:
                return {"status": "charged", "attempts": attempts, "timeout_sec": 15.0}
        return {"status": "timeout", "attempts": attempts, "timeout_sec": 15.0}

    if CIRCUIT_BREAKER_OPEN and simulate_downstream_slow:
        return {"status": "fast_fail_circuit_open", "attempts": 0, "timeout_sec": REQUEST_TIMEOUT_SEC}

    attempts = 0
    for _ in range(MAX_RETRIES):
        attempts += 1
        if not simulate_downstream_slow:
            return {"status": "charged", "attempts": attempts, "timeout_sec": REQUEST_TIMEOUT_SEC}
    return {"status": "degraded_fast_fail", "attempts": attempts, "timeout_sec": REQUEST_TIMEOUT_SEC}


def execute_health_probe() -> dict[str, Any]:
    res = charge_card_with_retry({"amount": 4999}, simulate_downstream_slow=FAULT_RETRY_STORM_ENABLED)
    return {
        "service": "payment-worker",
        "probe_result": res,
        "circuit_breaker_open": CIRCUIT_BREAKER_OPEN,
        "fault_active": FAULT_RETRY_STORM_ENABLED,
    }
