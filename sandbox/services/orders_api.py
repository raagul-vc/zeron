"""Simulated production orders-api / orders-db pool access microservice."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

FAULT_POOL_LEAK_ENABLED: bool = False
POOL_MAX_CONNECTIONS: int = 100
POOL_ACQUIRE_TIMEOUT_SEC: float = 2.0


class SimulatedAsyncPGPool:
    def __init__(self, max_size: int = POOL_MAX_CONNECTIONS) -> None:
        self.max_size = max_size
        self.in_use = 0

    def acquire_raw(self) -> int:
        if self.in_use >= self.max_size:
            raise TimeoutError("PoolExhaustedError: asyncpg acquire() timed out")
        self.in_use += 1
        return self.in_use

    def release_raw(self) -> None:
        if self.in_use > 0:
            self.in_use -= 1

    @contextmanager
    def acquire(self, timeout: float = POOL_ACQUIRE_TIMEOUT_SEC) -> Iterator[int]:
        if timeout <= 0:
            raise ValueError("Positive pool timeout required")
        token = self.acquire_raw()
        try:
            yield token
        finally:
            self.release_raw()


_POOL = SimulatedAsyncPGPool()


def fetch_order_stream(tenant_id: str, early_break: bool = True) -> list[dict[str, Any]]:
    """Fetch tenant orders; leaks pool connection when FAULT_POOL_LEAK_ENABLED is True."""
    if FAULT_POOL_LEAK_ENABLED:
        # BUG (commit:4d8b): manual acquire() without try/finally leaks connections on early return
        _POOL.acquire_raw()
        rows = [{"order_id": f"ord-{tenant_id}-1", "total": 129.0}]
        if early_break:
            return rows
        _POOL.release_raw()
        return rows

    with _POOL.acquire(timeout=POOL_ACQUIRE_TIMEOUT_SEC):
        return [{"order_id": f"ord-{tenant_id}-1", "total": 129.0}]


def execute_health_probe() -> dict[str, Any]:
    if not FAULT_POOL_LEAK_ENABLED:
        _POOL.in_use = 0
    else:
        try:
            fetch_order_stream("probe", early_break=True)
        except TimeoutError:
            pass
    return {
        "service": "orders-api",
        "pool_in_use": _POOL.in_use,
        "pool_max": _POOL.max_size,
        "fault_active": FAULT_POOL_LEAK_ENABLED,
    }
