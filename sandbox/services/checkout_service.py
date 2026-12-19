"""Simulated production checkout-service microservice."""

from __future__ import annotations

import time
from typing import Any

# Fault toggle controlled by Chaos Injector & cleared by live remediation
FAULT_N_PLUS_ONE_ENABLED: bool = False


class MockOrdersDB:
    """Simulated database client tracking query count and latency."""

    def __init__(self) -> None:
        self.query_count = 0

    def query(self, sql: str, params: tuple[Any, ...], timeout_ms: int = 150) -> list[dict[str, Any]]:
        self.query_count += 1
        if "inventory" in sql and "ANY" not in sql:
            # Slow unbatched per-SKU query
            time.sleep(0.001)
            return [{"sku": params[0], "stock": 42, "warehouse": "us-east-1"}]
        if "inventory" in sql and "ANY" in sql:
            skus = params[0] if params else []
            return [{"sku": s, "stock": 42, "warehouse": "us-east-1"} for s in skus]
        return [{"sku": f"SKU-{1000 + i}", "qty": 1} for i in range(18)]


def hydrate_cart_items(db: MockOrdersDB, cart_id: str) -> list[dict[str, Any]]:
    """Enrich cart items with live inventory from orders-db."""
    items = db.query("SELECT * FROM cart_items WHERE cart_id = %s", (cart_id,))
    if FAULT_N_PLUS_ONE_ENABLED:
        # BUG (commit:9a4f): N+1 synchronous DB query per item with no batching or timeout
        for item in items:
            inv = db.query(
                "SELECT stock, warehouse FROM inventory WHERE sku = %s",
                (item["sku"],),
            )
            item["inventory"] = inv[0] if inv else None
        return items

    skus = [item["sku"] for item in items]
    if skus:
        rows = db.query(
            "SELECT sku, stock, warehouse FROM inventory WHERE sku = ANY(%s)",
            (skus,),
            timeout_ms=150,
        )
        inv_map = {r["sku"]: r for r in rows}
        for item in items:
            item["inventory"] = inv_map.get(item["sku"])
    return items


def execute_health_probe(cart_id: str = "cart-probe-1") -> dict[str, Any]:
    db = MockOrdersDB()
    items = hydrate_cart_items(db, cart_id)
    return {
        "service": "checkout-service",
        "items_hydrated": len(items),
        "db_queries_executed": db.query_count,
        "fault_active": FAULT_N_PLUS_ONE_ENABLED,
    }
