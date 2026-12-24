"""Sandbox service registry, live fault toggles, and reversible live code remediation."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Optional

from sandbox.services import (
    api_gateway,
    auth_service,
    checkout_service,
    orders_api,
    payment_worker,
    recommendation_worker,
)

SANDBOX_DIR = Path(__file__).resolve().parent
_REPO_ROOT = SANDBOX_DIR.parents[1]


def _display_path(path: Path) -> str:
    """Repo-relative POSIX path (never leak absolute host paths into incidents / postmortems)."""
    try:
        return path.resolve().relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return path.name

SERVICE_MODULE_MAP: dict[str, dict[str, Any]] = {
    "checkout-service": {
        "module": checkout_service,
        "path": SANDBOX_DIR / "checkout_service.py",
        "target_function": "hydrate_cart_items",
        "fault_flag": "FAULT_N_PLUS_ONE_ENABLED",
    },
    "recommendation-worker": {
        "module": recommendation_worker,
        "path": SANDBOX_DIR / "recommendation_worker.py",
        "target_function": "get_or_compute_user_embedding",
        "fault_flag": "FAULT_UNBOUNDED_CACHE_ENABLED",
    },
    "orders-db": {
        "module": orders_api,
        "path": SANDBOX_DIR / "orders_api.py",
        "target_function": "fetch_order_stream",
        "fault_flag": "FAULT_POOL_LEAK_ENABLED",
    },
    "orders-api": {
        "module": orders_api,
        "path": SANDBOX_DIR / "orders_api.py",
        "target_function": "fetch_order_stream",
        "fault_flag": "FAULT_POOL_LEAK_ENABLED",
    },
    "payment-worker": {
        "module": payment_worker,
        "path": SANDBOX_DIR / "payment_worker.py",
        "target_function": "charge_card_with_retry",
        "fault_flag": "FAULT_RETRY_STORM_ENABLED",
    },
    "auth-service": {
        "module": auth_service,
        "path": SANDBOX_DIR / "auth_service.py",
        "target_function": "verify_jwt_token",
        "fault_flag": None,
    },
    "api-gateway": {
        "module": api_gateway,
        "path": SANDBOX_DIR / "api_gateway.py",
        "target_function": "route_request",
        "fault_flag": None,
    },
}

# Reversible git-style backup store of original file text
_ORIGINAL_FILE_BACKUPS: dict[Path, str] = {}
_APPLIED_REMEDIATIONS: list[dict[str, Any]] = []


def activate_sandbox_fault(scenario: str) -> dict[str, Any]:
    """Enable the corresponding buggy runtime code path in sandbox/services/."""
    if scenario == "bad_commit":
        checkout_service.FAULT_N_PLUS_ONE_ENABLED = True
        return checkout_service.execute_health_probe()
    if scenario == "memory_leak":
        recommendation_worker.FAULT_UNBOUNDED_CACHE_ENABLED = True
        return recommendation_worker.execute_health_probe()
    if scenario == "db_pool_exhaustion":
        orders_api.FAULT_POOL_LEAK_ENABLED = True
        return orders_api.execute_health_probe()
    if scenario == "latency_spike":
        payment_worker.FAULT_RETRY_STORM_ENABLED = True
        payment_worker.CIRCUIT_BREAKER_OPEN = False
        return payment_worker.execute_health_probe()
    return {}


def apply_live_remediation(scenario: str, incident_id: str) -> dict[str, Any]:
    """
    Apply a verified, reversible code/config remediation to the target sandbox module
    and reload runtime state so telemetry heals from actual code execution.
    """
    applied: dict[str, Any] = {"scenario": scenario, "incident_id": incident_id, "patched_file": None, "probe": {}}

    if scenario == "bad_commit":
        path = SANDBOX_DIR / "checkout_service.py"
        _backup_file(path)
        text = path.read_text(encoding="utf-8")
        patched = text.replace("FAULT_N_PLUS_ONE_ENABLED: bool = True", "FAULT_N_PLUS_ONE_ENABLED: bool = False")
        path.write_text(patched, encoding="utf-8")
        importlib.reload(checkout_service)
        checkout_service.FAULT_N_PLUS_ONE_ENABLED = False
        applied["patched_file"] = _display_path(path)
        applied["probe"] = checkout_service.execute_health_probe()

    elif scenario == "memory_leak":
        path = SANDBOX_DIR / "recommendation_worker.py"
        _backup_file(path)
        text = path.read_text(encoding="utf-8")
        patched = text.replace("FAULT_UNBOUNDED_CACHE_ENABLED: bool = True", "FAULT_UNBOUNDED_CACHE_ENABLED: bool = False")
        path.write_text(patched, encoding="utf-8")
        importlib.reload(recommendation_worker)
        recommendation_worker.FAULT_UNBOUNDED_CACHE_ENABLED = False
        recommendation_worker.clear_caches()
        applied["patched_file"] = _display_path(path)
        applied["probe"] = recommendation_worker.execute_health_probe()

    elif scenario == "db_pool_exhaustion":
        path = SANDBOX_DIR / "orders_api.py"
        _backup_file(path)
        text = path.read_text(encoding="utf-8")
        patched = text.replace("FAULT_POOL_LEAK_ENABLED: bool = True", "FAULT_POOL_LEAK_ENABLED: bool = False")
        path.write_text(patched, encoding="utf-8")
        importlib.reload(orders_api)
        orders_api.FAULT_POOL_LEAK_ENABLED = False
        applied["patched_file"] = _display_path(path)
        applied["probe"] = orders_api.execute_health_probe()

    elif scenario == "latency_spike":
        path = SANDBOX_DIR / "payment_worker.py"
        _backup_file(path)
        text = path.read_text(encoding="utf-8")
        patched = text.replace("FAULT_RETRY_STORM_ENABLED: bool = True", "FAULT_RETRY_STORM_ENABLED: bool = False")
        patched = patched.replace("CIRCUIT_BREAKER_OPEN: bool = False", "CIRCUIT_BREAKER_OPEN: bool = True")
        path.write_text(patched, encoding="utf-8")
        importlib.reload(payment_worker)
        payment_worker.FAULT_RETRY_STORM_ENABLED = False
        payment_worker.CIRCUIT_BREAKER_OPEN = True
        applied["patched_file"] = _display_path(path)
        applied["probe"] = payment_worker.execute_health_probe()

    _APPLIED_REMEDIATIONS.append(applied)
    return applied


def _backup_file(path: Path) -> None:
    if path not in _ORIGINAL_FILE_BACKUPS and path.exists():
        _ORIGINAL_FILE_BACKUPS[path] = path.read_text(encoding="utf-8")


def revert_all_sandbox_patches() -> int:
    """Revert all reversible sandbox remediations & fault flags back to clean baseline."""
    count = 0
    for path, original in list(_ORIGINAL_FILE_BACKUPS.items()):
        path.write_text(original, encoding="utf-8")
        count += 1
    _ORIGINAL_FILE_BACKUPS.clear()
    _APPLIED_REMEDIATIONS.clear()
    checkout_service.FAULT_N_PLUS_ONE_ENABLED = False
    recommendation_worker.FAULT_UNBOUNDED_CACHE_ENABLED = False
    recommendation_worker.clear_caches()
    orders_api.FAULT_POOL_LEAK_ENABLED = False
    orders_api._POOL.in_use = 0
    payment_worker.FAULT_RETRY_STORM_ENABLED = False
    payment_worker.CIRCUIT_BREAKER_OPEN = False
    return count


def get_sandbox_probe_snapshot() -> dict[str, Any]:
    return {
        "checkout-service": checkout_service.execute_health_probe(),
        "recommendation-worker": recommendation_worker.execute_health_probe(),
        "orders-db": orders_api.execute_health_probe(),
        "payment-worker": payment_worker.execute_health_probe(),
    }
