"""Simulated production recommendation-worker microservice."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

# Fault toggle: when True, uses unbounded dict causing RSS memory growth
FAULT_UNBOUNDED_CACHE_ENABLED: bool = False
MAX_BOUNDED_CACHE_SIZE: int = 256

_UNBOUNDED_EMBEDDING_CACHE: dict[str, list[float]] = {}
_BOUNDED_EMBEDDING_CACHE: OrderedDict[str, list[float]] = OrderedDict()


def get_or_compute_user_embedding(user_id: str, features: list[float]) -> list[float]:
    """Compute and cache user ranking embedding vector."""
    if FAULT_UNBOUNDED_CACHE_ENABLED:
        # BUG (commit:7c2e): unbounded global dict retains embeddings indefinitely -> RSS OOM
        if user_id not in _UNBOUNDED_EMBEDDING_CACHE:
            _UNBOUNDED_EMBEDDING_CACHE[user_id] = [float(x) for x in features] * 16
        return _UNBOUNDED_EMBEDDING_CACHE[user_id]

    if user_id in _BOUNDED_EMBEDDING_CACHE:
        _BOUNDED_EMBEDDING_CACHE.move_to_end(user_id)
        return _BOUNDED_EMBEDDING_CACHE[user_id]

    vec = [round(float(x), 4) for x in features]
    _BOUNDED_EMBEDDING_CACHE[user_id] = vec
    if len(_BOUNDED_EMBEDDING_CACHE) > MAX_BOUNDED_CACHE_SIZE:
        _BOUNDED_EMBEDDING_CACHE.popitem(last=False)
    return vec


def clear_caches() -> None:
    _UNBOUNDED_EMBEDDING_CACHE.clear()
    _BOUNDED_EMBEDDING_CACHE.clear()


def execute_health_probe(sample_users: int = 12) -> dict[str, Any]:
    for i in range(sample_users):
        get_or_compute_user_embedding(f"user-{i}", [0.1, 0.4, 0.7, 0.9])
    return {
        "service": "recommendation-worker",
        "unbounded_cache_entries": len(_UNBOUNDED_EMBEDDING_CACHE),
        "bounded_cache_entries": len(_BOUNDED_EMBEDDING_CACHE),
        "fault_active": FAULT_UNBOUNDED_CACHE_ENABLED,
    }
