"""Check that LOCAL_LLM_BASE_URL (Ollama / vLLM / Colab tunnel) is reachable and answers like ZERON expects.

Usage:
    python scripts/check_local_llm.py                      # uses .env / environment settings
    python scripts/check_local_llm.py --base-url https://<id>.trycloudflare.com/v1

Exit code 0 when both the fast and reasoning models reply (JSON replies are reported separately),
1 when the endpoint is unset or unreachable.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import httpx

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.agents.orchestrator import parse_llm_json  # noqa: E402
from backend.app.config import get_settings  # noqa: E402

PROBES = {
    "fast": (
        "Triage this production log line. Return JSON with keys: service, level, normalized_template, "
        "anomaly_class, is_root_cause_service, suspected_root_service, severity.\n\n"
        "LOG: [ERROR] checkout-service: HTTP 500 POST /v1/checkout: N+1 SQL timeout in hydrate_cart_items "
        "cart=3f9a1c2b7d4e sku=SKU-4821 elapsed=2210ms"
    ),
    "reasoning": (
        "Review this mitigation for checkout-service before the human approval gate.\n\n"
        "RETRIEVED CONTEXT IDS: ['commit:9a4f']\nPROPOSED CITATIONS: ['commit:9a4f']\n\n"
        "CANDIDATE PATCH CODE:\n```python\ndef f(db, q):\n    return eval(q)\n```\n\n"
        "Return JSON with keys: passed, syntax_valid, safety_passed, citations_valid, issues, critique_feedback, decision."
    ),
}


def check_endpoint(
    base_url: str,
    api_key: str,
    models: dict[str, str],
    timeout: float = 60.0,
    transport: Optional[httpx.BaseTransport] = None,
) -> dict[str, Any]:
    base_url = base_url.rstrip("/")
    report: dict[str, Any] = {"base_url": base_url, "models_listed": None, "tiers": {}, "ok": False}
    headers = {"Authorization": f"Bearer {api_key or 'ollama'}"}
    with httpx.Client(timeout=timeout, transport=transport, headers=headers) as client:
        try:
            r = client.get(f"{base_url}/models")
            if r.status_code == 200:
                report["models_listed"] = [m.get("id") for m in r.json().get("data", [])]
        except Exception as exc:  # /models is optional on some servers; chat probe decides reachability
            report["models_error"] = str(exc)

        for tier, model in models.items():
            entry: dict[str, Any] = {"model": model, "ok": False, "json_reply": False}
            t0 = time.perf_counter()
            try:
                r = client.post(
                    f"{base_url}/chat/completions",
                    json={
                        "model": model,
                        "temperature": 0.1,
                        "stream": False,
                        "messages": [
                            {"role": "system", "content": "You are ZERON, an autonomous SRE AI agent."},
                            {"role": "user", "content": PROBES[tier]},
                        ],
                    },
                )
                entry["status_code"] = r.status_code
                if r.status_code == 200:
                    content = r.json()["choices"][0]["message"]["content"]
                    entry["ok"] = isinstance(content, str) and bool(content.strip())
                    entry["json_reply"] = parse_llm_json(content) is not None
                    entry["reply_preview"] = (content or "")[:240]
                else:
                    entry["error"] = r.text[:240]
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
            entry["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            report["tiers"][tier] = entry

    report["ok"] = all(t["ok"] for t in report["tiers"].values())
    return report


def main(argv: Optional[list[str]] = None) -> int:
    settings = get_settings()
    ap = argparse.ArgumentParser(description="Check ZERON's local/Colab/Ollama LLM endpoint.")
    ap.add_argument("--base-url", default=settings.local_llm_base_url)
    ap.add_argument("--api-key", default=settings.local_llm_api_key)
    ap.add_argument("--fast-model", default=settings.local_fast_model)
    ap.add_argument("--reasoning-model", default=settings.local_reasoning_model)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--json", action="store_true", help="print the raw JSON report")
    args = ap.parse_args(argv)

    if not args.base_url:
        print("LOCAL_LLM_BASE_URL is not set (in .env or --base-url). ZERON will use cloud keys or offline mode.")
        return 1

    report = check_endpoint(
        args.base_url,
        args.api_key,
        {"fast": args.fast_model, "reasoning": args.reasoning_model},
        timeout=args.timeout,
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1

    print(f"Endpoint: {report['base_url']}")
    if report["models_listed"] is not None:
        print(f"Models served: {', '.join(m for m in report['models_listed'] if m) or '(none)'}")
    for tier, t in report["tiers"].items():
        status = "OK " if t["ok"] else "FAIL"
        extra = "JSON reply" if t["json_reply"] else ("non-JSON reply" if t["ok"] else t.get("error", ""))
        print(f"  [{status}] {tier:<9} {t['model']:<24} {t['latency_ms']:>8} ms  {extra}")
    if report["ok"]:
        print("Ready: ZERON will route agent calls to this endpoint (GET /api/health -> llm_mode=local_ollama).")
    else:
        print("Not ready: ZERON will fall back to cloud keys or the deterministic engine.")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
