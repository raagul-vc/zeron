"""Smoke-test a deployed ZERON instance end to end.

    python scripts/verify_deployment.py https://<live-url>

Checks: UI (/), Swagger (/docs), /api/health (version 2.0.0), then injects a `bad_commit`
fault, approves the incident and confirms it is healed and the postmortem downloads.
Retries the first request for a while so sleeping free-tier instances can wake up.
"""

from __future__ import annotations

import sys
import time

import httpx


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    base = sys.argv[1].rstrip("/")
    ok = True

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= cond
        print(f"[{'OK' if cond else 'FAIL'}] {name} {detail}".rstrip())

    with httpx.Client(timeout=120.0, follow_redirects=True) as c:
        for attempt in range(30):  # cold starts on free tiers
            try:
                r = c.get(f"{base}/api/health")
                if r.status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            print(f"  waiting for {base} to wake up ({attempt + 1}/30) ...", flush=True)
            time.sleep(10)

        r = c.get(f"{base}/")
        check("GET /", r.status_code == 200 and "<div id=\"root\"" in r.text, f"{r.status_code}")
        r = c.get(f"{base}/docs")
        check("GET /docs", r.status_code == 200 and "swagger" in r.text.lower(), f"{r.status_code}")
        r = c.get(f"{base}/api/health")
        health = r.json() if r.status_code == 200 else {}
        check("GET /api/health", health.get("version") == "2.0.0",
              f"{r.status_code} version={health.get('version')} llm_mode={health.get('llm_mode')}")

        c.post(f"{base}/api/sandbox/revert")
        r = c.post(f"{base}/api/chaos/inject", json={"scenario": "bad_commit"})
        inc = r.json().get("incident_id") if r.status_code == 200 else None
        check("POST /api/chaos/inject bad_commit", bool(inc), f"{r.status_code} incident={inc}")
        if inc:
            r = c.post(f"{base}/api/incidents/{inc}/approve", json={})
            status = r.json().get("status") if r.status_code == 200 else None
            check(f"POST /api/incidents/{inc}/approve", status == "healed", f"{r.status_code} status={status}")
            r = c.get(f"{base}/api/incidents/{inc}/postmortem.md")
            check("GET postmortem.md", r.status_code == 200 and "attachment" in r.headers.get("content-disposition", ""),
                  f"{r.status_code}")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
