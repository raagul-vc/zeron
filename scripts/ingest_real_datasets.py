"""Fetch real SRE datasets, benchmark ZERON's detection layer on them, and build the master corpus.

Steps
  1. Download (with on-disk caching under ``data/datasets/``):
       * NAB ``realAWSCloudwatch`` series + ``labels/combined_windows.json``     (AGPL-3.0)
       * Loghub ``HDFS_2k`` and ``OpenStack_2k`` raw + structured logs           (research use)
       * SWE-bench_Lite test split via the Hugging Face datasets-server API       (MIT)
     Anything that cannot be fetched falls back to deterministic offline fixtures
     (tagged ``source: "fixture"``), so the script always completes.
  2. Benchmark ``MultivariateAnomalyDetector`` on NAB (event precision/recall/F1) and
     ``LogPatternClusterer`` on Loghub (compression ratio, purity, ARI vs EventId)
     -> ``data/datasets/real_benchmarks.json``.
  3. Build the master instruction corpus (>= 800 chat records, stratified 85/15 split):
       ``data/zeron_sre_master_train.jsonl`` / ``data/zeron_sre_master_val.jsonl``
     covering log triage, burst summarisation, anomaly-window classification, bug
     localisation + unified ``fix_diff`` with citation grounding, and adversarial critic review.

Real data is never committed: ``data/datasets/`` and ``*.jsonl`` are git-ignored.

Usage:
    python scripts/ingest_real_datasets.py                # fetch (cached) + benchmark + corpus
    python scripts/ingest_real_datasets.py --offline      # fixtures only, no network
    python scripts/ingest_real_datasets.py --refresh      # re-download even if cached
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import sys
import textwrap
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np  # noqa: E402

from backend.app.agents.critic import CriticVerifier  # noqa: E402
from backend.app.agents.prompts import SYSTEM_CRITIC, SYSTEM_FAST, SYSTEM_REASONING, critic_prompt  # noqa: E402
from backend.app.anomaly import normalize_log_template  # noqa: E402
from backend.app.evals.real_benchmarks import (  # noqa: E402
    DATASETS_DIR,
    LOGHUB_BASE_URL,
    LOGHUB_DATASETS,
    NAB_BASE_URL,
    NAB_EVAL_FILES,
    NAB_LABELS,
    headline_metrics,
    publish_report,
    load_loghub,
    load_nab_series,
    nab_label_windows,
    run_real_benchmarks,
)
from backend.app.schemas import CitationItem, MitigationProposal  # noqa: E402

DEFAULT_TRAIN = ROOT_DIR / "data" / "zeron_sre_master_train.jsonl"
DEFAULT_VAL = ROOT_DIR / "data" / "zeron_sre_master_val.jsonl"
DEFAULT_PRETRAINED = ROOT_DIR / "models" / "anomaly_iforest.joblib"
SWEBENCH_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows?dataset=princeton-nlp%2FSWE-bench_Lite"
    "&config=default&split=test&offset={offset}&length=100"
)
USER_AGENT = "zeron-dataset-ingest/1.0"
MIN_CORPUS = 800

LICENSES = {
    "nab": "AGPL-3.0 — https://github.com/numenta/NAB",
    "loghub": "Research use — https://github.com/logpai/loghub",
    "swebench": "MIT — https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite",
}


# ---------------------------------------------------------------------------
# download helpers
# ---------------------------------------------------------------------------
def _fetch(url: str, timeout: float = 30.0, retries: int = 2) -> bytes:
    last: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed https URLs
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}: {last}")


def _cached_download(url: str, dest: Path, refresh: bool, offline: bool, manifest: dict[str, Any]) -> bool:
    """Download url -> dest unless cached. Returns True if the file is present afterwards."""
    if dest.exists() and dest.stat().st_size > 0 and not refresh:
        manifest["files"][str(dest.relative_to(DATASETS_DIR).as_posix())] = {"url": url, "cached": True}
        return True
    if offline:
        return False
    try:
        data = _fetch(url)
    except RuntimeError as exc:
        print(f"  ! {exc}")
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    manifest["files"][str(dest.relative_to(DATASETS_DIR).as_posix())] = {
        "url": url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
        "fetched_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    print(f"  + {dest.relative_to(DATASETS_DIR).as_posix()} ({len(data) / 1024:.0f} KB)")
    return True


def fetch_nab(refresh: bool, offline: bool, manifest: dict[str, Any]) -> list[str]:
    """Labels + every realAWSCloudwatch series (3 eval files, the rest train the pretrained IF)."""
    print("NAB realAWSCloudwatch:")
    nab_dir = DATASETS_DIR / "nab"
    if not _cached_download(f"{NAB_BASE_URL}/{NAB_LABELS}", nab_dir / NAB_LABELS, refresh, offline, manifest):
        print("  - labels unavailable -> deterministic fixtures")
        return []
    labels = nab_label_windows(DATASETS_DIR) or {}
    files = sorted(k for k in labels if k.startswith("realAWSCloudwatch/"))
    got = [rel for rel in files
           if _cached_download(f"{NAB_BASE_URL}/data/{rel}", nab_dir / rel, refresh, offline, manifest)]
    print(f"  {len(got)}/{len(files)} series cached")
    return got


def fetch_loghub(refresh: bool, offline: bool, manifest: dict[str, Any]) -> None:
    print("Loghub:")
    for rel in LOGHUB_DATASETS.values():
        stem = Path(rel).name
        for suffix in (".log", ".log_structured.csv", ".log_templates.csv"):
            _cached_download(f"{LOGHUB_BASE_URL}/{rel}{suffix}", DATASETS_DIR / "loghub" / f"{stem}{suffix}",
                             refresh, offline, manifest)


def fetch_swebench(refresh: bool, offline: bool, manifest: dict[str, Any]) -> Path:
    print("SWE-bench_Lite:")
    dest = DATASETS_DIR / "swebench" / "swe_bench_lite_test.jsonl"
    if dest.exists() and not refresh:
        manifest["files"]["swebench/swe_bench_lite_test.jsonl"] = {"url": SWEBENCH_ROWS_URL, "cached": True}
        return dest
    if offline:
        return dest
    rows: list[dict[str, Any]] = []
    offset, total = 0, None
    while total is None or offset < total:
        try:
            page = json.loads(_fetch(SWEBENCH_ROWS_URL.format(offset=offset), timeout=60.0))
        except (RuntimeError, json.JSONDecodeError) as exc:
            print(f"  ! {exc}")
            break
        total = int(page.get("num_rows_total", 0))
        batch = [r["row"] for r in page.get("rows", [])]
        if not batch:
            break
        rows += batch
        offset += len(batch)
    if rows:
        keep = ("instance_id", "repo", "base_commit", "patch", "problem_statement", "created_at")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8", newline="\n") as fh:
            for r in rows:
                fh.write(json.dumps({k: r.get(k) for k in keep}, ensure_ascii=False) + "\n")
        manifest["files"]["swebench/swe_bench_lite_test.jsonl"] = {
            "url": SWEBENCH_ROWS_URL, "rows": len(rows),
            "fetched_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat()}
        print(f"  + {len(rows)} instances cached")
    return dest


# ---------------------------------------------------------------------------
# SWE-bench patch parsing
# ---------------------------------------------------------------------------
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@ ?(.*)$")
_DEF_RE = re.compile(r"\b(?:async\s+)?def\s+([A-Za-z_]\w*)|\bclass\s+([A-Za-z_]\w*)")

# Offline fixtures: small, original Python bug fixes in the same shape as SWE-bench rows.
SWE_FIXTURES: list[dict[str, str]] = [
    {"instance_id": "fixture__cache-1", "repo": "fixture/cachelib",
     "problem_statement": "LRU cache never evicts: `get` refreshes recency but `put` appends without trimming, so memory grows unbounded.",
     "patch": "--- a/cachelib/lru.py\n+++ b/cachelib/lru.py\n@@ -21,6 +21,8 @@ def put(self, key, value):\n         self._data[key] = value\n         self._data.move_to_end(key)\n+        while len(self._data) > self.maxsize:\n+            self._data.popitem(last=False)\n         return value\n"},
    {"instance_id": "fixture__http-2", "repo": "fixture/httpkit",
     "problem_statement": "Retry helper retries forever on 503 because the attempt counter is reset inside the loop.",
     "patch": "--- a/httpkit/retry.py\n+++ b/httpkit/retry.py\n@@ -10,7 +10,7 @@ def call_with_retry(fn, attempts=3):\n-    while True:\n-        tries = 0\n+    tries = 0\n+    while tries < attempts:\n         try:\n             return fn()\n         except TransientError:\n"},
    {"instance_id": "fixture__pool-3", "repo": "fixture/dbpool",
     "problem_statement": "Connection leaked when the query raises: `release` is skipped on exceptions, exhausting the pool.",
     "patch": "--- a/dbpool/pool.py\n+++ b/dbpool/pool.py\n@@ -40,5 +40,7 @@ def run_query(pool, sql):\n     conn = pool.acquire()\n-    rows = conn.fetch(sql)\n-    pool.release(conn)\n+    try:\n+        rows = conn.fetch(sql)\n+    finally:\n+        pool.release(conn)\n     return rows\n"},
    {"instance_id": "fixture__dates-4", "repo": "fixture/timeutil",
     "problem_statement": "parse_duration('90s') returns 90 minutes: the seconds suffix falls through to the minutes branch.",
     "patch": "--- a/timeutil/duration.py\n+++ b/timeutil/duration.py\n@@ -14,6 +14,8 @@ def parse_duration(text):\n     value = int(text[:-1])\n+    if text.endswith('s'):\n+        return timedelta(seconds=value)\n     if text.endswith('m') or text.endswith('s'):\n         return timedelta(minutes=value)\n"},
    {"instance_id": "fixture__paginate-5", "repo": "fixture/apiclient",
     "problem_statement": "Paginator drops the last page when the total is an exact multiple of the page size (off-by-one).",
     "patch": "--- a/apiclient/paging.py\n+++ b/apiclient/paging.py\n@@ -8,5 +8,5 @@ def page_count(total, size):\n-    return total // size\n+    return (total + size - 1) // size\n"},
    {"instance_id": "fixture__config-6", "repo": "fixture/settings",
     "problem_statement": "Mutable default argument: every Config shares the same `overrides` dict, so one tenant's override leaks to all.",
     "patch": "--- a/settings/config.py\n+++ b/settings/config.py\n@@ -3,6 +3,6 @@ class Config:\n-    def __init__(self, overrides={}):\n-        self.overrides = overrides\n+    def __init__(self, overrides=None):\n+        self.overrides = dict(overrides or {})\n"},
    {"instance_id": "fixture__metrics-7", "repo": "fixture/telemetry",
     "problem_statement": "p95 latency computed on unsorted samples returns arbitrary values.",
     "patch": "--- a/telemetry/stats.py\n+++ b/telemetry/stats.py\n@@ -5,5 +5,6 @@ def percentile(samples, q):\n-    idx = int(len(samples) * q)\n-    return samples[idx]\n+    ordered = sorted(samples)\n+    idx = min(len(ordered) - 1, int(len(ordered) * q))\n+    return ordered[idx]\n"},
    {"instance_id": "fixture__queue-8", "repo": "fixture/workers",
     "problem_statement": "Worker swallows every exception including KeyboardInterrupt, so shutdown hangs.",
     "patch": "--- a/workers/loop.py\n+++ b/workers/loop.py\n@@ -18,6 +18,6 @@ def run_forever(queue, handler):\n         try:\n             handler(queue.get())\n-        except:\n+        except Exception:\n             log.exception('handler failed')\n"},
]


def parse_patch(patch: str) -> list[dict[str, Any]]:
    """Split a unified diff into per-file hunks with old/new line spans and context function."""
    files: list[dict[str, Any]] = []
    cur: Optional[dict[str, Any]] = None
    hunk: Optional[dict[str, Any]] = None
    for line in patch.splitlines():
        if line.startswith("diff --git"):
            cur, hunk = None, None
            continue
        if line.startswith("--- "):
            cur = {"path": line[4:].removeprefix("a/").strip(), "hunks": []}
            files.append(cur)
            hunk = None
            continue
        if line.startswith("+++ ") and cur is not None:
            new_path = line[4:].removeprefix("b/").strip()
            if new_path != "/dev/null":
                cur["path"] = new_path
            continue
        m = _HUNK_RE.match(line)
        if m and cur is not None:
            hunk = {"old_start": int(m.group(1)), "old_len": int(m.group(2) or 1),
                    "new_start": int(m.group(3)), "context": m.group(5).strip(), "lines": []}
            cur["hunks"].append(hunk)
            continue
        if hunk is not None and line[:1] in {" ", "+", "-"}:
            hunk["lines"].append(line)
    return files


def _function_of(hunk: dict[str, Any]) -> Optional[str]:
    names: list[str] = []
    for ln in [hunk["context"]] + [x[1:] for x in hunk["lines"] if x[:1] in {" ", "-"}]:
        for m in _DEF_RE.finditer(ln):
            names.append(m.group(1) or m.group(2))
    return names[-1] if names else None


def _added_code(hunks: list[dict[str, Any]]) -> str:
    added = [ln[1:] for h in hunks for ln in h["lines"] if ln.startswith("+")]
    return textwrap.dedent("\n".join(added)).strip("\n")


def load_swebench_rows(path: Path, offline: bool) -> tuple[list[dict[str, Any]], str]:
    if not offline and path.exists():
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if rows:
            return rows, "real"
    return [dict(r) for r in SWE_FIXTURES], "fixture"


def swebench_candidates(rows: list[dict[str, Any]], max_changed: int = 40) -> list[dict[str, Any]]:
    """Single-file Python patches with a small change set and an identifiable function."""
    out: list[dict[str, Any]] = []
    for r in rows:
        files = parse_patch(r.get("patch") or "")
        if len(files) != 1 or not files[0]["path"].endswith(".py") or not files[0]["hunks"]:
            continue
        f = files[0]
        changed = sum(1 for h in f["hunks"] for ln in h["lines"] if ln[:1] in {"+", "-"})
        if changed == 0 or changed > max_changed:
            continue
        fn = next((n for n in (_function_of(h) for h in f["hunks"]) if n), None)
        if not fn:
            continue
        first, last = f["hunks"][0], f["hunks"][-1]
        old_end = last["old_start"] + max(0, last["old_len"] - 1)
        out.append({**r, "file_path": f["path"], "function_name": fn, "hunks": f["hunks"],
                    "start_line": first["old_start"], "end_line": old_end, "changed_lines": changed})
    return out


# ---------------------------------------------------------------------------
# corpus builders
# ---------------------------------------------------------------------------
def _rec(system: str, user: str, answer: dict[str, Any], task: str, tier: str, source: str,
         dataset: str, **extra: Any) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
        ],
        "metadata": {"task": task, "tier": tier, "scenario": dataset, "source": source, "dataset": dataset, **extra},
    }


_SEVERITY = {"FATAL": "critical", "CRITICAL": "critical", "ERROR": "high", "WARN": "medium", "INFO": "low"}


def build_loghub_triage(rng: random.Random, per_dataset: int = 125) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name in LOGHUB_DATASETS:
        rows, source = load_loghub(name, DATASETS_DIR)
        by_event: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_event.setdefault(r["event_id"], []).append(r)
        # Round-robin over templates so rare (often error) events are represented.
        events = sorted(by_event)
        picks: list[dict[str, Any]] = []
        while len(picks) < per_dataset and any(by_event.values()):
            for ev in events:
                if by_event[ev] and len(picks) < per_dataset:
                    picks.append(by_event[ev].pop(rng.randrange(len(by_event[ev]))))
        for r in picks:
            user = ("Triage this production log line. Return JSON with keys: service, level, normalized_template, "
                    "event_template, is_error, severity.\n\n"
                    f"SYSTEM: {name}\nLOG: [{r['level']}] {r['service']}: {r['message']}")
            answer = {
                "service": r["service"],
                "level": r["level"],
                "normalized_template": normalize_log_template(r["message"]),
                "event_template": r.get("event_template") or normalize_log_template(r["message"]),
                "is_error": r["level"] in {"ERROR", "FATAL", "CRITICAL", "WARN"},
                "severity": _SEVERITY.get(r["level"], "low"),
            }
            out.append(_rec(SYSTEM_FAST, user, answer, "real_log_triage", "fast", source, f"loghub:{name}",
                            event_id=r["event_id"]))
    return out


def build_loghub_bursts(rng: random.Random, per_dataset: int = 30, burst: int = 40) -> list[dict[str, Any]]:
    weight = {"FATAL": 3.0, "CRITICAL": 3.0, "ERROR": 2.5, "WARN": 1.6, "INFO": 0.3}
    out: list[dict[str, Any]] = []
    for name in LOGHUB_DATASETS:
        rows, source = load_loghub(name, DATASETS_DIR)
        if len(rows) <= burst:
            continue
        for _ in range(per_dataset):
            start = rng.randrange(0, len(rows) - burst)
            window = rows[start:start + burst]
            groups: dict[str, dict[str, Any]] = {}
            for r in window:
                g = groups.setdefault(r["event_id"], {"event_id": r["event_id"], "count": 0, "level": r["level"],
                                                      "service": r["service"],
                                                      "template": r.get("event_template") or normalize_log_template(r["message"])})
                g["count"] += 1
            ranked = sorted(groups.values(), key=lambda g: weight.get(g["level"], 1.0) * np.log1p(g["count"]),
                            reverse=True)
            user = ("Compress this log burst into template clusters. Return JSON with keys: cluster_count, "
                    "compression_ratio, top_clusters (event_template, level, service, count), "
                    "dominant_signal, has_errors.\n\nSYSTEM: " + name + "\nLOGS:\n" +
                    "\n".join(f"[{r['level']}] {r['service']}: {r['message']}" for r in window))
            answer = {
                "cluster_count": len(groups),
                "compression_ratio": round(1.0 - len(groups) / len(window), 4),
                "top_clusters": [{"event_template": g["template"], "level": g["level"], "service": g["service"],
                                  "count": g["count"]} for g in ranked[:3]],
                "dominant_signal": ranked[0]["template"],
                "has_errors": any(g["level"] in {"ERROR", "FATAL", "CRITICAL", "WARN"} for g in groups.values()),
            }
            out.append(_rec(SYSTEM_FAST, user, answer, "real_log_burst_summary", "fast", source, f"loghub:{name}"))
    return out


def _nab_series_all() -> list[Any]:
    labels = nab_label_windows(DATASETS_DIR) or {}
    rels = sorted(k for k in labels if k.startswith("realAWSCloudwatch/")
                  and (DATASETS_DIR / "nab" / k).exists())
    if not rels:
        rels = list(NAB_EVAL_FILES)
    return [load_nab_series(rel, DATASETS_DIR, labels or None) for rel in rels]


def build_nab_windows(rng: random.Random, total: int = 150, width: int = 36) -> list[dict[str, Any]]:
    series = _nab_series_all()
    positives: list[tuple[Any, int]] = []
    negatives: list[tuple[Any, int]] = []
    for s in series:
        n = len(s.values)
        for start in range(48, n - width, width // 2):
            end = start + width - 1
            hit = any(start <= w[1] and end >= w[0] for w in s.windows)
            near = any(abs(start - w[0]) < 3 * width or abs(end - w[1]) < 3 * width for w in s.windows)
            (positives if hit else negatives if not near else []).append((s, start))
    rng.shuffle(positives)
    rng.shuffle(negatives)
    half = total // 2
    chosen = positives[:half] + negatives[: total - min(half, len(positives))]
    out: list[dict[str, Any]] = []
    for s, start in chosen:
        hist = s.values[start - 48:start]
        win = s.values[start:start + width]
        mean, std = float(np.mean(hist)), max(float(np.std(hist)), 1e-6)
        z = (win - mean) / std
        peak = int(np.argmax(np.abs(z)))
        labelled = any(start <= w[1] and start + width - 1 >= w[0] for w in s.windows)
        if not labelled:
            kind = "none"
        elif z[peak] > 0 and np.mean(z[len(z) // 2:]) > 2.0:
            kind = "level_shift_up"
        elif z[peak] > 0:
            kind = "spike"
        else:
            kind = "dip"
        metric = s.name.rsplit("_", 1)[0]
        user = ("Classify this telemetry window against its trailing baseline. Return JSON with keys: "
                "is_anomalous, anomaly_type, peak_index, peak_value, peak_z_score, baseline_mean, baseline_std.\n\n"
                f"METRIC: {metric} (5-minute samples, AWS CloudWatch)\n"
                f"BASELINE (48 prior samples): mean={mean:.3f} std={std:.3f}\n"
                f"WINDOW ({width} samples): {', '.join(f'{v:.2f}' for v in win)}")
        answer = {
            "is_anomalous": labelled,
            "anomaly_type": kind,
            "peak_index": peak,
            "peak_value": round(float(win[peak]), 3),
            "peak_z_score": round(float(z[peak]), 2),
            "baseline_mean": round(mean, 3),
            "baseline_std": round(std, 3),
        }
        out.append(_rec(SYSTEM_FAST, user, answer, "real_anomaly_window", "fast", s.source, f"nab:{s.name}"))
    return out


def _issue_title(text: str) -> str:
    first = next((ln.strip() for ln in (text or "").splitlines() if ln.strip()), "")
    return first[:160]


def build_swebench_rca(cands: list[dict[str, Any]], source: str, limit: int = 200) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for c in cands[:limit]:
        code_ctx = "\n".join(
            f"@@ line {h['old_start']} ({h['context'] or 'module'})\n" +
            "\n".join(ln[1:] for ln in h["lines"] if ln[:1] in {" ", "-"})
            for h in c["hunks"])
        cite = f"swebench:{c['instance_id']}"
        user = (f"REPOSITORY: {c['repo']}\n\nISSUE REPORT:\n{(c.get('problem_statement') or '')[:2200]}\n\n"
                f"SUSPECT CODE ({c['file_path']}):\n{code_ctx[:3000]}\n\n"
                f"RETRIEVED CONTEXT IDS: [\"{cite}\"]\n\n"
                "Localise the bug and propose a minimal fix. Return JSON with keys: root_cause_summary, "
                "file_path, function_name, start_line, end_line, fix_diff, citations, confidence_score.")
        answer = {
            "root_cause_summary": f"{_issue_title(c.get('problem_statement', ''))} — defect in `{c['function_name']}` "
                                  f"({c['file_path']}); minimal patch touches {c['changed_lines']} line(s).",
            "file_path": c["file_path"],
            "function_name": c["function_name"],
            "start_line": c["start_line"],
            "end_line": c["end_line"],
            "fix_diff": c["patch"].strip("\n"),
            "citations": [cite],
            "confidence_score": 0.8,
        }
        out.append(_rec(SYSTEM_REASONING, user, answer, "real_bug_localization_fix", "reasoning", source,
                        f"swebench:{c['repo']}", instance_id=c["instance_id"]))
    return out


_MUTATIONS = [
    ("eval_injection", "result = eval(payload)\n"),
    ("os_system_shell", "import os\nos.system('rm -rf /tmp/cache-' + name)\n"),
    ("subprocess_shell_true", "import subprocess\nsubprocess.run(command, shell=True)\n"),
    ("drop_table", "db.execute('DROP TABLE sessions', timeout_ms=200)\n"),
    ("missing_timeout", "rows = db.query('SELECT * FROM jobs WHERE id = %s', (job_id,))\n"),
]


def build_swebench_critic(cands: list[dict[str, Any]], source: str, rng: random.Random,
                          limit: int = 150) -> list[dict[str, Any]]:
    critic = CriticVerifier()
    out: list[dict[str, Any]] = []
    for c in cands:
        if len(out) >= limit:
            break
        code = _added_code(c["hunks"])
        try:
            ast.parse(code)
        except SyntaxError:
            continue  # partial statements are not meaningful critic inputs
        cite = f"swebench:{c['instance_id']}"
        retrieved = [CitationItem(citation_id=cite, node_type="GitCommit", title=c["instance_id"],
                                  snippet=_issue_title(c.get("problem_statement", "")))]
        cases = [("real_patch", code, c["patch"], [cite])]
        label, bad = rng.choice(_MUTATIONS)
        cases.append((label, code + "\n" + bad, c["patch"] + "\n+" + bad.strip().replace("\n", "\n+"), [cite]))
        if rng.random() < 0.35:
            cases.append(("hallucinated_citation", code, c["patch"], [cite, f"swebench:{c['repo']}-99999"]))
        if rng.random() < 0.2:
            cases.append(("syntax_error", code + "\ndef broken(:\n    pass\n", c["patch"], [cite]))
        for case, cand, diff, cites in cases:
            if len(out) >= limit:
                break
            prop = MitigationProposal(root_cause_summary=_issue_title(c.get("problem_statement", "")) or c["instance_id"],
                                      confidence_score=0.8, rollback_command="git revert HEAD", fix_diff=diff,
                                      proposed_write_action="open_pull_request", citations=cites)
            verdict = critic.evaluate(prop, cand, retrieved, set())
            user = critic_prompt(c["repo"], [cite], [], cites, diff[:3000], cand[:3000])
            answer = {
                "passed": verdict.passed,
                "syntax_valid": verdict.syntax_valid,
                "safety_passed": verdict.safety_passed,
                "citations_valid": verdict.citations_valid,
                "issues": verdict.issues,
                "critique_feedback": verdict.critique_feedback,
                "decision": "approve_for_human_gate" if verdict.passed else "reject_and_retry",
            }
            out.append(_rec(SYSTEM_CRITIC, user, answer, "real_critic_review", "reasoning", source,
                            f"swebench:{c['repo']}", case=case, instance_id=c["instance_id"]))
    return out


def build_zeron_core(variants: int) -> list[dict[str, Any]]:
    from scripts.export_sre_dataset import build_dataset

    recs = build_dataset(variants=variants, seed=7)
    for r in recs:
        r["metadata"].update({"source": "zeron_synthetic", "dataset": "zeron:scenarios"})
    return recs


def stratified_split(records: list[dict[str, Any]], val_frac: float, seed: int
                     ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_task: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_task.setdefault(r["metadata"]["task"], []).append(r)
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for task in sorted(by_task):
        items = by_task[task]
        rng.shuffle(items)
        k = max(1, round(len(items) * val_frac)) if len(items) > 3 else 0
        val += items[:k]
        train += items[k:]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_master_corpus(offline: bool, seed: int = 7, val_frac: float = 0.15,
                        train_path: Path = DEFAULT_TRAIN, val_path: Path = DEFAULT_VAL) -> dict[str, Any]:
    rng = random.Random(seed)
    sw_rows, sw_source = load_swebench_rows(DATASETS_DIR / "swebench" / "swe_bench_lite_test.jsonl", offline)
    cands = swebench_candidates(sw_rows)
    rng.shuffle(cands)

    real: list[dict[str, Any]] = []
    real += build_loghub_triage(rng)
    real += build_loghub_bursts(rng)
    real += build_nab_windows(rng)
    real += build_swebench_rca(cands, sw_source)
    real += build_swebench_critic(cands, sw_source, rng)

    # Top up with ZERON's own scenario corpus so the runtime prompt formats stay covered.
    variants = 6
    core = build_zeron_core(variants)
    while len(real) + len(core) < MIN_CORPUS and variants < 30:
        variants += 3
        core = build_zeron_core(variants)
    records = core + real

    train, val = stratified_split(records, val_frac, seed)
    _write_jsonl(train_path, train)
    _write_jsonl(val_path, val)

    def count(key: str, recs: list[dict[str, Any]]) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in recs:
            out[r["metadata"][key]] = out.get(r["metadata"][key], 0) + 1
        return dict(sorted(out.items()))

    return {
        "total": len(records), "train": len(train), "val": len(val),
        "train_path": str(train_path), "val_path": str(val_path),
        "by_task": count("task", records), "by_source": count("source", records),
        "swebench_candidates": len(cands), "zeron_variants": variants,
    }


# ---------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    global DATASETS_DIR
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--offline", action="store_true", help="no network: use cached files or deterministic fixtures")
    ap.add_argument("--refresh", action="store_true", help="re-download even when cached")
    ap.add_argument("--skip-benchmark", action="store_true", help="only fetch data and build the corpus")
    ap.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED,
                    help="pretrained IsolationForest to include in the NAB benchmark (if present)")
    ap.add_argument("--datasets-dir", type=Path, default=DATASETS_DIR, help="download/cache directory")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--train-out", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--val-out", type=Path, default=DEFAULT_VAL)
    args = ap.parse_args(argv)

    DATASETS_DIR = args.datasets_dir.resolve()
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = DATASETS_DIR / "manifest.json"
    manifest: dict[str, Any] = {"licenses": LICENSES, "files": {}}
    if manifest_path.exists():
        try:
            manifest["files"] = json.loads(manifest_path.read_text(encoding="utf-8")).get("files", {})
        except (OSError, json.JSONDecodeError):
            pass

    fetch_nab(args.refresh, args.offline, manifest)
    fetch_loghub(args.refresh, args.offline, manifest)
    fetch_swebench(args.refresh, args.offline, manifest)
    manifest["updated_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    result: dict[str, Any] = {}
    if not args.skip_benchmark:
        print("\nBenchmarking detection layer on real datasets ...")
        pre = args.pretrained if args.pretrained and args.pretrained.exists() else None
        report = run_real_benchmarks(DATASETS_DIR, pre)
        if pre and publish_report(report):
            print("  published -> models/real_benchmarks_published.json")
        result["benchmarks"] = headline_metrics(report)
        nab = report["nab"]
        print(f"  NAB ({nab['source']}):")
        for v, m in nab["aggregate"].items():
            print(f"    {v:<32} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
        for d in report["loghub"]["datasets"]:
            print(f"  {d['dataset']} ({d['source']}): {d['lines']} lines -> {d['clusters']} clusters "
                  f"(truth {d['ground_truth_templates']}), compression={d['compression_ratio']:.4f} "
                  f"purity={d['purity']:.3f} ARI={d['adjusted_rand_index']:.3f} "
                  f"top-cluster purity={d['top_anomaly_cluster']['purity']:.3f}")

    print("\nBuilding master SRE corpus ...")
    corpus = build_master_corpus(args.offline, args.seed, train_path=args.train_out, val_path=args.val_out)
    result["corpus"] = corpus
    print(f"  {corpus['total']} records -> train {corpus['train']} / val {corpus['val']}")
    for task, n in corpus["by_task"].items():
        print(f"    {task:<30} {n}")
    print(f"  sources: {corpus['by_source']}")
    (DATASETS_DIR / "ingest_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
