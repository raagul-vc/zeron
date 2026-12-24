"""Deploy ZERON to a Hugging Face Docker Space (Docker Spaces require a Hugging Face PRO plan).

    hf auth login                                   # once (token with "write" scope)
    python scripts/deploy_hf_space.py               # -> https://<user>-zeron.hf.space
    python scripts/deploy_hf_space.py --space zeron-demo --private

Uploads the Docker build context (backend, sandbox, scripts, frontend sources, models/) plus the
Space card from deploy/hf_space/README.md. Hugging Face builds the Dockerfile and serves port 8000.
Needs `huggingface_hub` (pip install huggingface_hub).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

ALLOW = [
    "Dockerfile", ".dockerignore", ".env.example", "pyproject.toml",
    "backend/**", "sandbox/**", "scripts/**",
    "frontend/index.html", "frontend/package.json", "frontend/package-lock.json", "frontend/tsconfig*.json",
    "frontend/vite.config.*", "frontend/src/**", "frontend/public/**",
    "models/*.joblib", "models/*.npz", "models/*.json", "models/README.md",
]
IGNORE = ["**/__pycache__/**", "**/*.pyc", "backend/tests/**", "**/.env"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--space", default="zeron", help="Space name (created under your account)")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--no-wait", action="store_true", help="don't wait for the build to finish")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{args.space}"
    try:
        api.create_repo(repo_id, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
    except Exception as exc:  # 402: Docker Spaces need PRO on free accounts
        print(f"Could not create the Space: {exc}\nUse the Render blueprint (render.yaml) for a free deploy.",
              file=sys.stderr)
        return 1
    api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=str(ROOT_DIR),
                      allow_patterns=ALLOW, ignore_patterns=IGNORE,
                      commit_message="Deploy ZERON")
    api.upload_file(repo_id=repo_id, repo_type="space", path_or_fileobj=str(ROOT_DIR / "deploy/hf_space/README.md"),
                    path_in_repo="README.md", commit_message="Space card")
    host = f"https://{repo_id.replace('/', '-').replace('_', '-').lower()}.hf.space"
    print(f"Space: https://huggingface.co/spaces/{repo_id}\nApp:   {host}")
    if args.no_wait:
        return 0

    for _ in range(90):  # up to ~30 min
        stage = api.get_space_runtime(repo_id).stage
        print(f"  build stage: {stage}", flush=True)
        if stage == "RUNNING":
            print(f"LIVE: {host}")
            return 0
        if stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"}:
            print(f"Deployment failed ({stage}); see the Space logs.", file=sys.stderr)
            return 1
        time.sleep(20)
    print("Timed out waiting for the Space to start.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
