"""Serve the fine-tuned ZERON model as an OpenAI-compatible API (no Ollama needed).

    python scripts/serve_local_model.py                     # http://127.0.0.1:8001/v1
    LOCAL_LLM_BASE_URL=http://127.0.0.1:8001/v1             # in ZERON's .env

Endpoints: GET /v1/models, POST /v1/chat/completions (non-streaming), GET /health.
One GPU serves both ZERON tiers; requests are serialized on the GPU.
Run it with the training venv (.venv-train), which has torch + transformers + peft.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Optional

ROOT_DIR = Path(__file__).resolve().parents[1]
for p in (ROOT_DIR, ROOT_DIR / "training"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import uvicorn  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from zeron_infer import DEFAULT_ADAPTER, ZeronModel  # noqa: E402

DEFAULT_ALIASES = ["zeron-sre-fast", "zeron-sre-reasoning"]


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "zeron-sre-reasoning"
    messages: list[ChatMessage]
    temperature: float = 0.1
    max_tokens: Optional[int] = None
    stream: bool = False


def create_server(model: ZeronModel, aliases: list[str], meta: dict[str, Any]) -> FastAPI:
    app = FastAPI(title="ZERON fine-tuned SRE model", version="1.0.0")
    stats = {"requests": 0, "completion_tokens": 0, "gen_seconds": 0.0, "started": time.time()}

    @app.get("/health")
    async def health() -> dict[str, Any]:
        tps = stats["completion_tokens"] / stats["gen_seconds"] if stats["gen_seconds"] else 0.0
        return {
            "status": "ok",
            "base_model": model.base,
            "adapter": str(model.adapter) if model.adapter else None,
            "precision": model.precision,
            "served_models": aliases,
            "requests": stats["requests"],
            "tokens_per_sec": round(tps, 1),
            "uptime_sec": round(time.time() - stats["started"], 1),
            "train_meta": {k: meta.get(k) for k in ("train_samples", "final_eval_loss", "train_runtime_sec", "gpu")},
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": a, "object": "model", "owned_by": "zeron"} for a in aliases]}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest) -> dict[str, Any]:
        if req.stream:
            raise HTTPException(status_code=400, detail="stream=true is not supported")
        if req.model not in aliases:
            raise HTTPException(status_code=404, detail=f"model '{req.model}' not served; use one of {aliases}")
        msgs = [m.model_dump() for m in req.messages]
        res = await asyncio.to_thread(model.chat, msgs, req.max_tokens or 900, req.temperature)
        stats["requests"] += 1
        stats["completion_tokens"] += res["completion_tokens"]
        stats["gen_seconds"] += res["seconds"]
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": res["text"]}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
            },
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenAI-compatible server for the ZERON fine-tuned model.")
    ap.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    ap.add_argument("--base", default=None, help="defaults to base_model in the adapter's train_meta.json")
    ap.add_argument("--precision", default="4bit", choices=["4bit", "fp16"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--aliases", default=",".join(DEFAULT_ALIASES))
    args = ap.parse_args()

    meta_path = args.adapter / "train_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    base = args.base or meta.get("base_model")
    if not base:
        raise SystemExit(f"No base model: pass --base or train first ({meta_path} missing)")
    print(f"Loading {base} + {args.adapter.name} ({args.precision}) ...", flush=True)
    model = ZeronModel(base, args.adapter if args.adapter.exists() else None, precision=args.precision)
    aliases = [a.strip() for a in args.aliases.split(",") if a.strip()]
    print(f"Serving {aliases} at http://{args.host}:{args.port}/v1", flush=True)
    uvicorn.run(create_server(model, aliases, meta), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
