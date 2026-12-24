# ZERON — Enterprise Autonomous Multi-Agent AI SRE Platform

**ZERON** is a self-contained AI Systems Engineering backend & orchestrator for zero-downtime incident detection, AST-grounded root-cause localization, adversarial safety verification, hybrid GraphRAG retrieval, multimodal voice/text copilot triage, and human-in-the-loop self-healing.

Designed to connect directly with a React / Lovable War-Room frontend (`http://localhost:5173`) and includes an integrated dark tactical War-Room UI (`frontend/`) plus interactive Swagger docs at `http://127.0.0.1:8000/docs`.

## Architecture Overview

```mermaid
flowchart LR
    UI["Lovable / React War-Room UI (:5173 / :8000)"] <-->|REST + SSE| API["FastAPI Backend (:8000 /docs)"]
    Chaos["Chaos Fault Injector\n(bad_commit, memory_leak, db_pool_exhaustion, latency_spike)"] --> Sandbox["Runnable Python Sandbox\n(sandbox/services/*.py)"]
    Sandbox --> ML["IsolationForest + Rolling Z-Score\n+ TF-IDF Log Clustering"]
    ML --> Orch["Multi-Agent Orchestrator\nanomaly_ml -> graphrag_context -> parallel(telemetry_detective, code_archaeologist)"]
    Orch --> Strat["mitigation_strategist"]
    Strat --> Critic["critic_verifier\n(Citations + ast.parse + Safety Scan)"]
    Critic -->|1 bounded retry on failure| Strat
    Critic -->|passed| Gate["guardrail_gate\n(Blocks unapproved writes)"]
    Gate -->|POST /api/incidents/id/approve| Heal["Live Reversible Code Patch\n+ Self-Learning Postmortem -> GraphRAG"]
    Orch <--> Graph["Hybrid GraphRAG (RRF)\nNetworkX 2-hop + BM25 + TF-IDF Cosine"]
    API --> Copilot["Voice / Text Copilot\n(Whisper + SQL Inspector + GraphRAG)"]
    API --> LLMOps["LLMOps Ledger & Evals\n(OTel Spans + 4-Scenario Benchmark Runner)"]
```

### Core Engineering Pillars

1. **Multi-Agent Pipeline + Adversarial `critic_verifier` (`backend/app/agents/`)**
   - Stateful async workflow streaming real-time SSE events (`GET /api/incidents/{id}/stream`):
     `anomaly_ml` ➔ `graphrag_context` ➔ parallel `[telemetry_detective, code_archaeologist]` ➔ `mitigation_strategist` ➔ `critic_verifier` ➔ `guardrail_gate` (`awaiting_approval`) ➔ `healed`.
   - `code_archaeologist` parses the real Python AST (`ast` module) of `sandbox/services/*.py` to isolate exact function names, line numbers, code blocks, and structural anti-patterns.
   - `critic_verifier` strictly validates citation grounding, runs `ast.parse()` syntax validation, and scans for unsafe patterns (`eval`, `exec`, `os.system`, `shell=True`, wildcard `DROP/DELETE`, missing timeouts) with a bounded self-correction retry loop.
   - Tiered **Model Router** routes triage to fast tier (`gpt-4o-mini` / offline deterministic) and synthesis/verification to reasoning tier (`claude-3-5-sonnet` / `gpt-4o` / offline deterministic).

2. **Hybrid BM25 + GraphRAG RRF (`backend/app/graphrag.py`)**
   - Persistent `NetworkX` service & knowledge graph (`Services`, `Endpoints`, `GitCommits`, `Postmortems`, `Runbooks`) persisted to JSON & SQLite.
   - Explicit **Reciprocal Rank Fusion (RRF)** combining `graph_score` (2-hop structural blast-radius distance), `bm25_score` (`k1=1.5, b=0.75`), and `semantic_score` (TF-IDF cosine similarity).

3. **Isolation Forest Anomaly ML & Log Compression (`backend/app/anomaly.py`)**
   - 2-second continuous background telemetry ticker across 6 microservices (`api-gateway`, `auth-service`, `checkout-service`, `orders-db`, `payment-worker`, `recommendation-worker`).
   - Multivariate anomaly detection using `scikit-learn` `IsolationForest` + rolling Z-score (`numpy`), paired with template-normalized TF-IDF agglomerative log clustering.

4. **Runnable Chaos Sandbox & Live Self-Healing (`sandbox/services/`)**
   - Live runnable Python modules (`checkout_service.py`, `recommendation_worker.py`, `orders_api.py`, `payment_worker.py`, `auth_service.py`, `api_gateway.py`) with fault toggles and reversible code remediation on `/approve` (`POST /api/sandbox/revert` resets demos cleanly).

5. **Multimodal Voice Copilot (`backend/app/copilot.py`)**
   - `POST /api/copilot/ask` supports JSON and `multipart/form-data` audio uploads (`faster-whisper` / OpenAI Whisper / graceful fallback), combining a read-only **SQL Telemetry Inspector** tool and **GraphRAG Lookup** tool.

6. **LLMOps Ledger & Automated Benchmark Evals (`backend/app/evals/runner.py`)**
   - Tracks OpenTelemetry-style spans (`trace_id`, `span_id`, `agent_node`, `model_tier`, `tokens_in`, `tokens_out`, `cost_usd`, `duration_ms`), Model Router cost savings %, and Guardrail audit events in SQLite (`zeron.db`).
   - `POST /api/llmops/run-eval` runs all 4 chaos scenarios end-to-end and scores Root-Cause Accuracy %, Citation Faithfulness/Precision %, Patch Syntax & Safety Pass Rate %, MTTD, and Router Savings %.

## 1-Command Startup & Swagger Docs

```bash
pip install -r backend/requirements.txt && uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

- **Swagger / OpenAPI Docs:** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/api/health
- **Docker Compose:** `docker compose up --build`

## Train & Deploy the Fine-Tuned Model on Your Own GPU

No Colab needed: this works on a 4 GB laptop GPU (tested on an RTX 3050, Windows 11). The model is **Qwen2.5-Coder-1.5B-Instruct**, trained with QLoRA (4-bit NF4, LoRA r=16 on every projection, loss on assistant replies only).

```powershell
# one-time: training environment (CUDA PyTorch + transformers/peft/bitsandbytes)
py -3.13 -m venv .venv-train
.venv-train\Scripts\pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv-train\Scripts\pip install -r training\requirements-train.txt -r backend\requirements.txt

python scripts\export_sre_dataset.py --variants 12          # 432 chat records
.venv-train\Scripts\python training\train_local.py         # -> training\outputs\zeron-sre-lora
.venv-train\Scripts\python training\eval_local.py          # fine-tuned vs base on the held-out split

# deploy: GPU model server (:8001, OpenAI-compatible) + ZERON API/UI (:8000), opens the browser
powershell -ExecutionPolicy Bypass -File scripts\start_zeron.ps1
powershell -ExecutionPolicy Bypass -File scripts\start_zeron.ps1 -Stop
```

<!-- RESULTS -->

The **Model Lab** tab in the War-Room UI shows the loss curve, the eval comparison, live serving throughput, and a playground for sending prompts to the fine-tuned model. Inject a fault, and the **Live Agent Feed** streams each agent step as it happens, marking the steps answered by the fine-tuned model with ★.

## Using a Custom Colab / Ollama Fine-Tuned Model

ZERON can route agent calls to your own fine-tuned SRE model (for example Qwen2.5-Coder-3B or Llama-3.2-3B) through any OpenAI-compatible `/v1` endpoint, such as Ollama, vLLM, or a Colab ngrok tunnel.

**1. Export the training dataset.** The exporter builds it from the chaos scenarios, GraphRAG commits, postmortems and runbooks, real AST findings, and real Critic Verifier verdicts:

```bash
python scripts/export_sre_dataset.py            # -> data/zeron_sre_train.jsonl
python scripts/export_sre_dataset.py --variants 12 --seed 42 --output data/custom.jsonl
```

Each line is `{"messages": [system, user, assistant], "metadata": {task, tier, scenario}}`. The tasks are `log_triage` and `anomaly_classification` (fast tier), and `root_cause` and `critic_review` (reasoning tier). In every record the assistant turn is a JSON object.

**2. Fine-tune on Colab.** Open [`training/zeron_sre_finetune.ipynb`](training/zeron_sre_finetune.ipynb) in Colab (T4 GPU), upload the JSONL, and run all cells. It trains a LoRA adapter with Unsloth (loss on assistant replies only), scores a held-out split for JSON validity and key-field accuracy, and exports a `Q4_K_M` GGUF. You can serve the model two ways:

- **On your computer:** put the GGUF in `training/`, then run `ollama create zeron-sre-fast -f Modelfile.qwen` and the same command for `zeron-sre-reasoning`. Use [`Modelfile.llama3`](training/Modelfile.llama3) for Llama.
- **From Colab:** the last cells start Ollama inside Colab plus a free Cloudflare tunnel, and print a `https://....trycloudflare.com/v1` URL. Anyone with that URL can use the model, so keep it private.

The `runtime_*` records in the dataset are built with the same prompt functions the orchestrator uses ([`backend/app/agents/prompts.py`](backend/app/agents/prompts.py)), so the fine-tuned model sees the same prompts at runtime that it was trained on.

**3. Point ZERON at it** in `.env`:

```bash
LOCAL_LLM_BASE_URL=http://127.0.0.1:11434/v1      # or https://<id>.ngrok-free.app/v1
LOCAL_LLM_API_KEY=ollama
LOCAL_FAST_MODEL=zeron-sre-fast
LOCAL_REASONING_MODEL=zeron-sre-reasoning
```

Check the endpoint before starting ZERON:

```bash
python scripts/check_local_llm.py      # [OK] fast / reasoning, latency, JSON-reply check
```

When running under Docker Compose, use `LOCAL_LLM_BASE_URL=http://host.docker.internal:11434/v1` to reach Ollama on the host. Compose reads your `.env` if one exists.

When the model replies with JSON, the pipeline uses its summaries and root-cause text. A commit ID is accepted only if it was in the retrieved GraphRAG context, and AST line numbers always come from the real parse. A patch drafted by the model goes to the Critic Verifier on the first attempt; if the critic rejects it, the retry uses the reference patch from the matching commit. Approval always applies the known-good sandbox remediation.

Routing priority is `LOCAL_LLM_BASE_URL`, then `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`, then the deterministic offline engine. If the local endpoint can't be reached, ZERON falls back right away and skips the endpoint for 30s. Local calls are recorded at `$0.00` but still priced against the reasoning-tier baseline, so `model_router_savings_pct` in `GET /api/llmops/metrics` shows the savings. `GET /api/health` reports `llm_mode` as `local_ollama`, `live`, or `deterministic_offline`.

## API Routes

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/docs` | Interactive Swagger / OpenAPI documentation |
| `GET` | `/api/health` | System health, active chaos faults, sandbox probes, graph stats |
| `GET` | `/api/telemetry/live` | Live 2s rolling telemetry series, service snapshots, sandbox probes |
| `POST` | `/api/chaos/inject` | Inject fault (`bad_commit`, `memory_leak`, `db_pool_exhaustion`, `latency_spike`); `background: true` returns at once and streams the investigation over SSE |
| `POST` | `/api/sandbox/revert` | Revert applied sandbox remediations for clean demo re-runs |
| `GET` | `/api/incidents` | List all persisted incidents |
| `GET` | `/api/incidents/{id}` | Detailed incident report, AST findings, Critic verdict, diffs, evals |
| `GET` | `/api/incidents/{id}/stream` | Real-time SSE stream of agent node transitions & Critic retries |
| `POST` | `/api/incidents/{id}/approve` | HITL gate: execute reversible remediation, heal telemetry, save new postmortem |
| `GET` | `/api/graph` | Full NetworkX graph + blast-radius highlighting + RRF `search_hits` |
| `GET` | `/api/graph/query` | Hybrid GraphRAG search (`GET`) with RRF score breakdown |
| `POST` | `/api/graph/search` | Hybrid GraphRAG search (`POST`) returning `vector_score`, `bm25_score`, `graph_score`, `graph_hops`, `rrf_score` |
| `POST` | `/api/copilot/ask` | Multimodal text/voice Copilot with SQL Telemetry Inspector & GraphRAG tools |
| `GET` | `/api/llmops/metrics` | OTel spans, Model Router savings %, MTTD, Guardrail audit logs, latest eval |
| `POST` | `/api/llmops/run-eval` | Run automated 4-scenario benchmark eval suite & persist score report |
| `GET` | `/api/model/info` | Fine-tuned model card: training metadata, eval report, endpoint reachability, serving stats |
| `POST` | `/api/model/playground` | Send a prompt to the local fine-tuned model (`fast` / `reasoning` / `critic` system prompt) |

## Verification

```bash
pytest -v backend/tests/test_zeron.py
```
