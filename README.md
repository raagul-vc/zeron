# ZERON — Enterprise Autonomous Multi-Agent AI SRE Platform

**ZERON** is a self-contained AI Systems Engineering backend & orchestrator for zero-downtime incident detection, AST-grounded root-cause localization, adversarial safety verification, hybrid GraphRAG retrieval, multimodal voice/text copilot triage, and human-in-the-loop self-healing.

<p align="center">
  <a href="https://zeron-9s54.onrender.com"><img alt="Live demo" src="https://img.shields.io/badge/live%20demo-zeron--9s54.onrender.com-06b6d4?style=for-the-badge&logo=render&logoColor=white"></a>
  <a href="https://zeron-9s54.onrender.com/docs"><img alt="API docs" src="https://img.shields.io/badge/API-Swagger%20docs-8b5cf6?style=for-the-badge&logo=swagger&logoColor=white"></a>
  <a href="https://github.com/raagul-vc/zeron/actions"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/raagul-vc/zeron/ci.yml?branch=main&style=for-the-badge&label=CI"></a>
</p>

**Live demo:** https://zeron-9s54.onrender.com · API docs: https://zeron-9s54.onrender.com/docs (free instance: the first visit after it has been idle takes about a minute to wake up)

![War Room: multi-agent pipeline, live agent feed and the AST-grounded patch gate](docs/screenshots/war-room.png)

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/graphrag.png" alt="GraphRAG explorer"><br><b>GraphRAG explorer</b>: blast-radius knowledge graph, hybrid RRF search with per-signal scores, node inspector</td>
    <td width="50%"><img src="docs/screenshots/real-datasets.png" alt="Real-dataset benchmarks"><br><b>Real-data benchmarks</b>: NAB anomaly detection (event-level F1) and Loghub template clustering</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/llmops.png" alt="LLMOps evals"><br><b>LLMOps</b>: MTTD, router savings, citation faithfulness, 4-scenario benchmark eval</td>
    <td width="50%"><img src="docs/screenshots/command-palette.png" alt="Command palette"><br><b>Command palette</b> (<kbd>Ctrl</kbd>+<kbd>K</kbd>): inject faults, approve, download postmortems, run evals; <kbd>1</kbd>–<kbd>4</kbd> switch tabs</td>
  </tr>
</table>

**Try it:** open the live demo → pick a scenario → **Inject Fault** → watch the agents stream in the War Room → **Approve & Heal** → download the postmortem.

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
   - Explicit **Reciprocal Rank Fusion (RRF)** combining `graph_score` (2-hop structural blast-radius distance), `bm25_score` (`k1=1.5, b=0.75`), and `semantic_score` (TF-IDF cosine similarity, or dense `BAAI/bge-small-en-v1.5` vectors from `models/graph_embeddings.npz` when `backend/requirements-ml.txt` is installed; falls back to TF-IDF automatically).

3. **Isolation Forest Anomaly ML & Log Compression (`backend/app/anomaly.py`)**
   - 2-second continuous background telemetry ticker across 6 microservices (`api-gateway`, `auth-service`, `checkout-service`, `orders-db`, `payment-worker`, `recommendation-worker`).
   - Multivariate anomaly detection using `scikit-learn` `IsolationForest` + rolling Z-score (`numpy`), paired with template-normalized TF-IDF agglomerative log clustering.
   - Optional **pretrained IsolationForest** (`models/anomaly_iforest.joblib`) trained on real NAB AWS CloudWatch data, applied to every KPI through scale-free window features.

4. **Runnable Chaos Sandbox & Live Self-Healing (`sandbox/services/`)**
   - Live runnable Python modules (`checkout_service.py`, `recommendation_worker.py`, `orders_api.py`, `payment_worker.py`, `auth_service.py`, `api_gateway.py`) with fault toggles and reversible code remediation on `/approve` (`POST /api/sandbox/revert` resets demos cleanly).

5. **Multimodal Voice Copilot (`backend/app/copilot.py`)**
   - `POST /api/copilot/ask` supports JSON and `multipart/form-data` audio uploads (`.webm` / `.wav`, recorded in the browser with `MediaRecorder`), transcribed by local `faster-whisper` or OpenAI Whisper, with the browser's Web Speech transcript as fallback. It combines a read-only **SQL Telemetry Inspector** tool and a **GraphRAG Lookup** tool.

6. **LLMOps Ledger & Automated Benchmark Evals (`backend/app/evals/runner.py`)**
   - Tracks OpenTelemetry-style spans (`trace_id`, `span_id`, `agent_node`, `model_tier`, `tokens_in`, `tokens_out`, `cost_usd`, `duration_ms`), Model Router cost savings %, and Guardrail audit events in SQLite (`zeron.db`).
   - `POST /api/llmops/run-eval` runs all 4 chaos scenarios end-to-end and scores Root-Cause Accuracy %, Citation Faithfulness/Precision %, Patch Syntax & Safety Pass Rate %, MTTD, and Router Savings %, plus the **real-dataset benchmark** below (NAB precision/recall/F1 and Loghub compression/purity).
   - `GET /api/incidents/{id}/postmortem.md` downloads a blameless postmortem: timeline, MTTD/MTTR, blast radius, AST culprit code, critic report, applied diff and citations.

## Real Datasets & Benchmarks

The scenario eval above runs on ZERON's own 4 built-in faults. To measure the detection layer on data it has
never seen, ZERON benchmarks it on public datasets:

| Dataset | What it tests | Licence |
| --- | --- | --- |
| [NAB](https://github.com/numenta/NAB) `realAWSCloudwatch` (17 series, labelled anomaly windows) | `MultivariateAnomalyDetector` — event-level precision / recall / F1 on 3 held-out series | AGPL-3.0 |
| [Loghub](https://github.com/logpai/loghub) `HDFS_2k`, `OpenStack_2k` (ground-truth templates) | `LogPatternClusterer` — compression ratio, purity, adjusted Rand index vs `EventId` | research use |
| [SWE-bench_Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite) (300 real Python bug fixes) | training data: bug localisation, unified `fix_diff`, critic review | MIT |

```bash
python scripts/ingest_real_datasets.py      # download (cached in data/datasets/), benchmark, build the master corpus
python scripts/train_ml_models.py           # pretrained NAB IsolationForest + bge-small graph embeddings -> models/
```

Datasets are downloaded at runtime into the git-ignored `data/datasets/` and never committed. Without network
access, `--offline` uses small deterministic fixtures, and every result is tagged `source: "real"` or `"fixture"`.

**Results on the real data** (RTX 3050 laptop, 2026-12-24):

| Detector on NAB held-out series | Precision | Recall | F1 |
| --- | --- | --- | --- |
| Rolling Z-score only | 0.119 | 0.667 | 0.202 |
| Z-score + live IsolationForest (default) | 0.217 | 0.667 | 0.328 |
| Z-score + live IF + **NAB-pretrained IF** | 0.236 | 0.667 | **0.348** |

| Loghub (2,000 lines each) | True templates | Clusters | Compression | Purity | ARI | Top anomaly cluster purity |
| --- | --- | --- | --- | --- | --- | --- |
| HDFS_2k | 14 | 77 | 96.2% | 0.999 | 0.918 | 1.000 |
| OpenStack_2k | 43 | 54 | 97.3% | 0.867 | 0.680 | 1.000 |

GraphRAG Recall@5 on 17 incident queries over the 28-node knowledge graph: the semantic channel alone improves
from 0.55 (TF-IDF) to 0.71 (bge-small), while full RRF retrieval scores 0.80 with TF-IDF and 0.78 with dense vectors.
On a graph this small, the graph and BM25 channels already do most of the work, so dense embeddings stay optional.

Running these benchmarks also found and fixed two real bugs: the live IsolationForest was being refit on every
telemetry tick once its window filled (now every 15 normal points; the test suite runs ~3x faster), and the
log-template masking missed HDFS block IDs and OpenStack instance UUIDs (HDFS went from 881 clusters to 77).

## 1-Command Startup & Swagger Docs

```bash
pip install -r backend/requirements.txt && uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

- **Swagger / OpenAPI Docs:** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/api/health
- **Docker Compose:** `docker compose up --build`
- **Docker Compose + Ollama** (serves the fine-tuned `zeron-sre-v2`):
  ```bash
  LOCAL_LLM_BASE_URL=http://ollama:11434/v1 docker compose --profile local-llm up --build
  docker compose exec ollama ollama create zeron-sre-v2 -f /zeron-models/Modelfile   # GGUF + Modelfile in training/export/
  ```

### Deploy for free (public HTTPS link)

The same Docker image runs on any container host; it listens on `$PORT` (default `8000`), seeds its SQLite
database and knowledge graph on start, and needs no API keys (deterministic offline mode at $0).

**Live demo: https://zeron-9s54.onrender.com** ([Swagger](https://zeron-9s54.onrender.com/docs) ·
[health](https://zeron-9s54.onrender.com/api/health)), deployed from this repository on Render's free plan.

**Render (free plan, recommended)**: in the Render dashboard choose **New → Blueprint** and pick this repository;
[`render.yaml`](render.yaml) builds the Dockerfile and health-checks `/api/health`. Free instances have no
persistent disk (incidents reset on restart) and sleep after ~15 minutes idle; the first request wakes them in about a
minute. The GitHub repo does not contain the trained model files, so the cloud detector runs without the pretrained
IsolationForest (Z-score + live IsolationForest only).

**Hugging Face Spaces** (Docker Spaces now need a PRO subscription):

```bash
pip install huggingface_hub
hf auth login                          # token with "write" scope from huggingface.co/settings/tokens
python scripts/deploy_hf_space.py      # creates <user>/zeron, uploads incl. models/, waits for the build
```

Verify any deployment end to end:

```bash
python scripts/verify_deployment.py https://zeron-9s54.onrender.com
```

Without the raw datasets, `POST /api/llmops/run-eval` reports the recorded real-data benchmark from
`models/real_benchmarks_published.json` (shown as *published real-data run* in the LLMOps tab) instead of fixture numbers.
`scripts/verify_deployment.py` checks `/`, `/docs`, `/api/health`, then injects `bad_commit`, approves it and confirms it healed.

## Train & Deploy the Fine-Tuned Model on Your Own GPU

No Colab needed: this works on a 4 GB laptop GPU (tested on an RTX 3050, Windows 11). The model is **Qwen2.5-Coder-1.5B-Instruct**, trained with QLoRA (4-bit NF4, LoRA r=16 on every projection, loss on assistant replies only).

```powershell
# one-time: training environment (CUDA PyTorch + transformers/peft/bitsandbytes)
py -3.13 -m venv .venv-train
.venv-train\Scripts\pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.venv-train\Scripts\pip install -r training\requirements-train.txt -r backend\requirements.txt

python scripts\ingest_real_datasets.py                    # real-data master corpus (1,044 records)
.venv-train\Scripts\python training\train_local.py --data data\zeron_sre_master_train.jsonl `
    --val-data data\zeron_sre_master_val.jsonl --epochs 2  # -> training\outputs\zeron-sre-lora
.venv-train\Scripts\python training\eval_local.py --per-task 6   # fine-tuned vs base on held-out samples

# deploy: GPU model server (:8001, OpenAI-compatible) + ZERON API/UI (:8000), opens the browser
powershell -ExecutionPolicy Bypass -File scripts\start_zeron.ps1
powershell -ExecutionPolicy Bypass -File scripts\start_zeron.ps1 -Stop
```

<!-- RESULTS -->

The **Model Lab** tab in the War-Room UI shows the loss curve, the eval comparison, live serving throughput, and a playground for sending prompts to the fine-tuned model. Inject a fault, and the **Live Agent Feed** streams each agent step as it happens, marking the steps answered by the fine-tuned model with ★.

## Colab Master Training Notebook

[`notebooks/ZERON_Master_Training.ipynb`](notebooks/ZERON_Master_Training.ipynb) trains all three learned components
on a free Colab T4 (*Runtime → Change runtime type → T4 GPU*, then *Run all*, about 45–70 min):

1. **Qwen2.5-Coder-3B-Instruct** QLoRA with Unsloth (r=16, alpha=32) on the real-data master corpus. It reports
   validation loss, JSON-schema validity, key-field accuracy and `ast.parse` accuracy of generated patches, then
   exports a `q4_k_m` GGUF and an Ollama `Modelfile` for **`zeron-sre-v2`**. An optional cell serves the model as an
   OpenAI-compatible `/v1` API through ngrok (needs an `NGROK_AUTHTOKEN` Colab secret).
2. **IsolationForest** + StandardScaler on NAB, with held-out precision / recall / F1 → `models/anomaly_iforest.joblib`.
3. **`BAAI/bge-small-en-v1.5`** graph embeddings with Recall@5 vs TF-IDF → `models/graph_embeddings.npz`.

The notebook clones this repo and runs `scripts/ingest_real_datasets.py` itself, so nothing needs uploading. It is
generated by `scripts/build_master_notebook.py`; CI checks that the two stay in sync.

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
| `GET` | `/api/incidents/{id}/postmortem.md` | Download a Markdown postmortem (`Content-Disposition: attachment`) |
| `GET` | `/api/incidents/{id}/stream` | Real-time SSE stream of agent node transitions & Critic retries |
| `POST` | `/api/incidents/{id}/approve` | HITL gate: execute reversible remediation, heal telemetry, save new postmortem |
| `GET` | `/api/graph` | Full NetworkX graph + blast-radius highlighting + RRF `search_hits` |
| `GET` | `/api/graph/query` | Hybrid GraphRAG search (`GET`) with RRF score breakdown |
| `POST` | `/api/graph/search` | Hybrid GraphRAG search (`POST`) returning `vector_score`, `bm25_score`, `graph_score`, `graph_hops`, `rrf_score` |
| `POST` | `/api/copilot/ask` | Multimodal text/voice Copilot with SQL Telemetry Inspector & GraphRAG tools |
| `GET` | `/api/llmops/metrics` | OTel spans, Model Router savings %, MTTD, Guardrail audit logs, latest eval |
| `POST` | `/api/llmops/run-eval` | Run the 4-scenario eval plus the NAB / Loghub real-dataset benchmark & persist the report |
| `GET` | `/api/model/info` | Fine-tuned model card: training metadata, eval report, endpoint reachability, serving stats |
| `POST` | `/api/model/playground` | Send a prompt to the local fine-tuned model (`fast` / `reasoning` / `critic` system prompt) |

## Verification

```bash
pytest -v                       # 27 tests, offline and hermetic (fixtures, no downloads), 0 warnings
cd frontend && npm run build    # type-check + production bundle
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) also runs the offline ingest, checks the notebook is up
to date, builds the Docker image and smoke-tests `/api/health`.
