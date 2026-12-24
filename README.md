<h1 align="center">⚡ ZERON</h1>

<p align="center"><b>Autonomous AI SRE</b>: detects incidents, finds the root cause in code, and heals them with your approval.</p>

<p align="center">
  <a href="https://zeron-9s54.onrender.com"><img alt="Live demo" src="https://img.shields.io/badge/live%20demo-open-06b6d4?style=for-the-badge&logo=render&logoColor=white"></a>
  <a href="https://zeron-9s54.onrender.com/docs"><img alt="API docs" src="https://img.shields.io/badge/API-docs-8b5cf6?style=for-the-badge&logo=swagger&logoColor=white"></a>
  <a href="https://github.com/raagul-vc/zeron/actions"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/raagul-vc/zeron/ci.yml?branch=main&style=for-the-badge&label=CI"></a>
</p>

![ZERON War Room](docs/screenshots/war-room.png)

## How it works

**Inject a fault → agents investigate → critic verifies the fix → you approve → it self-heals and learns.**

- 🔍 **Detect**: IsolationForest + Z-score on live telemetry, log template clustering
- 🧠 **Diagnose**: multi-agent pipeline; reads the real Python AST to pinpoint the bad commit and line
- 🕸️ **Retrieve**: hybrid GraphRAG (graph + BM25 + semantic, fused with RRF) over services, commits, postmortems
- 🛡️ **Verify**: critic agent checks citations, `ast.parse`, and unsafe patterns before any patch
- ✅ **Heal**: human-in-the-loop approval, reversible patch, auto-written postmortem
- 📊 **Measure**: OTel-style spans, cost savings, and benchmark evals on real datasets

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/graphrag.png" alt="GraphRAG explorer"><p align="center">Knowledge graph + hybrid search</p></td>
    <td width="50%"><img src="docs/screenshots/real-datasets.png" alt="Real-data benchmarks"><p align="center">Benchmarks on real NAB &amp; Loghub data</p></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/llmops.png" alt="LLMOps"><p align="center">LLMOps evals</p></td>
    <td width="50%"><img src="docs/screenshots/command-palette.png" alt="Command palette"><p align="center">Command palette (<kbd>Ctrl</kbd>+<kbd>K</kbd>)</p></td>
  </tr>
</table>

## Results

| Benchmark | Result |
| --- | --- |
| Built-in chaos scenarios (4) | 100% root-cause accuracy, 100% patch safety |
| NAB anomaly detection (held-out) | F1 **0.348** (Z-score alone: 0.202) |
| Loghub log clustering | **96–97%** compression, purity 0.87–0.999 |
| GraphRAG Recall@5 | **0.80** (hybrid RRF) |
| Fine-tuned Qwen2.5-Coder-1.5B (QLoRA) | val loss **0.063** |

**Fine-tuned vs base model** (61 held-out samples, [report](training/reports/eval_report.json)):

| | Base | Fine-tuned |
| --- | --- | --- |
| Valid JSON replies | 93.4% | **98.4%** |
| Correct key fields | 52.5% | **82.0%** |

## Quick start

```bash
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --port 8000      # UI + API at http://127.0.0.1:8000
```

Or `docker compose up --build`. No API keys needed: it runs fully offline by default.

**Try it:** pick a scenario → **Inject Fault** → watch the agents → **Approve & Heal** → download the postmortem.

## Tech stack

FastAPI · React + Vite · NetworkX · scikit-learn · SQLite · SSE · PyTorch / PEFT (QLoRA) · Docker · Render

<details>
<summary><b>Architecture</b></summary>

```mermaid
flowchart LR
    UI["React War Room"] <-->|REST + SSE| API["FastAPI"]
    Chaos["Chaos injector"] --> Sandbox["Python sandbox services"]
    Sandbox --> ML["Anomaly ML + log clustering"]
    ML --> Orch["Agents: telemetry + code archaeologist"]
    Orch --> Strat["Mitigation strategist"]
    Strat --> Critic["Critic verifier"]
    Critic -->|retry| Strat
    Critic --> Gate["Guardrail gate"]
    Gate -->|approve| Heal["Patch + postmortem"]
    Orch <--> Graph["Hybrid GraphRAG"]
```

</details>

<details>
<summary><b>Real datasets</b></summary>

| Dataset | Used for |
| --- | --- |
| [NAB](https://github.com/numenta/NAB) realAWSCloudwatch | anomaly detection precision / recall / F1 |
| [Loghub](https://github.com/logpai/loghub) HDFS, OpenStack | log clustering vs ground-truth templates |
| [SWE-bench Lite](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Lite) | training data for bug localisation and fixes |

```bash
python scripts/ingest_real_datasets.py   # download + benchmark + build training corpus
python scripts/train_ml_models.py        # pretrained IsolationForest + graph embeddings
```

Datasets download into the git-ignored `data/datasets/`; `--offline` uses small fixtures.

</details>

<details>
<summary><b>Fine-tune your own model</b></summary>

Works on a 4 GB laptop GPU (tested on RTX 3050):

```powershell
.venv-train\Scripts\python training\train_local.py --data data\zeron_sre_master_train.jsonl --val-data data\zeron_sre_master_val.jsonl --epochs 2
.venv-train\Scripts\python training\eval_local.py --per-task 6
powershell -ExecutionPolicy Bypass -File scripts\start_zeron.ps1   # model server + ZERON
```

Or use the Colab notebook [`notebooks/ZERON_Master_Training.ipynb`](notebooks/ZERON_Master_Training.ipynb) (free T4).
To use any OpenAI-compatible model (Ollama, vLLM), set `LOCAL_LLM_BASE_URL` in `.env`.

</details>

<details>
<summary><b>Deploy</b></summary>

Render free plan: **New → Blueprint** → pick this repo ([`render.yaml`](render.yaml)). Then check it:

```bash
python scripts/verify_deployment.py https://zeron-9s54.onrender.com
```

The free instance sleeps when idle; the first visit takes about a minute.

</details>

<details>
<summary><b>API</b></summary>

| Method | Endpoint | What it does |
| --- | --- | --- |
| `POST` | `/api/chaos/inject` | Inject a fault |
| `GET` | `/api/incidents/{id}/stream` | Live agent events (SSE) |
| `POST` | `/api/incidents/{id}/approve` | Approve and heal |
| `GET` | `/api/incidents/{id}/postmortem.md` | Download postmortem |
| `POST` | `/api/graph/search` | Hybrid GraphRAG search |
| `POST` | `/api/copilot/ask` | Text / voice copilot |
| `POST` | `/api/llmops/run-eval` | Run benchmark eval |

Full list: [`/docs`](https://zeron-9s54.onrender.com/docs).

</details>

<details>
<summary><b>Tests</b></summary>

```bash
pytest -v                      # 28 offline tests
cd frontend && npm run build
```

</details>
