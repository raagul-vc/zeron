# Contributing to ZERON

Thank you for contributing to **ZERON**!

## Local Development Setup

### Backend (FastAPI + Python 3.11+)
```bash
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```
Swagger API docs are served at `http://127.0.0.1:8000/docs`.

### Frontend (React + Vite)
```bash
cd frontend
npm install
npm run dev
```
The Vite dev server runs at `http://localhost:5173` and proxies `/api/*` to port `8000`.

## Running Tests & Benchmark Evals

Run the full pytest suite:
```bash
pytest -v
```

Run the live 4-scenario benchmark evaluation CLI:
```bash
python scripts/run_benchmark.py
```

## Guidelines
- Keep `sandbox/services/*.py` runnable and inspectable via Python's `ast` module.
- Every autonomous mitigation must pass `CriticVerifier` (citation grounding, `ast.parse()`, static safety scan) and `GuardrailsEngine` before human approval.
- Ensure all `pytest` checks and `npm run build` pass before opening a pull request.
