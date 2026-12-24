# models/

Trained, non-LLM artifacts loaded automatically by the backend when present (git-ignored):

| File | Produced by | Used by |
|------|-------------|---------|
| `anomaly_iforest.joblib` | `scripts/train_ml_models.py` or the Colab notebook | `MultivariateAnomalyDetector` (pretrained NAB IsolationForest; override with `ZERON_ANOMALY_MODEL`, `off` disables) |
| `graph_embeddings.npz` | same | `HybridGraphRAG` dense `semantic_score` (needs `backend/requirements-ml.txt`; override with `ZERON_GRAPH_EMBEDDINGS`) |
| `ml_models_report.json` | same | training metrics (committed for reference) |

`.joblib` files are pickles: only load artifacts you produced yourself.
