"""Generate notebooks/ZERON_Master_Training.ipynb (Colab T4).

    python scripts/build_master_notebook.py [--output notebooks/ZERON_Master_Training.ipynb]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
cells: list[dict] = []


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text: str) -> None:
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# ZERON — Master Training Notebook (Colab T4)

Trains all three of ZERON's learned components on **real public data**:

| # | Model | Data | Output |
|---|-------|------|--------|
| 1 | **Qwen2.5-Coder-3B-Instruct** QLoRA (Unsloth, r=16, alpha=32) | master SRE corpus: Loghub logs, NAB CloudWatch windows, SWE-bench_Lite bug-fix diffs, critic reviews + ZERON scenarios | GGUF `q4_k_m` + Ollama model **`zeron-sre-v2`** |
| 2 | **IsolationForest** + StandardScaler | NAB `realAWSCloudwatch` (held-out evaluation on 3 series) | `models/anomaly_iforest.joblib` |
| 3 | **BAAI/bge-small-en-v1.5** embeddings | ZERON knowledge graph nodes | `models/graph_embeddings.npz` + Recall@5 vs TF-IDF |

**Before you start:** *Runtime → Change runtime type → T4 GPU*. Total time ≈ 45–70 min (mostly model 1).

Licences: NAB data is AGPL-3.0, Loghub is for research use, SWE-bench is MIT. The notebook downloads them
at runtime; nothing is redistributed.
""")

md("## 0. Settings")
code("""
REPO_URL = "https://github.com/raagul-vc/zeron.git"   # or your fork
BASE_MODEL = "unsloth/Qwen2.5-Coder-3B-Instruct"
OLLAMA_MODEL_NAME = "zeron-sre-v2"
MAX_SEQ_LENGTH = 4096
LORA_R = 16              # LoRA rank
LORA_ALPHA = 32          # LoRA alpha (2x rank)
EPOCHS = 2
LEARNING_RATE = 2e-4
GGUF_QUANT = "q4_k_m"
EVAL_LIMIT = 80          # held-out samples to generate for JSON/AST accuracy (generation is the slow part)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
SEED = 7
""")

md("## 1. Install")
code("""
%%capture
!pip install -q unsloth
!pip install -q --upgrade trl peft datasets
!pip install -q sentence-transformers scikit-learn joblib pyngrok
""")

md("""
## 2. Get ZERON and build the real-data corpus

Clones the repo and runs `scripts/ingest_real_datasets.py`, which downloads NAB, Loghub and SWE-bench_Lite
(cached under `data/datasets/`), benchmarks ZERON's detectors on them, and writes the master corpus
`data/zeron_sre_master_train.jsonl` / `data/zeron_sre_master_val.jsonl` (85/15 stratified split).
If downloads fail, it falls back to deterministic fixtures and says so (`source: "fixture"`).
""")
code("""
import os, sys, json
if not os.path.exists("/content/zeron"):
    !git clone --depth 1 {REPO_URL} /content/zeron
%cd /content/zeron
!pip install -q -r backend/requirements.txt
!python scripts/ingest_real_datasets.py
sys.path.insert(0, "/content/zeron")
TRAIN_PATH = "data/zeron_sre_master_train.jsonl"
VAL_PATH = "data/zeron_sre_master_val.jsonl"
print(json.load(open("data/datasets/ingest_summary.json"))["corpus"])
""")

md("# Model 1 — Qwen2.5-Coder-3B QLoRA (Unsloth)")
code("""
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL, max_seq_length=MAX_SEQ_LENGTH, load_in_4bit=True,
)
model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",
    random_state=SEED,
)
""")
code("""
from datasets import load_dataset

raw = load_dataset("json", data_files={"train": TRAIN_PATH, "validation": VAL_PATH})
raw = raw.map(lambda r: {"task": r["metadata"]["task"]})

def to_text(batch):
    return {"text": [tokenizer.apply_chat_template(m, tokenize=False) for m in batch["messages"]]}

train_text = raw["train"].map(to_text, batched=True)
val_text = raw["validation"].map(to_text, batched=True)
lengths = [len(tokenizer(t).input_ids) for t in train_text["text"]]
too_long = sum(n > MAX_SEQ_LENGTH for n in lengths)
print(f"train={len(train_text)} val={len(val_text)} max_tokens={max(lengths)} truncated={too_long}")
""")
code("""
from trl import SFTConfig, SFTTrainer
from unsloth.chat_templates import train_on_responses_only

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_text,
    eval_dataset=val_text,
    args=SFTConfig(
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=10,
        eval_strategy="epoch",
        optim="adamw_8bit",
        weight_decay=0.01,
        seed=SEED,
        output_dir="outputs",
        report_to="none",
    ),
)
# Loss only on assistant replies (Qwen chat markers)
trainer = train_on_responses_only(trainer, instruction_part="<|im_start|>user\\n",
                                  response_part="<|im_start|>assistant\\n")
stats = trainer.train()
val_metrics = trainer.evaluate()
print("train_loss", round(stats.training_loss, 4), "val_loss", round(val_metrics["eval_loss"], 4))
""")

md("""
### Held-out evaluation: JSON schema validity and `ast.parse` patch accuracy

* **JSON schema** — the reply is one JSON object containing every key of the reference answer.
* **Key field** — the decisive field matches (service, commit, file, verdict, anomaly flag ...).
* **ast.parse** — for answers with a `fix_diff`, the added lines (dedented) parse as Python.
""")
code("""
import ast, re, textwrap
from collections import defaultdict
FastLanguageModel.for_inference(model)

def parse_json(text):
    m = re.search(r"```(?:json)?\\s*(.*?)```", text, re.S)
    cands = [m.group(1)] if m else []
    s, e = text.find("{"), text.rfind("}")
    if 0 <= s < e:
        cands.append(text[s:e + 1])
    for c in cands:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return None

def patch_parses(diff):
    added = [ln[1:] for ln in (diff or "").splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    try:
        ast.parse(textwrap.dedent("\\n".join(added)))
        return True
    except SyntaxError:
        return False

KEY_FIELDS = {
    "log_triage": "service", "real_log_triage": "level", "real_log_burst_summary": "cluster_count",
    "anomaly_classification": "root_service", "real_anomaly_window": "is_anomalous",
    "root_cause": "suspected_commit_id", "real_bug_localization_fix": "file_path",
    "critic_review": "passed", "real_critic_review": "passed",
    "runtime_telemetry": "suspected_root_service", "runtime_code_archaeologist": "suspected_commit_id",
}

val_rows = list(raw["validation"].shuffle(seed=SEED).select(range(min(EVAL_LIMIT, len(raw["validation"])))))
score = defaultdict(lambda: {"n": 0, "json": 0, "schema": 0, "key": 0, "ast_n": 0, "ast_ok": 0})
for row in val_rows:
    target = json.loads(row["messages"][2]["content"])
    ids = tokenizer.apply_chat_template(row["messages"][:2], add_generation_prompt=True,
                                        return_tensors="pt").to("cuda")
    out = model.generate(input_ids=ids, max_new_tokens=900, do_sample=False)
    pred = parse_json(tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True))
    s = score[row["task"]]
    s["n"] += 1
    s["json"] += pred is not None
    s["schema"] += pred is not None and set(target) <= set(pred)
    key = KEY_FIELDS.get(row["task"])
    s["key"] += pred is not None and (key is None or pred.get(key) == target.get(key))
    if "fix_diff" in target:
        s["ast_n"] += 1
        s["ast_ok"] += pred is not None and patch_parses(pred.get("fix_diff"))

tot = defaultdict(int)
for task, s in sorted(score.items()):
    for k, v in s.items():
        tot[k] += v
    ast_txt = f" ast.parse={s['ast_ok']}/{s['ast_n']}" if s["ast_n"] else ""
    print(f"{task:<30} n={s['n']:<3} json={s['json']/s['n']:.0%} schema={s['schema']/s['n']:.0%} "
          f"key={s['key']/s['n']:.0%}{ast_txt}")
EVAL_REPORT = {
    "val_loss": round(val_metrics["eval_loss"], 4),
    "json_valid": round(tot["json"] / tot["n"], 4),
    "schema_valid": round(tot["schema"] / tot["n"], 4),
    "key_field_accuracy": round(tot["key"] / tot["n"], 4),
    "ast_parse_accuracy": round(tot["ast_ok"] / tot["ast_n"], 4) if tot["ast_n"] else None,
    "samples": tot["n"],
}
print(EVAL_REPORT)
""")

md("### Export GGUF (`q4_k_m`) and the Ollama Modelfile for `zeron-sre-v2`")
code('''
import glob, os, shutil
model.save_pretrained_gguf("zeron-sre-gguf", tokenizer, quantization_method=GGUF_QUANT)
gguf = sorted(glob.glob("zeron-sre-gguf*/**/*.gguf", recursive=True) + glob.glob("zeron-sre-gguf*.gguf"),
              key=os.path.getsize)[-1]
os.makedirs("export", exist_ok=True)
GGUF_NAME = f"{OLLAMA_MODEL_NAME}.{GGUF_QUANT.upper()}.gguf"
shutil.copy(gguf, f"export/{GGUF_NAME}")

TEMPLATE = '{{- range .Messages }}<|im_start|>{{ .Role }}\\n{{ .Content }}<|im_end|>\\n{{ end }}<|im_start|>assistant\\n'
with open("export/Modelfile", "w") as f:
    f.write(f"FROM ./{GGUF_NAME}\\n")
    f.write(f'TEMPLATE """{TEMPLATE}"""\\n')
    f.write('SYSTEM """You are ZERON, an autonomous SRE AI agent. Respond with a single JSON object only."""\\n')
    f.write("PARAMETER temperature 0.1\\nPARAMETER num_ctx 4096\\n")
    f.write('PARAMETER stop "<|im_start|>"\\nPARAMETER stop "<|im_end|>"\\n')
json.dump(EVAL_REPORT, open("export/llm_eval_report.json", "w"), indent=2)
print(f"export/{GGUF_NAME}", f"{os.path.getsize('export/' + GGUF_NAME) / 1e9:.2f} GB")
print(f"On your machine:  ollama create {OLLAMA_MODEL_NAME} -f Modelfile   (in the folder with the GGUF)")
''')

md("""
### (Optional) Serve the fine-tuned model from Colab as an OpenAI-compatible `/v1` API

Runs a small FastAPI server around the in-memory model and exposes it with an **ngrok** tunnel.
Needs a free ngrok authtoken (put it in Colab *Secrets* as `NGROK_AUTHTOKEN`). Then set
`LOCAL_LLM_BASE_URL=<printed url>/v1` in ZERON's `.env`.

The URL is public while the runtime is up: anyone who has it can use your model. Stop the runtime when done.
""")
code('''
import threading, time, uuid
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from pyngrok import ngrok

class ChatRequest(BaseModel):
    model: str = OLLAMA_MODEL_NAME
    messages: list[dict]
    max_tokens: int = 900
    temperature: float = 0.0

api = FastAPI()
_gen_lock = threading.Lock()

@api.get("/v1/models")
def list_models():
    return {"object": "list", "data": [{"id": m, "object": "model"} for m in
                                       (OLLAMA_MODEL_NAME, "zeron-sre-fast", "zeron-sre-reasoning")]}

@api.post("/v1/chat/completions")
def chat(req: ChatRequest):
    ids = tokenizer.apply_chat_template(req.messages, add_generation_prompt=True, return_tensors="pt").to("cuda")
    with _gen_lock:
        out = model.generate(input_ids=ids, max_new_tokens=req.max_tokens, do_sample=False)
    new = out[0][ids.shape[1]:]
    text = tokenizer.decode(new, skip_special_tokens=True)
    return {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
            "model": req.model, "choices": [{"index": 0, "finish_reason": "stop",
                                             "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": int(ids.shape[1]), "completion_tokens": int(len(new)),
                      "total_tokens": int(ids.shape[1] + len(new))}}

threading.Thread(target=lambda: uvicorn.run(api, host="0.0.0.0", port=8001, log_level="warning"),
                 daemon=True).start()
try:
    from google.colab import userdata
    ngrok.set_auth_token(userdata.get("NGROK_AUTHTOKEN"))
except Exception as exc:
    print("Add NGROK_AUTHTOKEN to Colab Secrets first:", exc)
public_url = ngrok.connect(8001, "http").public_url
print(f"LOCAL_LLM_BASE_URL={public_url}/v1")
''')

md("""
# Model 2 — IsolationForest anomaly model on NAB

Scale-free window features (`univariate_window_features`, the exact function ZERON runs live) over the NAB
`realAWSCloudwatch` series. Trained only on **normal** points of the 14 non-evaluation series; the contamination rate
is tuned on those series' own labels; Precision / Recall / F1 are then reported on the 3 held-out series by
streaming them through ZERON's full `MultivariateAnomalyDetector`.
""")
code("""
import joblib, numpy as np
from datetime import datetime, timezone
from sklearn import __version__ as sk_version
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from backend.app.anomaly import ANOMALY_FEATURE_NAMES, ANOMALY_FEATURE_VERSION
from backend.app.evals.real_benchmarks import DATASETS_DIR, NAB_EVAL_FILES, _prf, run_real_benchmarks, score_events
from scripts.train_ml_models import WINDOW, series_features, training_series

series = training_series()
per = [(s, *series_features(s)) for s in series]
normal = np.vstack([f[~m] for _, f, m in per])
print(f"{len(series)} training series ({series[0].source}), {len(normal)} normal windows")

best = None
for contamination in (0.005, 0.01, 0.02, 0.04):
    pipe = make_pipeline(StandardScaler(), IsolationForest(n_estimators=200, contamination=contamination,
                                                           random_state=42, n_jobs=-1)).fit(normal)
    tp = ev = hit = win = 0
    for s, f, _ in per:
        c = score_events((np.where(pipe.decision_function(f) < 0)[0] + WINDOW).tolist(), s.windows, len(s.values))
        tp, ev, hit, win = tp + c["true_positive_events"], ev + c["events"], hit + c["windows_detected"], win + c["windows"]
    m = _prf(tp, ev, hit, win)
    print(f"contamination={contamination:<6} train P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
    if best is None or m["f1"] > best[2]["f1"]:
        best = (contamination, pipe, m)

os.makedirs("models", exist_ok=True)
joblib.dump({"feature_version": ANOMALY_FEATURE_VERSION, "feature_names": ANOMALY_FEATURE_NAMES, "window": WINDOW,
             "pipeline": best[1], "contamination": best[0], "train_metrics": best[2],
             "trained_on": [s.name for s in series], "held_out": [os.path.basename(r)[:-4] for r in NAB_EVAL_FILES],
             "source": series[0].source, "sklearn_version": sk_version,
             "created_at": datetime.now(timezone.utc).isoformat()}, "models/anomaly_iforest.joblib")

held_out = run_real_benchmarks(DATASETS_DIR, "models/anomaly_iforest.joblib", use_cache=False)
for variant, m in held_out["nab"]["aggregate"].items():
    print(f"held-out {variant:<32} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
""")

md("""
# Model 3 — Dense GraphRAG embeddings (`BAAI/bge-small-en-v1.5`)

Embeds every knowledge-graph node, saves `models/graph_embeddings.npz` (ZERON's `HybridGraphRAG` uses it for
`semantic_score` automatically when present), and compares **Recall@5** of dense vs TF-IDF retrieval on incident
queries — both for the semantic channel alone and for the full graph + BM25 + semantic RRF pipeline.
""")
code("""
from pathlib import Path
from scripts.train_ml_models import EMBED_MODEL as SCRIPT_EMBED_MODEL, build_embeddings

assert SCRIPT_EMBED_MODEL == EMBED_MODEL
emb_report = build_embeddings(Path("models/graph_embeddings.npz"))
""")
code("""
print("Recall@5:")
for k, v in emb_report["recall_at_5"].items():
    print(f"  {k:<16} {v:.3f}")
""")

md("## Download everything")
code("""
!cp models/anomaly_iforest.joblib models/graph_embeddings.npz export/ 2>/dev/null; ls -la export
!cd export && zip -q -r ../zeron_models.zip . && cd ..
from google.colab import files
files.download("zeron_models.zip")
""")

md("""
## Use the models in ZERON (on your machine)

```bash
unzip zeron_models.zip -d zeron_models
cp zeron_models/anomaly_iforest.joblib zeron_models/graph_embeddings.npz models/
cd zeron_models && ollama create zeron-sre-v2 -f Modelfile && cd ..
```
`.env`:
```
LOCAL_LLM_BASE_URL=http://127.0.0.1:11434/v1
LOCAL_FAST_MODEL=zeron-sre-v2
LOCAL_REASONING_MODEL=zeron-sre-v2
```
Dense GraphRAG needs `pip install -r backend/requirements-ml.txt`; without it ZERON falls back to TF-IDF.
Then `python scripts/check_local_llm.py` and start ZERON. The LLMOps tab → *Run Eval* shows the NAB / Loghub
benchmark next to the 4-scenario eval.
""")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, default=ROOT_DIR / "notebooks" / "ZERON_Master_Training.ipynb")
    args = ap.parse_args()
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    print(f"{args.output} ({len(cells)} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
