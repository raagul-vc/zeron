"""Fine-tune a ZERON SRE model locally (QLoRA, single consumer GPU, works on Windows).

Default: Qwen2.5-Coder-1.5B-Instruct in 4-bit NF4 + LoRA r=16 on all projections, loss on assistant
tokens only. Fits a 4 GB laptop GPU (RTX 3050) with gradient checkpointing.

Usage (training venv, see training/requirements-train.txt):
    python scripts/ingest_real_datasets.py               # real-data master corpus (or export_sre_dataset.py)
    python training/train_local.py --data data/zeron_sre_master_train.jsonl \
        --val-data data/zeron_sre_master_val.jsonl --epochs 2   # -> training/outputs/zeron-sre-lora
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_BASE = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def stratified_split(records: list[dict[str, Any]], val_frac: float, seed: int) -> tuple[list, list]:
    """Per (task, scenario) split so every task family is represented in validation."""
    rng = random.Random(seed)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(r["metadata"]["task"], r["metadata"]["scenario"])].append(r)
    train, val = [], []
    for key in sorted(groups):
        items = groups[key][:]
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_frac)) if len(items) >= 3 else 0
        val += items[:n_val]
        train += items[n_val:]
    rng.shuffle(train)
    return train, val


def encode(tokenizer, record: dict[str, Any], max_len: int) -> dict[str, list[int]] | None:
    msgs = record["messages"]
    prompt_text = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(msgs, tokenize=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("chat template prompt is not a prefix of the full conversation")
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(full_text[len(prompt_text):], add_special_tokens=False)["input_ids"]
    ids = prompt_ids + answer_ids
    if len(ids) > max_len:
        return None
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [-100] * len(prompt_ids) + answer_ids,
    }


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, rows: list[dict[str, list[int]]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, list[int]]:
        return self.rows[i]


def make_collator(pad_id: int):
    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        width = max(len(b["input_ids"]) for b in batch)
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        for b in batch:
            pad = width - len(b["input_ids"])
            out["input_ids"].append(b["input_ids"] + [pad_id] * pad)
            out["attention_mask"].append(b["attention_mask"] + [0] * pad)
            out["labels"].append(b["labels"] + [-100] * pad)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}

    return collate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--data", type=Path, default=ROOT_DIR / "data" / "zeron_sre_train.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT_DIR / "training" / "outputs" / "zeron-sre-lora")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--val-data", type=Path, default=None,
                    help="separate validation JSONL (e.g. data/zeron_sre_master_val.jsonl); skips the internal split")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    records = load_records(args.data)
    if args.val_data:
        train_recs, val_recs = records, load_records(args.val_data)
    else:
        train_recs, val_recs = stratified_split(records, args.val_frac, args.seed)
    with (args.out / "val.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in val_recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def encode_all(recs):
        rows = [encode(tokenizer, r, args.max_len) for r in recs]
        kept = [r for r in rows if r is not None]
        return kept, len(rows) - len(kept)

    train_rows, dropped_train = encode_all(train_recs)
    val_rows, dropped_val = encode_all(val_recs)
    lengths = [len(r["input_ids"]) for r in train_rows]
    print(f"train={len(train_rows)} val={len(val_rows)} dropped(train/val)={dropped_train}/{dropped_val} "
          f"max_tokens={max(lengths)} mean_tokens={sum(lengths) / len(lengths):.0f}")

    bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        ),
        dtype=compute_dtype,
        device_map={"": 0},
        attn_implementation="sdpa",
        # Hub kernels (liger) need triton, which has no Windows wheels; plain PyTorch paths work everywhere.
        use_kernels=False,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=args.rank * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.out / "checkpoints"),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=0.05,  # <1 = ratio of total steps (transformers 5)
            weight_decay=0.0,
            logging_steps=5,
            eval_strategy="epoch",
            # Per-epoch adapter snapshots only: serialising the paged 8-bit optimizer state
            # (optimizer.pt) can stall indefinitely on Windows/OneDrive folders.
            save_strategy="epoch",
            save_only_model=True,
            save_total_limit=1,
            bf16=bf16,
            fp16=not bf16,
            optim="paged_adamw_8bit",
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            report_to="none",
            seed=args.seed,
            dataloader_num_workers=0,
            remove_unused_columns=False,
        ),
        train_dataset=ListDataset(train_rows),
        eval_dataset=ListDataset(val_rows),
        data_collator=make_collator(tokenizer.pad_token_id),
    )

    t0 = time.time()
    result = trainer.train()
    final_eval = trainer.evaluate()
    elapsed = time.time() - t0

    model.save_pretrained(str(args.out))
    tokenizer.save_pretrained(str(args.out))
    log = [e for e in trainer.state.log_history if "loss" in e or "eval_loss" in e]
    meta = {
        "base_model": args.base,
        "dataset": str(args.data.relative_to(ROOT_DIR) if args.data.is_relative_to(ROOT_DIR) else args.data),
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "lora_rank": args.rank,
        "train_loss": round(result.training_loss, 4),
        "final_eval_loss": round(final_eval["eval_loss"], 4),
        "train_runtime_sec": round(elapsed, 1),
        "gpu": torch.cuda.get_device_name(0),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "log_history": log,
    }
    (args.out / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "log_history"}, indent=2))


if __name__ == "__main__":
    main()
