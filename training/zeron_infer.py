"""Shared inference loader for the ZERON fine-tuned model (evaluation + OpenAI-compatible server)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ADAPTER = ROOT_DIR / "training" / "outputs" / "zeron-sre-lora"


class ZeronModel:
    """Base model (+ optional LoRA adapter). `precision`: "4bit" (lowest VRAM) or "fp16" (merged, fastest)."""

    def __init__(self, base: str, adapter: Optional[Path] = None, precision: str = "4bit") -> None:
        self.base = base
        self.adapter = Path(adapter) if adapter else None
        self.precision = precision
        self._lock = threading.Lock()
        tok_src = str(self.adapter) if self.adapter and (self.adapter / "tokenizer_config.json").exists() else base
        self.tokenizer = AutoTokenizer.from_pretrained(tok_src)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs: dict[str, Any] = {
            "dtype": dtype,
            "device_map": {"": 0},
            "attn_implementation": "sdpa",
            "use_kernels": False,  # hub kernels need triton (no Windows wheels)
        }
        if precision == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        model = AutoModelForCausalLM.from_pretrained(base, **kwargs)
        if self.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(self.adapter))
            if precision != "4bit":
                model = model.merge_and_unload()
        model.eval()
        self.model = model

    @torch.inference_mode()
    def chat(self, messages: list[dict[str, str]], max_new_tokens: int = 900, temperature: float = 0.0) -> dict[str, Any]:
        """Greedy (or sampled) completion; serialized because one consumer GPU serves all requests."""
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature and temperature > 0.05:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)
        with self._lock:
            t0 = time.perf_counter()
            out = self.model.generate(**enc, **gen_kwargs)
            elapsed = time.perf_counter() - t0
        new_tokens = out[0][enc["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return {
            "text": text.strip(),
            "prompt_tokens": int(enc["input_ids"].shape[1]),
            "completion_tokens": int(new_tokens.shape[0]),
            "seconds": round(elapsed, 3),
        }
