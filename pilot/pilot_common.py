"""Shared constants and helpers for the Qwen3.5-0.8B shrink + edit pilot.

All dimensions are read from each checkpoint's config.json, so the same code runs on the
real model and on the tiny random model used by tests/make_tiny_model.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

BASE_REPO = "Qwen/Qwen3.5-0.8B"
BASE_REV = "2fc06364715b967f1860aea9cf38778875588b17"
EDIT_REPO = "RikiyaT/Qwen3.5-0.8B-weight-space-programming"
EDIT_REV = "d1671a178705bcab7644806d23c535517f35723b"
EDITED_LAYERS = (15, 19)

LM_PREFIX = "model.language_model."
EMBED_KEY = LM_PREFIX + "embed_tokens.weight"
WEIGHTS_FILE = "model.safetensors"
# Files copied unchanged into every arm (tokenizer files are handled separately).
PASSTHROUGH_FILES = ("chat_template.jinja", "preprocessor_config.json",
                     "video_preprocessor_config.json", "LICENSE")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")

# Decoding presets. C3 = model-card non-thinking (primary). C1 = the original study's thinking setting.
PRESETS = {
    "c3": dict(thinking=False, temperature=1.0, top_p=1.0, top_k=20, presence_penalty=2.0, max_tokens=32768),
    "c1": dict(thinking=True, temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=32768),
    "facts": dict(thinking=False, temperature=1.0, top_p=1.0, top_k=20, presence_penalty=2.0, max_tokens=256),
    # Width test generation check (harness v6 addendum): greedy, thinking off, 384 new tokens, on data/gen24.jsonl.
    "g384": dict(thinking=False, temperature=0.0, top_p=1.0, top_k=20, presence_penalty=0.0, max_tokens=384),
}
MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
FACT_SUFFIX = "\nAnswer with only the answer, no explanation."


def work_dir() -> Path:
    """Large intermediate files (checkpoints, arms). On Kaggle set PILOT_WORK=/tmp/pilot."""
    p = Path(os.environ.get("PILOT_WORK", "work"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir() -> Path:
    """Small outputs worth keeping. On Kaggle set PILOT_RESULTS=/kaggle/working/results."""
    p = Path(os.environ.get("PILOT_RESULTS", "results"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def mlp_key(layer: int, proj: str) -> str:
    return f"{LM_PREFIX}layers.{layer}.mlp.{proj}_proj.weight"


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj, indent=1):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)
        f.write("\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256_file(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def text_config(cfg: dict) -> dict:
    return cfg.get("text_config", cfg)


def model_dims(ckpt_dir) -> dict:
    tc = text_config(read_json(Path(ckpt_dir) / "config.json"))
    return dict(layers=tc["num_hidden_layers"], hidden=tc["hidden_size"],
                inter=tc["intermediate_size"], vocab=tc["vocab_size"])


def weights_path(ckpt_dir) -> Path:
    d = Path(ckpt_dir)
    if (d / WEIGHTS_FILE).exists():
        return d / WEIGHTS_FILE
    shards = sorted(d.glob("model*.safetensors"))
    if len(shards) != 1:
        raise FileNotFoundError(f"expected one safetensors file in {d}, found {shards}")
    return shards[0]


def load_state(ckpt_dir):
    from safetensors.torch import load_file
    return load_file(str(weights_path(ckpt_dir)))


def save_state(state: dict, out_dir):
    from safetensors.torch import save_file
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(out / WEIGHTS_FILE), metadata={"format": "pt"})


def copy_passthrough(src_dir, out_dir, include_tokenizer=True):
    src, out = Path(src_dir), Path(out_dir)
    names = list(PASSTHROUGH_FILES) + (list(TOKENIZER_FILES) if include_tokenizer else [])
    for name in names:
        if (src / name).exists():
            shutil.copy2(src / name, out / name)


def param_counts(state: dict, cfg: dict) -> dict:
    """Unique stored parameters and BF16-equivalent bytes. Tied lm_head is counted once (there is no lm_head key)."""
    text = {k: v for k, v in state.items() if k.startswith(LM_PREFIX)}
    n_text = sum(v.numel() for v in text.values())
    n_emb = state[EMBED_KEY].numel() if EMBED_KEY in state else 0
    n_mlp = sum(v.numel() for k, v in text.items() if ".mlp." in k)
    n_all = sum(v.numel() for v in state.values())
    stored_text_bytes = sum(v.numel() * v.element_size() for v in text.values())
    tc = text_config(cfg)
    return dict(
        text_params=n_text, text_params_excl_embedding=n_text - n_emb, embedding_params=n_emb,
        mlp_params=n_mlp, all_params_incl_vision=n_all, text_stored_bytes=stored_text_bytes,
        intermediate_size=tc["intermediate_size"], vocab_rows=tc["vocab_size"],
        tie_word_embeddings=bool(cfg.get("tie_word_embeddings", tc.get("tie_word_embeddings", False))),
        has_lm_head_key=any(k.endswith("lm_head.weight") for k in state),
        mtp_tensors=sum(1 for k in state if k.startswith("mtp.")),
    )


def load_model(path, dtype="float32", device="cpu"):
    """Load a Qwen3.5 checkpoint with transformers; tries the specific class first."""
    import torch
    import transformers
    torch_dtype = getattr(torch, dtype)
    last = None
    for name in ("Qwen3_5ForConditionalGeneration", "AutoModelForImageTextToText", "AutoModelForCausalLM"):
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(str(path), dtype=torch_dtype)
            return model.to(device).eval()
        except Exception as e:  # noqa: BLE001 - try the next loader
            last = e
    raise RuntimeError(f"could not load {path}: {last}")


def load_tokenizer(path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path))


def chat_prompt(tokenizer, user_text: str, thinking: bool) -> str:
    return tokenizer.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=thinking)


def down_proj_modules(model) -> dict:
    pat = re.compile(r".*language_model\.layers\.(\d+)\.mlp\.down_proj$")
    found = {int(m.group(1)): mod for name, mod in model.named_modules() if (m := pat.match(name))}
    if not found:
        raise RuntimeError("no language_model.layers.N.mlp.down_proj modules found")
    return found


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1]
    return text
