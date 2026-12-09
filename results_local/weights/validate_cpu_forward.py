"""Check qwen35_cpu.py against the GPU activity key (pilot/16_activity_key.py, transformers on a T4, fp32).

Same model (models/base = the 'dense' arm, Qwen3.5-0.8B), same 64 key documents (width_docs.jsonl, rebuilt with
width_docs_local.py), same truncation (256 tokens, no special tokens). Compares token counts per domain and, per
layer, the per-neuron mean |post-SwiGLU| (Pearson and Spearman with the GPU values, largest relative difference).
    python validate_cpu_forward.py <width_docs.jsonl> <GPU activity_key.pt>
Writes validate_cpu_forward.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from cohort import M
from key_screen_cpu import keys_2b
from qwen35_cpu import Qwen35

HERE = Path(__file__).parent


def main():
    docs_path, gpu_path = sys.argv[1:3]
    gpu = torch.load(gpu_path)
    rows = [json.loads(x) for x in open(docs_path, encoding="utf-8")]
    rows = [r for r in rows if r["split"] == "key"]
    tok = AutoTokenizer.from_pretrained(str(M / "base"))
    model = Qwen35(M / "base")
    domains = gpu["domains"]
    by = {d: [tok(r["text"], add_special_tokens=False)["input_ids"][:256] for r in rows if r["domain"] == d]
          for d in domains}
    K = {d: keys_2b(model, by[d]) for d in domains}
    tokens = [K[d]["tokens"] for d in domains]
    n = np.array(tokens, float)
    cpu = sum(K[d]["mlp"]["mean_abs"] * K[d]["tokens"] for d in domains) / n.sum()
    g = gpu["mean_abs"].double()
    per = []
    for l in range(g.shape[0]):
        a, b = cpu[l].numpy(), g[l].numpy()
        per.append(dict(pearson=round(float(np.corrcoef(a, b)[0, 1]), 5), spearman=round(float(spearmanr(a, b)[0]), 5),
                        max_rel_diff=round(float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-6))), 4)))
    out = dict(tokens_cpu=dict(zip(domains, tokens)), tokens_gpu=dict(zip(domains, gpu["tokens"])),
               pearson_min=min(p["pearson"] for p in per), spearman_min=min(p["spearman"] for p in per),
               max_rel_diff_max=max(p["max_rel_diff"] for p in per), per_layer=per)
    print({k: v for k, v in out.items() if k != "per_layer"})
    (HERE / "validate_cpu_forward.json").write_text(json.dumps(out, indent=1), newline="\n")


if __name__ == "__main__":
    main()
