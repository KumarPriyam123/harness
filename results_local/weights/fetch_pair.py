"""Fetch selected tensors of Qwen3.5-4B-Base and Qwen3.5-9B-Base from Hugging Face with HTTP range reads.

Result 13 found 0.8B-Base cut from a trained 2B-shaped parent. Qwen3.5-4B / 9B-Base pair the same way (same depth,
same head counts, wider residual and MLP in 9B), so the same tests apply to them. The full checkpoints are 9 GB and
19 GB; these tests need only small per-head tensors in every layer, the attention k/v projections, and the MLP of a
few layers. This script reads each shard's safetensors header, then only the bytes of the chosen tensors (or chosen
row blocks), and writes one local safetensors file per model under models/<name>/ (plus config.json and a
manifest with the source revision and byte counts).

Run: python fetch_pair.py plan     # list tensors and sizes, download nothing but headers
     python fetch_pair.py fetch    # download
"""
import json
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

HERE = Path(__file__).parent
M = HERE.parent.parent / "models"
REPOS = {"base4b": "Qwen/Qwen3.5-4B-Base", "base9b": "Qwen/Qwen3.5-9B-Base"}
DT = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
SZ = {"BF16": 2, "F16": 2, "F32": 4}
SMALL = ("conv1d.weight", "A_log", "dt_bias", "linear_attn.norm.weight", "q_norm.weight", "k_norm.weight",
         "input_layernorm.weight", "post_attention_layernorm.weight", "in_proj_a.weight", "in_proj_b.weight")
ATTN = ("self_attn.k_proj.weight", "self_attn.v_proj.weight")
MLP_FULL_LAYERS = [26]                         # full gate/up/down in both models (unit matching)
MLP_SAMPLE_LAYERS = [1, 5, 9, 13, 17, 21, 30]  # gate/up row blocks (index ordering)
BLOCKS, BLOCK = 8, 256                         # 8 evenly spaced blocks of 256 neurons


def http(url, a=None, b=None):
    req = urllib.request.Request(url, headers={"User-Agent": "weights-research/0.1"})
    if a is not None:
        req.add_header("Range", f"bytes={a}-{b}")
    for t in range(5):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read(), r.headers
        except Exception as e:  # retry transient errors
            if t == 4:
                raise
            time.sleep(3 * (t + 1))


def base_url(repo, rev="main"):
    return f"https://huggingface.co/{repo}/resolve/{rev}/"


def revision(repo):
    data, _ = http(f"https://huggingface.co/api/models/{repo}")
    return json.loads(data)["sha"]


def headers(repo, rev):
    idx = json.loads(http(base_url(repo, rev) + "model.safetensors.index.json")[0])
    out = {}
    for shard in sorted(set(idx["weight_map"].values())):
        url = base_url(repo, rev) + shard
        n = struct.unpack("<Q", http(url, 0, 7)[0])[0]
        meta = json.loads(http(url, 8, 8 + n - 1)[0])
        meta.pop("__metadata__", None)
        for k, m in meta.items():
            out[k] = dict(m, url=url, base=8 + n)
    return out


def layer_of(k):
    k = k.replace("model.language_model.", "")
    if not k.startswith("layers.") or "mtp" in k:
        return None, None
    _, l, rest = k.split(".", 2)
    return int(l), rest


def choose(meta, inter):
    """[(key, row blocks or None)]: full tensors and sampled row blocks."""
    starts = np.linspace(0, inter - BLOCK, BLOCKS).round().astype(int)
    rows = [(int(s), int(s) + BLOCK) for s in starts]
    out = []
    for k in sorted(meta):
        l, rest = layer_of(k)
        if l is None:
            if k.endswith("language_model.norm.weight"):
                out.append((k, None))
            continue
        if rest.endswith(SMALL) or rest in ATTN:
            out.append((k, None))
        elif rest.startswith("mlp.") and l in MLP_FULL_LAYERS:
            out.append((k, None))
        elif rest in ("mlp.gate_proj.weight", "mlp.up_proj.weight") and l in MLP_SAMPLE_LAYERS:
            out.append((k, rows))
    return out


def nbytes(m, rows):
    row = int(np.prod(m["shape"][1:], dtype=np.int64)) * SZ[m["dtype"]]
    return sum(b - a for a, b in rows) * row if rows else (m["data_offsets"][1] - m["data_offsets"][0])


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "plan"
    total = 0
    for name, repo in REPOS.items():
        rev = revision(repo)
        cfg = json.loads(http(base_url(repo, rev) + "config.json")[0])
        tc = cfg.get("text_config", cfg)
        meta = headers(repo, rev)
        sel = choose(meta, tc["intermediate_size"])
        size = sum(nbytes(meta[k], r) for k, r in sel)
        total += size
        print(f"{name} {repo}@{rev[:10]}: hidden {tc['hidden_size']} inter {tc['intermediate_size']} "
              f"layers {tc['num_hidden_layers']} attn {tc['num_attention_heads']}/{tc['num_key_value_heads']} "
              f"lin k/v heads {tc['linear_num_key_heads']}/{tc['linear_num_value_heads']}; "
              f"{len(meta)} tensors in shards, {len(sel)} chosen, {size / 1e6:.0f} MB")
        if mode != "fetch":
            continue
        d = M / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_bytes(http(base_url(repo, rev) + "config.json")[0])
        tensors, t0, got = {}, time.time(), 0
        for i, (k, rows) in enumerate(sel):
            m = meta[k]
            row = int(np.prod(m["shape"][1:], dtype=np.int64)) * SZ[m["dtype"]]
            start = m["base"] + m["data_offsets"][0]
            parts = []
            for a, b in (rows or [(0, m["shape"][0])]):
                buf, _ = http(m["url"], start + a * row, start + b * row - 1)
                assert len(buf) == (b - a) * row, (k, len(buf))
                parts.append(torch.frombuffer(bytearray(buf), dtype=DT[m["dtype"]]).reshape(b - a, *m["shape"][1:]))
                got += len(buf)
            if rows:
                tensors[k + "@rows"] = torch.cat(parts).clone()
                tensors[k + "@idx"] = torch.cat([torch.arange(a, b) for a, b in rows])
            else:
                tensors[k] = parts[0].clone()
            if i % 25 == 0 or i == len(sel) - 1:
                print(f"  {name}: {i + 1}/{len(sel)} tensors, {got / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True)
        save_file(tensors, str(d / "selected.safetensors"))
        man = {"repo": repo, "revision": rev, "bytes": got, "tensors": len(tensors),
               "mlp_full_layers": MLP_FULL_LAYERS, "mlp_sample_layers": MLP_SAMPLE_LAYERS,
               "sample_blocks": BLOCKS, "block": BLOCK, "full_shape": {k: meta[k]["shape"] for k, _ in sel}}
        (d / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"total {total / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
