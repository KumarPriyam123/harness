"""Claude Code's check of the Codex weight screen (L15 down column 2 -> L19 gate row 95).

Two questions the screen leaves open:
1. Is a best-match cosine of 0.68 unusual? Compare against every L15 down column (not only the 64 edited
   ones) and against random sender directions with the same receivers.
2. Does the L19 MLP input norm change the picture? The MLP reads post_attention_layernorm(x), so the
   effective read direction of gate row k is gate[k] * gain, with gain = weight or 1 + weight depending on
   the RMSNorm convention (read from the weight values).
Needs numpy. Downloads only the needed tensor byte ranges from the pinned checkpoint.
"""
import json
import struct
import urllib.request

import numpy as np

BASE = ("https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/2fc06364715b967f1860aea9cf38778875588b17/"
        "model.safetensors-00001-of-00001.safetensors")
P = "model.language_model.layers."


def rng(start, end):
    req = urllib.request.Request(BASE, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        assert r.status == 206
        return r.read()


hsize, = struct.unpack("<Q", rng(0, 7))
header = json.loads(rng(8, 7 + hsize))


def tensor(name):
    m = header[name]
    s, e = m["data_offsets"]
    raw = rng(8 + hsize + s, 7 + hsize + e)
    if m["dtype"] == "BF16":
        a = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    elif m["dtype"] == "F32":
        a = np.frombuffer(raw, dtype="<f4")
    else:
        raise ValueError(m["dtype"])
    return a.reshape(m["shape"]).astype(np.float64)


def unit(a, axis):
    return a / np.linalg.norm(a, axis=axis, keepdims=True)


down15 = tensor(P + "15.mlp.down_proj.weight")          # [1024, 3584]: column j = output direction of channel j
gate19 = tensor(P + "19.mlp.gate_proj.weight")          # [3584, 1024]: row k = read direction of channel k
norm19 = tensor(P + "19.post_attention_layernorm.weight")  # [1024]
out = {"norm19_weight_stats": dict(mean=float(norm19.mean()), min=float(norm19.min()), max=float(norm19.max()),
                                   median=float(np.median(norm19)))}
# Zero-centred RMSNorm (output * (1 + w)) has weights near 0; standard RMSNorm (output * w) near 1.
gain = 1.0 + norm19 if abs(norm19.mean()) < 0.5 else norm19
out["gain_convention"] = "1 + weight" if abs(norm19.mean()) < 0.5 else "weight"

S = unit(down15, 0)  # senders as columns
rng_np = np.random.default_rng(0)
R_rand = unit(rng_np.standard_normal((1024, 3584)), 0)

for label, G in (("raw", gate19), ("with_norm_gain", gate19 * gain[None, :])):
    Gu = unit(G, 1)
    C = Gu @ S                   # [receiver, sender]
    best = np.abs(C).max(axis=0)  # best receiver per sender
    pair = float(C[95, 2])
    rand_best = np.abs(Gu @ R_rand).max(axis=0)
    out[label] = {
        "pair_2_95_cosine": round(pair, 4),
        "pair_rank_for_sender_2": int(1 + (np.abs(C[:, 2]) > abs(pair)).sum()),
        "sender_2_best_receiver": int(np.abs(C[:, 2]).argmax()),
        "best_match_over_all_3584_senders": {q: round(float(np.quantile(best, q)), 4) for q in (0.5, 0.9, 0.99)},
        "sender_2_best_percentile_among_all_senders": round(float((best < best[2]).mean() * 100), 2),
        "senders_with_best_match_at_least_0.6": int((best >= 0.6).sum()),
        "pair_rank_among_all_12.8M_pairs": int(1 + (np.abs(C) > abs(pair)).sum()),
        "random_sender_best_match": {q: round(float(np.quantile(rand_best, q)), 4) for q in (0.5, 0.99)},
    }
    # Shared outlier coordinates: how much of the pair cosine comes from the largest few residual dims?
    g, s = Gu[95], S[:, 2]
    contrib = g * s
    top = np.argsort(-np.abs(contrib))[:5]
    out[label]["pair_top_coordinates"] = [(int(i), round(float(contrib[i]), 4)) for i in top]

print(json.dumps(out, indent=1))

# Enrichment: are the 64 edited L15 columns over-represented among senders with a strong L19 gate match?
AUDIT = ("https://raw.githubusercontent.com/ianbruton/weight-space-programming-followup/"
         "2577e1a801f07f16a4ba1fd65042df72abe661fc/docs/data/part1/bytes.json")
audit = {t["tensor"]: t for t in json.load(urllib.request.urlopen(AUDIT, timeout=60))["tensors"]}
edited15 = set(audit[P + "15.mlp.down_proj.weight"]["edited_columns"])
Gu = unit(gate19 * gain[None, :], 1)
best = np.abs(Gu @ S).max(axis=0)
strong = np.where(best >= 0.6)[0]
print(json.dumps({"strong_senders_ge_0.6": [int(j) for j in strong],
                  "edited_among_strong": sorted(int(j) for j in strong if j in edited15),
                  "expected_edited_among_strong_if_random": round(len(strong) * 64 / 3584, 2),
                  "median_best_match_edited": round(float(np.median(best[sorted(edited15)])), 4),
                  "median_best_match_all": round(float(np.median(best)), 4)}, indent=1))
