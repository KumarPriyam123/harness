"""Qwen3.5 text decoder on CPU, one layer at a time (no transformers class needed).

transformers 4.57 has no Qwen3.5 model class; this follows its Qwen3-Next code (same Gated DeltaNet and gated
attention blocks) with Qwen3.5's separate projections (in_proj_qkv = q|k|v, in_proj_z, in_proj_a, in_proj_b).
Weights are read layer by layer with st_reader (peak memory: one layer plus the hidden states), so 2B-Base runs
on a laptop. A batch of documents is right-padded and processed together; statistics skip the padding.

    from qwen35_cpu import Qwen35
    m = Qwen35(models/"base2b"); out = m.run(list_of_token_id_lists, mlp_hook=f, want_loss=True)

mlp_hook(layer, a, mask) gets the post-SwiGLU activations a [B, T, inter] (the input of down_proj) and the token
mask [B, T]. Checks: python qwen35_cpu.py <model folder> <text file> prints the next-token loss (nats/token).
"""
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from ordering import text_layer_keys
from st_reader import open_weights

torch.set_grad_enabled(False)


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class Qwen35:
    def __init__(self, folder):
        folder = Path(folder)
        self.idx = open_weights(folder)
        self.lk = text_layer_keys(self.idx)
        cfg = json.load(open(folder / "config.json"))
        self.c = cfg.get("text_config", cfg)
        self.eps = self.c["rms_norm_eps"]
        self.emb_key = next(k for k in self.idx if k.endswith("embed_tokens.weight"))
        self.norm_key = next(k for k in self.idx if k.endswith("language_model.norm.weight") or k == "model.norm.weight")

    def T(self, key):
        return self.idx[key].get_tensor(key).float()

    def W(self, l, s):
        return self.T(self.lk[l][s])

    def norm1p(self, x, w):  # Qwen3-Next RMSNorm: weight stored as offset from 1
        return rms(x, self.eps) * (1.0 + w)

    def embed(self, ids):
        r = self.idx[self.emb_key]
        uniq = sorted(set(int(t) for t in ids.flatten().tolist()))
        rows = {t: r.rows(self.emb_key, t, t + 1)[0].float() for t in uniq}
        return torch.stack([torch.stack([rows[int(t)] for t in row]) for row in ids])

    def rope(self, T):
        hd = self.c["head_dim"]
        rp = self.c.get("rope_parameters", self.c.get("rope_scaling") or {})
        rot = int(hd * rp.get("partial_rotary_factor", self.c.get("partial_rotary_factor", 1.0)))
        theta = rp.get("rope_theta", self.c.get("rope_theta", 10000.0))
        inv = 1.0 / (theta ** (torch.arange(0, rot, 2, dtype=torch.float64) / rot))
        f = torch.outer(torch.arange(T, dtype=torch.float64), inv)
        e = torch.cat([f, f], -1)
        return e.cos().float(), e.sin().float(), rot

    @staticmethod
    def rot_half(x):
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], -1)

    def attention(self, l, x, cs):
        c = self.c
        B, T, _ = x.shape
        nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        qg = (x @ self.W(l, "self_attn.q_proj.weight").T).view(B, T, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(B, T, nh * hd)
        k = (x @ self.W(l, "self_attn.k_proj.weight").T).view(B, T, nkv, hd)
        v = (x @ self.W(l, "self_attn.v_proj.weight").T).view(B, T, nkv, hd)
        q = self.norm1p(q, self.W(l, "self_attn.q_norm.weight")).transpose(1, 2)
        k = self.norm1p(k, self.W(l, "self_attn.k_norm.weight")).transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin, rot = cs
        cos, sin = cos[:T], sin[:T]
        q = torch.cat([q[..., :rot] * cos + self.rot_half(q[..., :rot]) * sin, q[..., rot:]], -1)
        k = torch.cat([k[..., :rot] * cos + self.rot_half(k[..., :rot]) * sin, k[..., rot:]], -1)
        k = k.repeat_interleave(nh // nkv, dim=1)
        v = v.repeat_interleave(nh // nkv, dim=1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=hd ** -0.5)
        o = o.transpose(1, 2).reshape(B, T, nh * hd) * torch.sigmoid(gate)
        return o @ self.W(l, "self_attn.o_proj.weight").T

    def deltanet(self, l, x):
        c = self.c
        B, T, _ = x.shape
        nk, nv = c["linear_num_key_heads"], c["linear_num_value_heads"]
        dk, dv = c["linear_key_head_dim"], c["linear_value_head_dim"]
        mixed = x @ self.W(l, "linear_attn.in_proj_qkv.weight").T                 # B T (2 nk dk + nv dv)
        w = self.W(l, "linear_attn.conv1d.weight")                                # C 1 K
        K = w.shape[-1]
        mixed = F.silu(F.conv1d(mixed.transpose(1, 2), w, padding=K - 1, groups=w.shape[0])[..., :T]).transpose(1, 2)
        q, k, v = torch.split(mixed, [nk * dk, nk * dk, nv * dv], -1)
        q, k, v = q.reshape(B, T, nk, dk), k.reshape(B, T, nk, dk), v.reshape(B, T, nv, dv)
        z = (x @ self.W(l, "linear_attn.in_proj_z.weight").T).reshape(B, T, nv, dv)
        b = x @ self.W(l, "linear_attn.in_proj_b.weight").T
        a = x @ self.W(l, "linear_attn.in_proj_a.weight").T
        beta = torch.sigmoid(b)                                                     # B T nv
        g = -self.W(l, "linear_attn.A_log").exp() * F.softplus(a + self.W(l, "linear_attn.dt_bias"))
        if nv > nk:
            q, k = q.repeat_interleave(nv // nk, 2), k.repeat_interleave(nv // nk, 2)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * dk ** -0.5
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        S = torch.zeros(B, nv, dk, dv)
        out = torch.empty(B, T, nv, dv)
        decay = g.exp()
        for t in range(T):
            S = S * decay[:, t, :, None, None]
            kt = k[:, t]                                                            # B nv dk
            mem = torch.einsum("bhkv,bhk->bhv", S, kt)
            delta = (v[:, t] - mem) * beta[:, t, :, None]
            S = S + kt[..., None] * delta[..., None, :]
            out[:, t] = torch.einsum("bhkv,bhk->bhv", S, q[:, t])
        o = rms(out, self.eps) * self.W(l, "linear_attn.norm.weight") * F.silu(z)
        return o.reshape(B, T, nv * dv) @ self.W(l, "linear_attn.out_proj.weight").T

    def run(self, docs, mlp_hook=None, resid_hook=None, want_loss=False, layers=None, mlp_mask=None):
        B, T = len(docs), max(len(d) for d in docs)
        ids = torch.zeros(B, T, dtype=torch.long)
        mask = torch.zeros(B, T, dtype=torch.bool)
        for i, d in enumerate(docs):
            ids[i, :len(d)] = torch.tensor(d)
            mask[i, :len(d)] = True
        h = self.embed(ids)
        cs = self.rope(T)
        types = self.c["layer_types"]
        for l in (layers if layers is not None else range(self.c["num_hidden_layers"])):
            x = self.norm1p(h, self.W(l, "input_layernorm.weight"))
            h = h + (self.attention(l, x, cs) if types[l] == "full_attention" else self.deltanet(l, x))
            x = self.norm1p(h, self.W(l, "post_attention_layernorm.weight"))
            act = F.silu(x @ self.W(l, "mlp.gate_proj.weight").T) * (x @ self.W(l, "mlp.up_proj.weight").T)
            if mlp_mask is not None:  # {layer: [inter] 0/1}: dropped neurons contribute nothing
                act = act * mlp_mask[l]
            if mlp_hook:
                mlp_hook(l, act, mask)
            h = h + act @ self.W(l, "mlp.down_proj.weight").T
            if resid_hook:
                resid_hook(l, h, mask)
        out = {"hidden": h, "mask": mask}
        if want_loss:
            out["nll"] = self.loss(h, ids, mask)
        return out

    def loss(self, h, ids, mask, chunk=16384):
        """Summed next-token NLL and token count per document (tied embedding as the output head)."""
        x = self.norm1p(h, self.T(self.norm_key))[:, :-1]
        tgt, m = ids[:, 1:], mask[:, 1:]
        r = self.idx[self.emb_key]
        V = r.shape(self.emb_key)[0]
        lse = torch.full(x.shape[:2], -math.inf)
        tl = torch.zeros(x.shape[:2])
        for a in range(0, V, chunk):
            E = r.rows(self.emb_key, a, min(V, a + chunk)).float()
            z = x @ E.T
            lse = torch.logaddexp(lse, torch.logsumexp(z, -1))
            inside = (tgt >= a) & (tgt < a + chunk)
            tl[inside] = z[inside, tgt[inside] - a]
        nll = (lse - tl) * m
        return nll.sum(1), m.sum(1)


def main():
    from transformers import AutoTokenizer
    folder, text = Path(sys.argv[1]), Path(sys.argv[2]).read_text(encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(str(folder))
    ids = tok(text, add_special_tokens=False)["input_ids"]
    docs = [ids[i:i + 256] for i in range(0, min(len(ids), 1024), 256)]
    import time
    t0 = time.time()
    out = Qwen35(folder).run(docs, want_loss=True)
    s, n = out["nll"]
    print(f"{folder.name}: {int(n.sum())} tokens, loss {float(s.sum() / n.sum()):.3f} nats/token, "
          f"per doc {[round(float(a / b), 3) for a, b in zip(s, n)]}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
