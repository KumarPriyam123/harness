"""Activity sort key for the width tests (harness v6 addendum, step 1).

Per MLP neuron j of the dense model, over every token of the 64 "key" documents of data/width_docs.jsonl (32 prose,
32 math prose; fresh, not in the held-out loss set): mean |a_j|, RMS a_j and RMS a_j * |down column j|, where a is
the post-SwiGLU input of down_proj. Primary key: mean |a_j| (higher = keep first); 14_width_masks.py builds the
activation-ranked (act) and activity-matched (actm) masks from it. Exploratory: mean |h| per residual dimension at
every layer output.

Export-sort check, fixed before the data: raised if for mean |a| the index-key Spearman is <= -0.90 and the top-half
(1,792) set overlaps the index prefix by >= 0.85 in >= 20 of 24 layers, including >= 6 of layers 0-7, and in those
layers the Spearman on prose and on math prose differ by <= 0.05. The report adds the loss condition (activation-
ranked masks within +/-0.01 nats/byte of the prefix at all three widths). Expected to fail: the earlier activation
score prunes 3% of indices 0-127 but 31% of the top block, a gradient too shallow for |rho| 0.90.

    python 16_activity_key.py [--arm dense] [--max-tokens 256]
Writes results/width/activity_key.pt (tensors) and results/width/activity_key.json (summary).
"""
import argparse

import torch

from pilot_common import down_proj_modules, load_model, load_tokenizer, results_dir, work_dir, write_json
from width_common import docs

EARLY = range(8)


def spearman(x):
    """Spearman correlation of each row of x [L, n] with the index 0..n-1."""
    n = x.shape[1]
    r = x.argsort(dim=1).argsort(dim=1).double()
    i = torch.arange(n, dtype=torch.float64)
    r = r - r.mean(1, keepdim=True)
    i = i - i.mean()
    return (r @ i) / (r.norm(dim=1) * i.norm())


def prefix_overlap(x, w):
    """Share of each row's top-w entries (ties -> lower index) that lie in indices 0..w-1."""
    out = []
    for row in x:
        order = sorted(range(len(row)), key=lambda j: (-float(row[j]), j))[:w]
        out.append(sum(j < w for j in order) / w)
    return torch.tensor(out, dtype=torch.float64)


def export_sort_check(mean_abs, by_dom, w):
    rho = spearman(mean_abs)
    ov = prefix_overlap(mean_abs, w)
    rho_dom = [spearman(m) for m in by_dom]
    ok = (rho <= -0.90) & (ov >= 0.85)
    if len(rho_dom) == 2:
        ok &= (rho_dom[0] - rho_dom[1]).abs() <= 0.05
    n_ok, n_early = int(ok.sum()), int(sum(bool(ok[l]) for l in EARLY if l < len(ok)))
    return dict(layers_passing=n_ok, early_layers_passing=n_early, raised=n_ok >= 20 and n_early >= 6,
                rule="rho<=-0.90 and top-half prefix overlap>=0.85 and |rho_prose-rho_math|<=0.05; "
                     ">=20/24 layers incl >=6 of 0-7")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="dense")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    rows = docs("key")
    domains = sorted({r["domain"] for r in rows})
    arm_dir = work_dir() / "arms" / args.arm
    tok = load_tokenizer(arm_dir)
    model = load_model(arm_dir, args.dtype, args.device)
    downs = down_proj_modules(model)
    layers = sorted(downs)
    inter = downs[layers[0]].weight.shape[1]
    D, L = len(domains), len(layers)
    s_abs = torch.zeros(D, L, inter, dtype=torch.float64, device=args.device)
    s_sq = torch.zeros_like(s_abs)
    tokens = torch.zeros(D, dtype=torch.float64)
    resid = None  # [D, L+1, hidden] sum of |h|
    cur = {}

    def make_hook(li):
        def hook(_mod, inputs):
            a = inputs[0][0].double()  # [T, inter]
            s_abs[cur["d"], li] += a.abs().sum(0)
            s_sq[cur["d"], li] += (a * a).sum(0)
        return hook

    handles = [downs[l].register_forward_pre_hook(make_hook(i)) for i, l in enumerate(layers)]
    with torch.no_grad():
        for r in rows:
            ids = tok(r["text"], add_special_tokens=False)["input_ids"][: args.max_tokens]
            cur["d"] = domains.index(r["domain"])
            out = model(input_ids=torch.tensor([ids], device=args.device), output_hidden_states=True)
            tokens[cur["d"]] += len(ids)
            hs = getattr(out, "hidden_states", None)
            if hs is not None:
                h = torch.stack([x[0].double().abs().sum(0) for x in hs])  # [L+1, hidden]
                if resid is None:
                    resid = torch.zeros(D, *h.shape, dtype=torch.float64, device=args.device)
                resid[cur["d"]] += h
    for h in handles:
        h.remove()

    n = tokens.to(s_abs.device).view(D, 1, 1)
    mean_abs = (s_abs.sum(0) / n.sum()).cpu()
    rms = (s_sq.sum(0) / n.sum()).sqrt().cpu()
    down_norm = torch.stack([downs[l].weight.detach().double().norm(dim=0).cpu() for l in layers])
    by_dom = (s_abs / n).cpu()
    key = dict(layers=layers, inter=inter, domains=domains, tokens=tokens.tolist(), docs=len(rows),
               mean_abs=mean_abs.float(), rms=rms.float(), rms_down=(rms * down_norm).float(),
               mean_abs_by_domain=by_dom.float(),
               resid_mean_abs=None if resid is None else (resid.sum(0) / n.sum().view(1, 1)).cpu().float())
    out_dir = results_dir() / "width"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(key, out_dir / "activity_key.pt")

    w = inter // 2
    summary = dict(docs=len(rows), tokens=dict(zip(domains, tokens.tolist())), layers=layers,
                   spearman_index={k: [round(float(v), 4) for v in spearman(key[k].double())]
                                   for k in ("mean_abs", "rms", "rms_down")},
                   spearman_index_by_domain={d: [round(float(v), 4) for v in spearman(by_dom[i])]
                                             for i, d in enumerate(domains)},
                   top_half_prefix_overlap=[round(float(v), 4) for v in prefix_overlap(mean_abs, w)],
                   export_sort=export_sort_check(mean_abs.double(), list(by_dom.double()), w))
    if key["resid_mean_abs"] is not None:
        summary["resid_spearman_index"] = [round(float(v), 4) for v in spearman(key["resid_mean_abs"].double())]
    write_json(out_dir / "activity_key.json", summary)
    print("mean |a| Spearman with index by layer:", summary["spearman_index"]["mean_abs"])
    print("export sort:", summary["export_sort"])


if __name__ == "__main__":
    main()
