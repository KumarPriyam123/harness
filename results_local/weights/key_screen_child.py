"""CPU companion to key_screen_cpu.py: how well does 0.8B-Base's own activity follow its index? (2026-12-09)

key_screen_cpu.py found that 2B-Base's activity (mean |post-SwiGLU| per neuron; mean |RMSNorm output| per residual
channel) orders the units 0.8B-Base kept. If the sort was made on the parent and both models trained on afterwards,
the parent-side key can predict 0.8B's index about as well as, or better than, 0.8B's own activity does now. Here
0.8B-Base is run on the same local documents (code, repo prose) and the same keys are computed per unit. Reported per
key and corpus: Spearman of index with the key per layer (median), next to key_screen_cpu.py's parent-side values;
also the agreement of each key between the two corpora (2B and 0.8B), a noise ceiling for corpus questions.
Writes key_screen_child.json. Run: python key_screen_child.py  (after key_screen_cpu.py; reads its .pt from --scratch)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from cohort import M
from key_screen_cpu import keys_2b, local_corpora
from qwen35_cpu import Qwen35

HERE = Path(__file__).parent


def rho_rows(x):
    return [float(spearmanr(np.arange(x.shape[1]), r)[0]) for r in x.numpy()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default=str(HERE))
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(str(M / "base08b"))
    corpora = local_corpora(tok)
    model = Qwen35(M / "base08b")
    K8 = {name: keys_2b(model, docs) for name, docs in corpora.items()}
    K2 = torch.load(Path(args.scratch) / "key_screen_cpu.pt")
    out = {"child_index_rho": {}, "corpus_agreement": {}}
    for name in corpora:
        for kind in ["mlp", "resid"]:
            for key, v in K8[name][kind].items():
                if kind == "resid":
                    x = v.mean(0, keepdim=True)
                    out["child_index_rho"][f"{name}/{key}"] = round(rho_rows(x)[0], 3)
                else:
                    r = rho_rows(v)
                    out["child_index_rho"][f"{name}/{key}"] = dict(median=round(float(np.median(r)), 3),
                                                                   by_layer=[round(a, 3) for a in r])
    a, b = list(corpora)[:2]
    for tag, K in [("08b", K8), ("2b", K2)]:
        for key in K[a]["mlp"]:
            r = [float(spearmanr(x, y)[0]) for x, y in zip(K[a]["mlp"][key].numpy(), K[b]["mlp"][key].numpy())]
            out["corpus_agreement"][f"{tag}/{key}"] = round(float(np.median(r)), 3)
        for key in K[a]["resid"]:
            out["corpus_agreement"][f"{tag}/resid/{key}"] = round(float(spearmanr(
                K[a]["resid"][key].mean(0), K[b]["resid"][key].mean(0))[0]), 3)
    for k, v in out["child_index_rho"].items():
        print("child", k, v["median"] if isinstance(v, dict) else v, flush=True)
    for k, v in out["corpus_agreement"].items():
        print("agree", k, v, flush=True)
    (HERE / "key_screen_child.json").write_text(json.dumps(out, indent=1), newline="\n")


if __name__ == "__main__":
    main()
