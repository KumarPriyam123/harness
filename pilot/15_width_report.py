"""Report for the prefix-utility test: held-out loss of MLP-width arms (14_width_masks.py) against dense.

Reads <results>/nll/dense.json and <results>/nll/w_*.json (10_nll_bytes.py), writes <results>/width/report.md and
summary.json. Loss is nats per byte over all held-out documents (sum of NLL / sum of bytes); token perplexity is
exp(sum NLL / sum tokens), the measure of the blog claim (first half of each MLP: 8.6, random halves: 60-91).
Contrasts are paired by document: the 95% interval resamples documents (2,000 draws, fixed seed).

Reading, fixed before the data (2026-12-08):
  nested-width  prefix beats norm (upper bound < 0) and every random draw's mean (upper bound < 0) at all widths:
                the first neurons work as a unit beyond their weight size, as nested training would leave them.
  sorted        prefix beats random at all widths but not norm at 2 or more widths: the order only reflects a
                weight statistic, like a sort done after training.
  no-prefix     prefix fails to beat random (upper bound >= 0) at any width: the reported prefix concentration does
                not reproduce here.
  mixed         anything else.
"""
import json
import math
import random
import re
from collections import defaultdict

from pilot_common import read_json, results_dir, write_json

NAME = re.compile(r"^w_(prefix|suffix|norm|rand)(\d+)(?:s(\d+))?$")


def load_runs(nll_dir):
    """{arm: {doc id: (domain, nll, bytes, tokens)}} for dense and every width arm present."""
    runs = {}
    for p in sorted(nll_dir.glob("*.json")):
        arm = p.stem
        if arm != "dense" and not NAME.match(arm):
            continue
        runs[arm] = {d["id"]: (d["domain"], d["nll"], d["bytes"], d["tokens"]) for d in read_json(p)["docs"]}
    return runs


def per_byte(run, ids):
    return sum(run[i][1] for i in ids) / sum(run[i][2] for i in ids)


def token_ppl(run, ids):
    return math.exp(sum(run[i][1] for i in ids) / sum(run[i][3] for i in ids))


def contrast(a_runs, b_runs, ids, draws=2000, seed=0):
    """Paired difference of per-byte loss, mean(a) - mean(b) over the given run lists; point and 95% interval."""
    # per document: NLL difference of the run means, and bytes (the same in every arm: same tokenizer and texts)
    d = [sum(r[i][1] for r in a_runs) / len(a_runs) - sum(r[i][1] for r in b_runs) / len(b_runs) for i in ids]
    b = [a_runs[0][i][2] for i in ids]

    def stat(sample):
        return sum(d[k] for k in sample) / sum(b[k] for k in sample)
    n = len(ids)
    point = stat(range(n))
    rng = random.Random(seed)
    boots = sorted(stat([rng.randrange(n) for _ in range(n)]) for _ in range(draws))
    return dict(diff=point, lo=boots[int(0.025 * draws)], hi=boots[int(0.975 * draws) - 1])


def verdict(contrasts):
    widths = sorted(contrasts)
    pr = [contrasts[w].get("prefix-rand") for w in widths]
    pn = [contrasts[w].get("prefix-norm") for w in widths]
    if not widths or any(c is None for c in pr + pn):
        return "incomplete"
    if all(c["hi"] < 0 for c in pr + pn):
        return "nested-width"
    if any(c["hi"] >= 0 for c in pr):
        return "no-prefix"
    if sum(c["hi"] >= 0 for c in pn) >= 2:
        return "sorted"
    return "mixed"


def main():
    R = results_dir()
    runs = load_runs(R / "nll")
    if "dense" not in runs:
        raise SystemExit("results/nll/dense.json missing")
    ids = sorted(set.intersection(*(set(r) for r in runs.values())))
    domains = sorted({runs["dense"][i][0] for i in ids})
    by_width = defaultdict(lambda: defaultdict(list))  # width -> family -> [arm]
    for arm in runs:
        m = NAME.match(arm)
        if m:
            by_width[int(m.group(2))][m.group(1)].append(arm)

    dense = runs["dense"]
    rows, contrasts, summary = [], {}, {}
    for w in sorted(by_width):
        fams = by_width[w]
        summary[w] = {}
        for fam in ("prefix", "norm", "suffix", "rand"):
            arms = sorted(fams.get(fam, []))
            if not arms:
                continue
            vals = [per_byte(runs[a], ids) for a in arms]
            ppls = [token_ppl(runs[a], ids) for a in arms]
            dom = {d: sum(per_byte(runs[a], [i for i in ids if dense[i][0] == d]) for a in arms) / len(arms)
                   for d in domains}
            summary[w][fam] = dict(arms=arms, nll_per_byte=vals, token_ppl=ppls, by_domain=dom)
            spread = f" ({min(vals):.3f}-{max(vals):.3f})" if len(vals) > 1 else ""
            rows.append(f"| {w} | {fam} | {len(arms)} | {sum(vals) / len(vals):.3f}{spread} | "
                        f"{sum(vals) / len(vals) - per_byte(dense, ids):+.3f} | "
                        f"{sum(ppls) / len(ppls):.1f} | " + " | ".join(f"{dom[d]:.3f}" for d in domains) + " |")
        c = {}
        get = lambda f: [runs[a] for a in sorted(fams.get(f, []))]  # noqa: E731
        for name, a, b in (("prefix-rand", "prefix", "rand"), ("prefix-norm", "prefix", "norm"),
                           ("norm-rand", "norm", "rand"), ("suffix-rand", "suffix", "rand")):
            if get(a) and get(b):
                c[name] = contrast(get(a), get(b), ids)
        contrasts[w] = c

    v = verdict(contrasts)
    ov_path = R / "masks" / "w_norm_prefix_overlap.json"
    overlap = {}
    if ov_path.exists():
        ov = read_json(ov_path)
        for w in sorted(by_width):
            vals = [layer[str(w)] for layer in ov.values() if str(w) in layer]
            if vals:
                overlap[w] = sum(vals) / len(vals)

    lines = ["# Prefix utility: MLP-width arms vs dense (held-out loss)", "",
             f"{len(ids)} documents ({', '.join(domains)}). Dense: {per_byte(dense, ids):.3f} nats/byte, "
             f"token perplexity {token_ppl(dense, ids):.2f}.", "",
             "| width | family | arms | nats/byte (range) | vs dense | token ppl | "
             + " | ".join(domains) + " |",
             "|---|---|---|---|---|---|" + "---|" * len(domains)] + rows + ["",
             "## Paired contrasts (nats/byte, negative = first family better; 95% interval over documents)", "",
             "| width | contrast | difference | 95% interval |", "|---|---|---|---|"]
    for w, c in contrasts.items():
        for name, x in c.items():
            lines.append(f"| {w} | {name} | {x['diff']:+.4f} | {x['lo']:+.4f} to {x['hi']:+.4f} |")
    if overlap:
        lines += ["", "Share of the norm mask inside the prefix (mean over layers): "
                  + ", ".join(f"{w}: {o:.2f}" for w, o in overlap.items())]
    lines += ["", f"**Reading: {v}** (rules in 15_width_report.py)."]
    out = R / "width"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(out / "summary.json", dict(docs=len(ids), dense=per_byte(dense, ids), widths=summary,
                                          contrasts=contrasts, norm_prefix_overlap=overlap, verdict=v))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
