"""Pack the inputs for a Colab run into tools/colab/.tmp/{scripts,results}.zip.

scripts.zip: every file in pilot/ (flat, as in the Kaggle dataset modelred-s4).
results.zip: the newest previous results, laid out as the Kaggle notebook's restore step expects
(results/... and pilot/data/...). Source, in order of preference:
  1. --from <zip>: a results.zip or results_partial.zip downloaded from an earlier Colab or Kaggle run
     (its results/ is used; pilot/data is taken from session 2);
  2. results_local/session2_v1 (session 2 Output).
Run: python tools/colab/pack_inputs.py [--from results_local/colab/<run>/results.zip]
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "tools" / "colab" / ".tmp"
S2 = ROOT / "results_local" / "session2_v1"


def add_tree(z, folder, arcroot, skip=("__pycache__",)):
    n = 0
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not any(s in p.parts for s in skip):
            z.write(p, f"{arcroot}/{p.relative_to(folder).as_posix()}")
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--from", dest="src", default=None)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(OUT / "scripts.zip", "w", zipfile.ZIP_DEFLATED) as z:
        files = [p for p in sorted((ROOT / "pilot").iterdir()) if p.is_file()]
        for p in files:
            z.write(p, p.name)
    print("scripts.zip:", len(files), "files")

    with zipfile.ZipFile(OUT / "results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        n = add_tree(z, S2 / "pilot" / "data", "pilot/data")
        if args.src:
            with zipfile.ZipFile(ROOT / args.src) as prev:
                names = [m for m in prev.namelist() if m.startswith("results/") and not m.endswith("/")]
                for m in names:
                    z.writestr(m, prev.read(m))
            n += len(names)
            print("results from", args.src)
        else:
            n += add_tree(z, S2 / "results", "results")
            print("results from session 2")
    assert "results/masks/maxrank.json" in zipfile.ZipFile(OUT / "results.zip").namelist()
    print("results.zip:", n, "files,", round((OUT / "results.zip").stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
