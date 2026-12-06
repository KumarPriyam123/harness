"""Step 1: download the base and released-edit checkpoints at pinned revisions.

Writes <work>/base and <work>/edited plus results/fetch_manifest.json with file hashes.
"""
import argparse

from pilot_common import (BASE_REPO, BASE_REV, EDIT_REPO, EDIT_REV, results_dir, sha256_file,
                          weights_path, work_dir, write_json)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-edited", action="store_true")
    args = ap.parse_args()
    from huggingface_hub import snapshot_download

    manifest = {}
    targets = [("base", BASE_REPO, BASE_REV)] + ([] if args.skip_edited else [("edited", EDIT_REPO, EDIT_REV)])
    for name, repo, rev in targets:
        out = work_dir() / name
        snapshot_download(repo_id=repo, revision=rev, local_dir=str(out),
                          allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors", "LICENSE"])
        w = weights_path(out)
        manifest[name] = dict(repo=repo, revision=rev, dir=str(out), weights=w.name, sha256=sha256_file(w))
        print(name, manifest[name])
    write_json(results_dir() / "fetch_manifest.json", manifest)


if __name__ == "__main__":
    main()
