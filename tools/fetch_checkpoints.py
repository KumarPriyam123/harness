"""Download public checkpoints for CPU weight analysis, each into its own folder under models/.

Only config/tokenizer JSON and safetensors weights (no code files). Revisions are pinned; the CLC-sel revision is the
one current on 2026-12-07.
Run: python tools/fetch_checkpoints.py [name ...]   (default: all)
"""
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent / "models"
TARGETS = {
    "base": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "astra": ("RikiyaT/Qwen3.5-0.8B-weight-space-programming", "d1671a178705bcab7644806d23c535517f35723b"),
    "clcsel": ("zichuanxu/Qwen3.5-0.8B-CLC-sel", None),
    "base08b": ("Qwen/Qwen3.5-0.8B-Base", "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"),  # pretrained, before post-training
    "base2b": ("Qwen/Qwen3.5-2B-Base", "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"),  # 2x wider sibling (ancestry test)
}

if __name__ == "__main__":
    from huggingface_hub import HfApi
    for name, (repo, rev) in TARGETS.items():
        if sys.argv[1:] and name not in sys.argv[1:]:
            continue
        rev = rev or HfApi().model_info(repo).sha
        out = ROOT / name
        snapshot_download(repo_id=repo, revision=rev, local_dir=str(out), allow_patterns=["*.json", "*.safetensors"])
        (out / "REVISION.txt").write_text(f"{repo}@{rev}\n")
        print(name, repo, rev, sum(f.stat().st_size for f in out.rglob("*.safetensors")) / 1e9, "GB", flush=True)
