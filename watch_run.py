"""Follow a harness run as it happens: prints each transcript event in readable form.

    python watch_run.py            # newest run in runs/
    python watch_run.py <run dir>  # a specific run

Ctrl+C to stop. Shows who spoke, what kind of step it was, and the first part of the text.
"""
import json
import sys
import time
from pathlib import Path

WIDTH = 1500  # characters of each long field to show

if len(sys.argv) > 1:
    run = Path(sys.argv[1])
else:
    runs = [p for p in Path(__file__).with_name("runs").glob("research-*") if p.is_dir()]
    run = max(runs, key=lambda p: p.stat().st_mtime)
path = run / "transcript.jsonl"
print(f"Following {path}\n", flush=True)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

pos = 0
while True:
    if path.exists():
        with open(path, "rb") as f:
            f.seek(pos)
            for raw in f:
                if not raw.endswith(b"\n"):
                    break  # partial line; read it next time
                pos += len(raw)
                e = json.loads(raw.decode("utf-8"))
                head = " ".join(f"{k}={e[k]}" for k in ("time", "round", "kind", "from", "to", "vote")
                                if k in e)
                print("=" * 100 + "\n" + head)
                for k, v in e.items():
                    if k in ("time", "round", "kind", "from", "to", "vote", "topic"):
                        continue
                    text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                    print(f"  [{k}] {text[:WIDTH]}{' ...' if len(text) > WIDTH else ''}")
                print(flush=True)
    time.sleep(5)
