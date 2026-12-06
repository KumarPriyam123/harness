"""Write report-provisional.md for a harness run that stopped early (for example a CLI usage limit).

    python provisional_report.py runs/<run dir>

Uses the last complete draft and its reviews, the latest position of each agent, the latest question/answer
exchange, and the source catalog rebuilt the same way lib/debate.mjs builds it (unique URLs in the order
positions reported them, numbered S1, S2, ...). The rebuilt IDs are checked against the IDs in the transcript.
"""
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
ev = [json.loads(line) for line in open(run / "transcript.jsonl", encoding="utf-8") if line.strip()]

catalog = []  # dicts: id, title, url, claims [(agent, claim)]
for e in ev:
    if e.get("kind") != "position":
        continue
    ids = []
    for item in e.get("evidence", []):
        src = next((s for s in catalog if s["url"] == item["url"]), None)
        if src is None:
            src = dict(id=f"S{len(catalog) + 1}", title=item["title"], url=item["url"], claims=[])
            catalog.append(src)
        if (e["from"], item["claim"]) not in src["claims"]:
            src["claims"].append((e["from"], item["claim"]))
        ids.append(src["id"])
    if e.get("sources") and e["sources"] != ids:
        raise SystemExit(f"source IDs do not match the transcript for round {e.get('round')} {e['from']}")

drafts = [i for i, e in enumerate(ev) if e.get("kind") == "draft"]
if not drafts:
    raise SystemExit("no draft in this run yet")
di = drafts[-1]
draft = ev[di]
reviews = [e for e in ev[di + 1:] if e.get("kind") == "review" and e.get("round") == draft.get("round")]
stop = (next((e for e in reversed(ev) if e.get("kind") == "turn_failed"), None)
        or next((e for e in reversed(ev) if e.get("kind") == "failed"), None))
last_round = max(e.get("round") or 0 for e in ev)

why = ""
if stop:
    err = stop.get("error", "")
    who = stop.get("from") or "an agent"
    why = f": {who} hit its usage limit" if "usage limit" in err else f": {who} failed ({err[:200].strip()})"
md = [f"# Provisional report ({run.name})", ""]
md += [f"The run stopped in round {last_round}{why}. Below is the last complete draft (round {draft.get('round')}, written by {draft.get('from')}) with its "
       "reviews, then each agent's latest position and the latest exchange. Full record: transcript.jsonl.", ""]
md += ["## Hypothesis", "", draft["hypothesis"], "", "## Ranked experiments", ""]
for f in draft["findings"]:
    srcs = ", ".join(f.get("sources", []))
    md += [f"- {f['claim']}" + (f" (sources: {srcs})" if srcs else ""), ""]
md += ["## Dissent", "", draft["dissent"], "", "## Decisive test", "", draft["test"], "", "## Reviews", ""]
for r in reviews:
    md += [f"- **{r['from']} ({r['verdict']})** {r['reason']}", "", f"  Next question: {r.get('nextQuestion', '')}", ""]

later = ev[di + 1:]
latest_pos = {}
for e in later:
    if e.get("kind") == "position":
        latest_pos[e["from"]] = e
if latest_pos:
    md += ["## Positions after the draft", ""]
    for agent, e in latest_pos.items():
        md += [f"### {agent} (round {e.get('round')})", "", e["position"], "", f"Uncertainty: {e.get('uncertainty', '')}", ""]
qa = [e for e in later if e.get("kind") in ("question", "answer")]
if qa:
    md += ["## Latest questions and answers", ""]
    for e in qa:
        text = e.get("question") or e.get("answer")
        md += [f"**{e['kind']}, {e['from']} → {e['to']}:** {text}", ""]

md += ["## Source catalog", ""]
for s in catalog:
    md += [f"- **{s['id']}** [{s['title']}]({s['url']})"]
    for agent, claim in s["claims"]:
        md += [f"  - {agent}: {claim}"]
out = run / "report-provisional.md"
out.write_text("\n".join(md) + "\n", encoding="utf-8")
print(f"wrote {out} ({len(catalog)} sources, draft round {draft.get('round')}, {len(reviews)} reviews)")
