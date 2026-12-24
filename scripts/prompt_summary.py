"""Table of the P0/P1/P2 comparison from results/llm/*__prompt=P*.json (validation, n=300)."""
import json, re, sys
from pathlib import Path
rows = []
for f in sorted(Path("results/llm").glob("*__prompt=P*__cfg*.json")):
    m = re.match(r"llm-(.+?)__shots=(\d+)__source=(\w+)__target=(\w+)-(\w+)-n(\d+)-seed(\d+)__prompt=(P\d)", f.name)
    if not m or int(m[6]) < 200: continue
    model, shots, src, tgt, split, n, seed, prompt = m.groups()
    d = json.loads(f.read_text()); res = d.get("metrics"); st = d["stats"]
    if not res: rows.append((tgt, model, shots, prompt, None, None, None, None, None, None, st, d["status"])); continue
    g = lambda k, q: res[k][q] if k in res else None
    rows.append((tgt, model, shots, prompt, g("all","precision"), g("all","recall"), g("all","f1"), g("seen","f1"), g("unseen","f1"), res["all"]["n_gold"], st, d["status"]))
f = lambda x: "  n/a" if x is None else f"{x:.3f}"
print(f"{'target':9s}{'model':18s}{'k':>2s} {'prompt':6s}{'P':>6s}{'R':>6s}{'F1':>6s}{'seenF1':>7s}{'unseenF1':>9s}{'gold':>5s}{'out/call':>9s}{'cached%':>8s}{'cost$':>7s}  status")
for tgt, model, shots, prompt, P, R, F1, sF, uF, ng, st, status in sorted(rows, key=lambda r: (r[0], r[1], r[2], r[3])):
    calls = max(st["api_calls"], 1)
    print(f"{tgt:9s}{model:18s}{shots:>2s} {prompt:6s}{f(P):>6s}{f(R):>6s}{f(F1):>6s}{f(sF):>7s}{f(uF):>9s}{str(ng or ''):>5s}{st.get('new_output_tokens',0)/calls:9.1f}{100*st['cached_tokens']/max(st['input_tokens'],1):8.0f}{st['cost_usd']:7.3f}  {status[:30]}")
