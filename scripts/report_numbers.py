"""Recompute every number our parts of the final report rely on, straight from the saved test predictions.
Unseen/seen recall uses the same definition as the BERT side (lowercased gold mention string in the SOURCE training set)."""
import glob, json
from pathlib import Path
from species_ner import data, predictions
from species_ner.evaluation import evaluate
N = {"linnaeus": 7142, "s800": 1630}
PERSON8 = {"patient", "patients", "people", "persons", "children", "women", "men", "participants"}
gold = {d: data.load(d, "test") for d in N}
train = {d: data.load(d, "train") for d in N}
trs = {d: {s.mention(sp).lower() for s in train[d] for sp in s.spans} for d in N}
def llm(m, tgt, src, k):
    f = sorted(glob.glob(f"results/predictions/llm-{m}__shots={k}__source={src}__target={tgt}-test-n{N[tgt]}-seed0__prompt=P1b__cfg*.jsonl")); return predictions.read(Path(f[-1]))
def dic(name, src, tgt): return predictions.read(Path(f"results/predictions/dict-{name}__train={src}__test={tgt}-test.jsonl"))
def prf(tgt, pred):
    tp = fp = fn = 0
    for s in gold[tgt]:
        p = set(map(tuple, pred.get(s.id, []))); g = set(map(tuple, s.spans)); tp += len(p & g); fp += len(p - g); fn += len(g - p)
    P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
    return P, R, 2 * P * R / (P + R) if P + R else 0
def seen_unseen(tgt, src, pred):
    c = {"seen": [0, 0], "unseen": [0, 0]}
    for s in gold[tgt]:
        p = set(map(tuple, pred.get(s.id, [])))
        for sp in s.spans:
            k = "seen" if s.mention(sp).lower() in trs[src] else "unseen"; c[k][1] += 1; c[k][0] += tuple(sp) in p
    return {k: (a / b if b else None, b) for k, (a, b) in c.items()}
SETS = [("linnaeus", "linnaeus"), ("s800", "s800"), ("linnaeus", "s800"), ("s800", "linnaeus")]   # (source, target)
systems = {
 "NCBI rules v2": lambda src, tgt: dic("ncbi-v2-rules", src, tgt),
 "NCBI hybrid v2": lambda src, tgt: dic("ncbi-v2-hybrid", src, tgt),
 "GPT 0-shot": lambda src, tgt: llm("gpt-6.1-sol", tgt, tgt, 0),
 "GPT 20-shot": lambda src, tgt: llm("gpt-6.1-sol", tgt, src, 20),
 "DeepSeek 0-shot": lambda src, tgt: llm("deepseek-v4-pro", tgt, tgt, 0),
 "DeepSeek 20-shot": lambda src, tgt: llm("deepseek-v4-pro", tgt, src, 20),
}
out = {}
for name, fn in systems.items():
    for src, tgt in SETS:
        if "0-shot" in name and src != tgt and not (name.endswith("0-shot")): pass
        pred = fn(src, tgt); P, R, F = prf(tgt, pred); su = seen_unseen(tgt, src, pred)
        out[f"{name}|{src}>{tgt}"] = dict(P=P, R=R, F1=F, seen=su["seen"][0], n_seen=su["seen"][1], unseen=su["unseen"][0], n_unseen=su["unseen"][1])
        print(f"{name:18s} {src[0].upper()}->{tgt[0].upper()}  P {P:.3f} R {R:.3f} F1 {F:.3f} | seen {su['seen'][0]:.3f} (n={su['seen'][1]}) unseen {su['unseen'][0]:.3f} (n={su['unseen'][1]})")
# person-word split (8 terms) on LINNAEUS test
print("\nperson-word recall on LINNAEUS test (8 terms; other = all remaining mentions)")
cond = [("0-shot", 0, "linnaeus"), ("20 ex. from S", 20, "s800"), ("20 ex. from L", 20, "linnaeus")]
pw = {}
for m in ("gpt-6.1-sol", "deepseek-v4-pro"):
    for lab, k, src in cond:
        pred = llm(m, "linnaeus", src, k); r = {"person": [0, 0], "other": [0, 0]}
        for s in gold["linnaeus"]:
            p = set(map(tuple, pred.get(s.id, [])))
            for sp in s.spans:
                key = "person" if s.mention(sp).lower() in PERSON8 else "other"; r[key][1] += 1; r[key][0] += tuple(sp) in p
        pw[f"{m}|{lab}"] = {k2: (a / b, a, b) for k2, (a, b) in r.items()}
        print(f"{m:16s} {lab:14s} person {r['person'][0]}/{r['person'][1]} = {100*r['person'][0]/r['person'][1]:.1f}%   other {r['other'][0]}/{r['other'][1]} = {100*r['other'][0]/r['other'][1]:.1f}%")
npers = sum(1 for s in gold["linnaeus"] for sp in s.spans if s.mention(sp).lower() in PERSON8); ntot = sum(len(s.spans) for s in gold["linnaeus"])
print(f"\nperson8 mentions {npers}/{ntot} = {100*npers/ntot:.1f}%; recall ceiling for a model that never tags them: {100*(1-npers/ntot):.1f}%")
# S800 test occurrences of the 8 terms (tokens), all unannotated
print("S800 test tokens in 8 terms:", sum(1 for s in gold["s800"] for t in s.tokens if t.lower() in PERSON8))
Path("results/report_numbers.json").write_text(json.dumps({"systems": out, "person8": pw}, indent=1))
