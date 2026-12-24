"""Categorised error analysis on the TEST predictions (strict errors; frozen runs). Output: results/error_analysis_test.json + printed summary.
Categories: boundary (same organism, other span) / pure false alarm (no overlapping gold) / pure miss (no overlapping prediction)."""
import glob, json, re
from collections import Counter, defaultdict
from pathlib import Path
from species_ner import data, predictions

PERSON = {"patient", "patients", "people", "persons", "person", "children", "women", "woman", "men", "man", "participants", "participant", "boys", "girls", "infants", "subjects",
          "individuals", "controls", "adults", "child", "volunteers", "mothers"}
GROUP = {"bacteria", "bacterium", "fungi", "fungus", "fungal", "virus", "viruses", "viral", "plants", "plant", "animals", "animal", "mammals", "bacterial", "microbes", "pathogens", "organisms"}
HIGHER = re.compile(r"(aceae|ales|idae|viridae|ineae|mycota|mycetes|bacteria|phyta|oidea|ota)$", re.I)

def ov(a, b): return a[0] < b[1] and b[0] < a[1]

def kind(m: str, gold_side: bool) -> str:
    low, toks = m.lower(), m.split()
    if low in PERSON or (len(toks) == 1 and low in PERSON): return "person word (patients, people, subjects, ...)"
    if low in ("human", "humans"): return "'human' / 'humans'"
    if low in GROUP: return "group word / adjective (bacteria, fungal, ...)"
    if len(toks) == 1 and HIGHER.search(m) and m[0].isupper(): return "higher taxon (family / order / class)"
    if re.fullmatch(r"[A-Z](\s?\.\s?| )[a-z]+", m): return "abbreviated binomial (E . coli)"
    if any(c.isdigit() for c in m): return "strain / code with digits"
    if len(toks) == 1 and re.fullmatch(r"[A-Z]{2,}[a-z]*", m): return "acronym (virus-like: HCV, SIVmac)"
    if len(toks) == 1 and re.fullmatch(r"[A-Z][a-z]+", m): return "single capitalised name (genus-like)"
    if re.fullmatch(r"[A-Z][a-z]+ [a-z]+( [a-z]+)?", m): return "capitalised binomial (Genus species)"
    if m.lower() == m: return "lowercase common name / word"
    return "other"

def boundary_type(gt, pt):
    g, p = " ".join(gt).lower(), " ".join(pt).lower()
    if g.startswith(p):
        tail = g[len(p):].strip()
        if re.match(r"sp\b|nov\b|gen\b", tail): return "gold has trailing 'sp . nov .'"
        if re.match(r"strain|strains|isolate|serotype", tail) or any(c.isdigit() for c in tail): return "gold continues with strain / code"
        return "gold longer (other)"
    if p.startswith(g):
        tail = p[len(g):].strip()
        return "prediction adds a strain tail" if re.match(r"strain|strains|isolate|serotype", tail) else "prediction longer (other)"
    return "other partial overlap"

RUNS = {  # label -> (target, file glob)
    "gpt-6.1-sol zero-shot": ("{t}", "llm-gpt-6.1-sol__shots=0__source={t}__target={t}-test-n{n}-seed0__prompt=P1b__cfg*.jsonl"),
    "gpt-6.1-sol in-domain k=20": ("{t}", "llm-gpt-6.1-sol__shots=20__source={t}__target={t}-test-n{n}-seed0__prompt=P1b__cfg*.jsonl"),
    "deepseek-v4-pro zero-shot": ("{t}", "llm-deepseek-v4-pro__shots=0__source={t}__target={t}-test-n{n}-seed0__prompt=P1b__cfg*.jsonl"),
    "NCBI dictionary v2 rules": ("{t}", "dict-ncbi-v2-rules__train={t}__test={t}-test.jsonl"),
}
N = {"linnaeus": 7142, "s800": 1630}
out = {}
for tgt, n in N.items():
    gold = data.load(tgt, "test")
    for label, (_, pat) in RUNS.items():
        f = sorted(glob.glob("results/predictions/" + pat.format(t=tgt, n=n)))
        if not f: continue
        pred = predictions.read(Path(f[-1]))
        cats, ex = defaultdict(Counter), defaultdict(Counter)
        tp = 0
        for s in gold:
            g, p = set(s.spans), set(pred.get(s.id, []))
            tp += len(g & p); wrong, missed = p - g, g - p; used = set()
            for x in sorted(wrong):
                y = next((y for y in sorted(missed) if ov(x, y)), None)
                if y is not None:
                    k = boundary_type(s.tokens[y[0]:y[1]], s.tokens[x[0]:x[1]]); cats["boundary-only"][k] += 1; ex["boundary-only|" + k][f"gold='{s.mention(y)}' pred='{s.mention(x)}'"] += 1; used.add(y)
                else:
                    k = kind(s.mention(x), False); cats["false alarm"][k] += 1; ex["false alarm|" + k][s.mention(x)] += 1
            for y in sorted(missed - used):
                k = kind(s.mention(y), True); cats["miss"][k] += 1; ex["miss|" + k][s.mention(y)] += 1
        out[f"{tgt}|{label}"] = {"tp": tp, "gold": sum(len(s.spans) for s in gold), "cats": {t: dict(c) for t, c in cats.items()},
                                 "examples": {k: v.most_common(6) for k, v in ex.items()}}
Path("results/error_analysis_test.json").write_text(json.dumps(out, indent=1))
for key, r in out.items():
    tgt, label = key.split("|"); tot = {t: sum(c.values()) for t, c in r["cats"].items()}
    print(f"\n=== {tgt} | {label}: correct {r['tp']}/{r['gold']} | boundary-only {tot.get('boundary-only', 0)}, false alarms {tot.get('false alarm', 0)}, misses {tot.get('miss', 0)}")
    for t in ("miss", "false alarm", "boundary-only"):
        for k, v in sorted(r["cats"].get(t, {}).items(), key=lambda kv: -kv[1])[:4]:
            print(f"   {t:13s} {v:4d}  {k:44s} e.g. {[e for e, _ in r['examples'][t + '|' + k][:3]]}")
