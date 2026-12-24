"""Categorised error analysis of the frozen `ncbi-rules` dictionary (default: validation split).

Each strict-match error is assigned to exactly one category:
  boundary_*   gold and prediction overlap but spans differ (counts as 1 FN + 1 FP in strict scoring)
  fn_*         gold mention with no overlapping prediction (pure miss)
  fp_*         prediction with no overlapping gold mention (pure false alarm)
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from species_ner import data
from species_ner.dictionary import DictionaryTagger
from species_ner.dictionary import build_ncbi as b
from species_ner.dictionary.expand import HUMAN_TERMS

split = sys.argv[1] if len(sys.argv) > 1 else "validation"
HUMAN = set(HUMAN_TERMS)


def overlap(a, c):
    return a[0] < c[1] and c[0] < a[1]


def shape(m: str) -> str:
    """Rule-based surface category of a mention string (tokens space-joined)."""
    toks = m.split()
    if re.fullmatch(r"[A-Z](\s?\.\s?| )[a-z]+", m):
        return "abbreviated binomial"
    if any(c.isdigit() for c in m):
        return "strain / code with digits"
    if len(toks) == 1 and re.fullmatch(r"[A-Z]{2,}[a-z]*", m):
        return "acronym (virus-like, e.g. HCMV, SIVmac)"
    if len(toks) == 1 and re.fullmatch(r"[A-Z][a-z]+", m):
        return "single capitalised name (genus-like)"
    if re.fullmatch(r"[A-Z][a-z]+ [a-z]+( [a-z]+)?", m):
        return "capitalised binomial"
    if m.lower() == m:
        return "lowercase common name / word"
    return "other"


def boundary_type(gold_toks, pred_toks) -> str:
    g, p = " ".join(gold_toks).lower(), " ".join(pred_toks).lower()
    if g.startswith(p):
        tail = g[len(p):].strip()
        if re.match(r"sp\b|nov\b|gen\b", tail):
            return "boundary: gold has trailing 'sp. nov.'-style text"
        if any(c.isdigit() for c in tail):
            return "boundary: gold continues with strain/code"
        return "boundary: gold longer (other tail)"
    if p.startswith(g):
        return "boundary: prediction longer than gold"
    if g.endswith(p) or p.endswith(g):
        return "boundary: head/tail mismatch"
    return "boundary: other partial overlap"


g = b.groups(b.load_names(exclude_junk_divisions=True))
tagger = DictionaryTagger(b.assemble(g, use=("sci", "common", "acronym"), abbrev=True, plurals=True, human=True))
result = {}
for d in data.DATASETS:
    cat, ex = Counter(), defaultdict(Counter)
    tp = 0
    for s in data.load(d, split):
        gold, pred = set(s.spans), tagger.tag(s.tokens)
        used = set()
        for sp in sorted(gold):
            if sp in pred:
                tp += 1
                used.add(sp)
                continue
            ov = [p for p in pred if overlap(sp, p)]
            if ov:
                k = boundary_type(s.tokens[sp[0]:sp[1]], s.tokens[ov[0][0]:ov[0][1]])
                used.update(ov)
                cat[k] += 1
                ex[k][f"gold='{s.mention(sp)}' pred='{s.mention(ov[0])}'"] += 1
            else:
                k = f"FN: {shape(s.mention(sp))}"
                cat[k] += 1
                ex[k][s.mention(sp)] += 1
        for sp in pred:
            if sp in used or sp in gold:
                continue
            m = s.mention(sp)
            k = "FP: human term (annotation convention)" if m.lower() in HUMAN else f"FP: {shape(m)}"
            cat[k] += 1
            ex[k][m] += 1
    n_fn_like = sum(v for k, v in cat.items() if not k.startswith("FP"))
    n_fp_like = sum(v for k, v in cat.items() if k.startswith("FP")) + sum(v for k, v in cat.items() if k.startswith("boundary"))
    print(f"\n=== {d} ({split}): TP={tp}  gold-side errors={n_fn_like}  pred-side errors={n_fp_like}")
    total = sum(cat.values())
    for k, v in sorted(cat.items(), key=lambda kv: (kv[0].split(':')[0] != 'boundary', -kv[1]) if False else -kv[1]):
        print(f"  {v:4d} {v/total:5.1%}  {k:55s} e.g. {[e for e, _ in ex[k].most_common(4)]}")
    result[d] = {"tp": tp, "categories": dict(cat), "examples": {k: ex[k].most_common(8) for k in cat}}
Path("results").mkdir(exist_ok=True)
Path(f"results/error_analysis_{split}.json").write_text(json.dumps(result, indent=1))
