"""Ablation ladder for the NCBI dictionary on a dev split (default: validation)."""
import json, sys, time
from pathlib import Path
from species_ner import data
from species_ner.dictionary import DictionaryTagger
from species_ner.dictionary import build_ncbi as b
from species_ner.evaluation import evaluate, fmt

split = sys.argv[1] if len(sys.argv) > 1 else "validation"
from species_ner.dictionary.prune import learn_stoplist
g_raw = b.groups()
g_div = b.groups(b.load_names(exclude_junk_divisions=True))
BASE = dict(use=("sci", "common", "acronym"), abbrev=True, plurals=True, human=True)
LADDER = {  # name: (groups, assemble kwargs, prune-on-train?)
    "sci":        (g_raw, dict(use=("sci",)), False),
    "+common":    (g_raw, dict(use=("sci", "common")), False),
    "+acronym":   (g_raw, dict(use=("sci", "common", "acronym")), False),
    "+abbrev":    (g_raw, dict(use=("sci", "common", "acronym"), abbrev=True), False),
    "+plurals":   (g_raw, dict(use=("sci", "common", "acronym"), abbrev=True, plurals=True), False),
    "+human":     (g_raw, BASE, False),
    "+divfilter": (g_div, BASE, False),
    "+prune":     (g_div, BASE, True),
    "+genus(neg)": (g_div, dict(BASE, use=BASE["use"] + ("genus",)), True),
}
train = {d: data.load(d, "train") for d in data.DATASETS}
dev = {d: data.load(d, split) for d in data.DATASETS}
rows = {}
for name, (g, cfg, prune) in LADDER.items():
    t0 = time.time()
    names = b.assemble(g, **cfg)
    base = DictionaryTagger(names)
    for d in data.DATASETS:
        tagger = DictionaryTagger(names, stoplist=learn_stoplist(base, train[d])) if prune else base
        preds = {s.id: tagger.tag(s.tokens) for s in dev[d]}
        r = evaluate(dev[d], preds, train=train[d])
        rows[f"{name}|{d}"] = r
        a = r["all"]; u = r["unseen"]
        print(f"{name:12s} {d:9s} size={len(tagger.entries):8d} P={fmt(a['precision'])} R={fmt(a['recall'])} F1={fmt(a['f1'])} | unseen R={fmt(u['recall'])} P={fmt(u['precision'])}  ({time.time()-t0:.0f}s)")
Path("results").mkdir(exist_ok=True)
Path(f"results/dict_ladder_{split}.json").write_text(json.dumps(rows, indent=1))
