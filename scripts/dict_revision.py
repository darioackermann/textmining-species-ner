"""Candidate fixes B (human list), C (span extension), D (train-augmented) as ablations on validation."""
import json
import sys
import time
from pathlib import Path
from species_ner import data
from species_ner.dictionary import DictionaryTagger
from species_ner.dictionary import build_ncbi as b
from species_ner.dictionary.postprocess import extend_all
from species_ner.dictionary.prune import learn_stoplist
from species_ner.evaluation import evaluate, fmt

split = sys.argv[1] if len(sys.argv) > 1 else "validation"
g = b.groups(b.load_names(exclude_junk_divisions=True))
USE = ("sci", "common", "acronym")
train = {d: data.load(d, "train") for d in data.DATASETS}
dev = {d: data.load(d, split) for d in data.DATASETS}
train_mentions = {d: {s.mention(sp) for s in train[d] for sp in s.spans} for d in data.DATASETS}

# name: (human, extension kwargs or None, augment with train mentions)
CANDS = {
    "base":            ("v1", None, False),
    "B: human v2":     ("v2", None, False),
    "C-nov":           ("v1", dict(nov=True, hyphen=False, strain=False), False),
    "C-hyphen":        ("v1", dict(nov=False, hyphen=True, strain=False), False),
    "C-strain":        ("v1", dict(nov=False, hyphen=False, strain=True), False),
    "C-all":           ("v1", dict(), False),
    "D: train-aug":    ("v1", None, True),
    "B+C-all":         ("v2", dict(), False),
    "B+C-all+D":       ("v2", dict(), True),
}
base_f1 = {}
rows = {}
for prune in (False, True):
    for name, (human, ext, aug) in CANDS.items():
        label = f"{'pruned' if prune else 'rules'} | {name}"
        t0 = time.time()
        for d in data.DATASETS:
            names = b.assemble(g, use=USE, abbrev=True, plurals=True, human=True if human == "v1" else "v2",
                               extra=train_mentions[d] if aug else ())
            tagger = DictionaryTagger(names)
            if prune:
                tagger = DictionaryTagger(names, stoplist=learn_stoplist(tagger, train[d]))
            preds = {}
            for s in dev[d]:
                sp = tagger.tag(s.tokens)
                preds[s.id] = extend_all(s.tokens, sp, **ext) if ext is not None else sp
            r = evaluate(dev[d], preds, train=train[d]); ov = evaluate(dev[d], preds, mode="overlap")
            rows[f"{label}|{d}"] = {"strict": r, "overlap": ov["all"]}
            a = r["all"]
            key = (prune, d)
            if name == "base":
                base_f1[key] = a["f1"]
            delta = a["f1"] - base_f1[key]
            print(f"{label:28s} {d:9s} P={fmt(a['precision'])} R={fmt(a['recall'])} F1={fmt(a['f1'])} ({delta:+.3f}) overlapF1={fmt(ov['all']['f1'])} unseenF1={fmt(r['unseen']['f1'])}")
        print(f"  [{time.time()-t0:.0f}s]")
Path("results").mkdir(exist_ok=True)
Path(f"results/dict_revision_{split}.json").write_text(json.dumps(rows, indent=1))
