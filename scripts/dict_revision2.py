"""Validate the combined v2 configs (B + C-nov + C-hyphen [+ D]) in all 4 source->target settings on validation."""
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
EXT = dict(nov=True, hyphen=True, strain=False)
names_v1 = b.assemble(g, use=USE, abbrev=True, plurals=True, human=True)
names_v2 = b.assemble(g, use=USE, abbrev=True, plurals=True, human="v2")
base = {"v1": DictionaryTagger(names_v1), "v2": DictionaryTagger(names_v2)}
rows = {}


def run(label, src, tgt, tagger, ext):
    preds = {}
    for s in dev[tgt]:
        sp = tagger.tag(s.tokens)
        preds[s.id] = extend_all(s.tokens, sp, **ext) if ext else sp
    r = evaluate(dev[tgt], preds, train=train[src])
    rows[f"{label}|{src}->{tgt}"] = r
    a, u, se = r["all"], r["unseen"], r["seen"]
    print(f"{label:16s} {src[0].upper()}->{tgt[0].upper()} P={fmt(a['precision'])} R={fmt(a['recall'])} F1={fmt(a['f1'])} | seenF1={fmt(se['f1'])} unseenF1={fmt(u['f1'])}", flush=True)


for src in data.DATASETS:
    t0 = time.time()
    mentions = {s.mention(sp) for s in train[src] for sp in s.spans}
    pruned = {}
    for v, nm in (("v1", names_v1), ("v2", names_v2)):
        pruned[v] = DictionaryTagger(nm, stoplist=learn_stoplist(base[v], train[src]))
    nm_h = names_v2 | mentions
    hyb_base = DictionaryTagger(nm_h)
    hybrid = DictionaryTagger(nm_h, stoplist=learn_stoplist(hyb_base, train[src]))
    for tgt in data.DATASETS:
        run("v1-rules", src, tgt, base["v1"], None)
        run("v2-rules", src, tgt, base["v2"], EXT)
        run("v1-pruned", src, tgt, pruned["v1"], None)
        run("v2-pruned", src, tgt, pruned["v2"], EXT)
        run("v2-hybrid(+D)", src, tgt, hybrid, EXT)
    print(f"  [src={src} {time.time()-t0:.0f}s]", flush=True)
Path(f"results/dict_revision2_{split}.json").write_text(json.dumps(rows, indent=1))
