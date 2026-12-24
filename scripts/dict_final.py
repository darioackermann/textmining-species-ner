"""Frozen dictionary configs -> test-split grid (run once after tuning on validation).

Variants (config chosen on validation, see report/worklog.md):
  ncbi-basic   sci+common+acronym, no expansions, raw NCBI            (training-free)
  ncbi-rules   + abbreviations, plurals, human terms, division filter (training-free)
  ncbi-pruned  ncbi-rules + stoplist learned on the *source* train split (weakly supervised)
  train-lookup memorisation baseline
Settings: source (train) -> target (test): L->L, S->S, L->S, S->L.
"""
import json
from pathlib import Path
from species_ner import data, predictions
from species_ner.dictionary import DictionaryTagger, from_training_data
from species_ner.dictionary import build_ncbi as b
from species_ner.dictionary.prune import learn_stoplist
from species_ner.evaluation import evaluate, fmt

R = Path("results")
g_raw = b.groups()
g_div = b.groups(b.load_names(exclude_junk_divisions=True))
USE = ("sci", "common", "acronym")
names = {
    "ncbi-basic": b.assemble(g_raw, use=USE),
    "ncbi-rules": b.assemble(g_div, use=USE, abbrev=True, plurals=True, human=True),
}
taggers = {k: DictionaryTagger(v) for k, v in names.items()}
train = {d: data.load(d, "train") for d in data.DATASETS}
test = {d: data.load(d, "test") for d in data.DATASETS}
out = {}
for src in data.DATASETS:
    methods = {
        "train-lookup": from_training_data(train[src]),
        "ncbi-basic": taggers["ncbi-basic"],
        "ncbi-rules": taggers["ncbi-rules"],
        "ncbi-pruned": DictionaryTagger(names["ncbi-rules"], stoplist=learn_stoplist(taggers["ncbi-rules"], train[src])),
    }
    for tgt in data.DATASETS:
        for m, tagger in methods.items():
            preds = {s.id: tagger.tag(s.tokens) for s in test[tgt]}
            tag = f"dict-{m}__train={src}__test={tgt}-test"
            predictions.write(R / "predictions" / f"{tag}.jsonl", preds)
            res = {"strict": evaluate(test[tgt], preds, train=train[src]),
                   "overlap": evaluate(test[tgt], preds, train=train[src], mode="overlap")}
            out[tag] = res
            (R / f"{tag}.json").write_text(json.dumps(res, indent=1))
            a, s, u = (res["strict"][k] for k in ("all", "seen", "unseen"))
            print(f"{m:13s} {src[:1].upper()}->{tgt[:1].upper()}  P={fmt(a['precision'])} R={fmt(a['recall'])} F1={fmt(a['f1'])} | seen F1={fmt(s['f1'])} (n={s['n_gold']}) unseen P={fmt(u['precision'])} R={fmt(u['recall'])} F1={fmt(u['f1'])} (n_pred={u['n_pred']}, n={u['n_gold']}) | overlapF1={fmt(res['overlap']['all']['f1'])}")
(R / "dict_final_test.json").write_text(json.dumps(out, indent=1))
