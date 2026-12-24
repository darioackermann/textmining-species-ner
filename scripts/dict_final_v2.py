"""POST-HOC revision (v2) of the frozen dictionary configs, run once on test. v1 rows stay untouched.

v2-rules   : human list without subject(s)/volunteer(s) + span extension (sp. nov., acronym-N)   [training-free]
v2-pruned  : v2-rules + stoplist learned on source train                                        [weakly supervised]
v2-hybrid  : v2-rules + source-train mentions added to the dictionary + stoplist                [supervised hybrid]
Chosen on validation (report/worklog.md) AFTER the v1 test run -> disclose as post-hoc.
"""
import json
from pathlib import Path
from species_ner import data, predictions
from species_ner.dictionary import DictionaryTagger
from species_ner.dictionary import build_ncbi as b
from species_ner.dictionary.postprocess import extend_all
from species_ner.dictionary.prune import learn_stoplist
from species_ner.evaluation import evaluate, fmt

R = Path("results")
EXT = dict(nov=True, hyphen=True, strain=False)
g = b.groups(b.load_names(exclude_junk_divisions=True))
names = b.assemble(g, use=("sci", "common", "acronym"), abbrev=True, plurals=True, human="v2")
rules = DictionaryTagger(names)
train = {d: data.load(d, "train") for d in data.DATASETS}
test = {d: data.load(d, "test") for d in data.DATASETS}
out = {}
for src in data.DATASETS:
    mentions = {s.mention(sp) for s in train[src] for sp in s.spans}
    hyb_names = names | mentions
    methods = {
        "v2-rules": rules,
        "v2-pruned": DictionaryTagger(names, stoplist=learn_stoplist(rules, train[src])),
        "v2-hybrid": DictionaryTagger(hyb_names, stoplist=learn_stoplist(DictionaryTagger(hyb_names), train[src])),
    }
    for tgt in data.DATASETS:
        for m, tagger in methods.items():
            preds = {s.id: extend_all(s.tokens, tagger.tag(s.tokens), **EXT) for s in test[tgt]}
            tag = f"dict-ncbi-{m}__train={src}__test={tgt}-test"
            predictions.write(R / "predictions" / f"{tag}.jsonl", preds)
            res = {"strict": evaluate(test[tgt], preds, train=train[src]),
                   "overlap": evaluate(test[tgt], preds, train=train[src], mode="overlap")}
            out[tag] = res
            (R / f"{tag}.json").write_text(json.dumps(res, indent=1))
            a, s, u = (res["strict"][k] for k in ("all", "seen", "unseen"))
            print(f"{m:10s} {src[0].upper()}->{tgt[0].upper()} P={fmt(a['precision'])} R={fmt(a['recall'])} F1={fmt(a['f1'])} | seenF1={fmt(s['f1'])} unseenF1={fmt(u['f1'])} | overlapF1={fmt(res['overlap']['all']['f1'])}", flush=True)
(R / "dict_final_v2_test.json").write_text(json.dumps(out, indent=1))
