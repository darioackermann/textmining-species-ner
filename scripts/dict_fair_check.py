"""Knowledge ladder for the training-free NCBI dictionary (post-hoc analysis): how much of the score comes from corpus-informed engineering?
Evaluated on validation and test, strict / canonical / overlap F1 + P/R. Usage: python scripts/dict_fair_check.py > results/dict_fair_check.txt"""
from species_ner import data
from species_ner.dictionary import DictionaryTagger
from species_ner.dictionary import build_ncbi as b
from species_ner.dictionary.expand import HUMAN_TERMS_V2
from species_ner.dictionary.postprocess import extend_all
from species_ner.evaluation import evaluate
from species_ner.stats import bootstrap_ci

USE = ("sci", "common", "acronym")
g_raw, g_div = b.groups(), b.groups(b.load_names(exclude_junk_divisions=True))
LIT = ["human", "humans", "patient", "patients", "woman", "women"]            # Gerner et al. 2010: extra human synonyms "such as 'patient' and 'woman'"
LADDER = [  # label, groups, assemble kwargs, span extension
    ("V0 raw NCBI names (sci+common+acronym)", g_raw, dict(use=USE), False),
    ("V1 + junk-division filter", g_div, dict(use=USE), False),
    ("V2 + abbreviations + plurals (generic heuristics)", g_div, dict(use=USE, abbrev=True, plurals=True), False),
    ("V3 + 'human(s)' only", g_div, dict(use=USE, abbrev=True, plurals=True, human=["human", "humans"]), False),
    ("V4 + literature-minimal human words (patient, woman)", g_div, dict(use=USE, abbrev=True, plurals=True, human=LIT), False),
    ("V5 + full person-word list (engineered on LINNAEUS train/val)", g_div, dict(use=USE, abbrev=True, plurals=True, human="v2"), False),
    ("V6 + span extension = frozen v2 rules", g_div, dict(use=USE, abbrev=True, plurals=True, human="v2"), True),
]
splits = {(d, s): data.load(d, s) for d in ("linnaeus", "s800") for s in ("validation", "test")}
rows = {}
for label, g, kw, ext in LADDER:
    tagger = DictionaryTagger(b.assemble(g, **kw))
    for (d, s), sents in splits.items():
        pred = {x.id: (extend_all(x.tokens, tagger.tag(x.tokens), nov=True, hyphen=True, strain=False) if ext else tagger.tag(x.tokens)) for x in sents}
        st, ca, ov = (evaluate(sents, pred, mode=m)["all"] for m in ("strict", "canonical", "overlap"))
        ci = bootstrap_ci(sents, pred, n=200)["f1"] if s == "test" else None
        rows[(label, d, s)] = (st, ca["f1"], ov["f1"], ci)
    print("done", label, flush=True)
print("\nstrict F1 (canonical / overlap in brackets), P and R for strict")
print(f"{'variant':64s}{'LINNAEUS val':>22s}{'LINNAEUS test [95% CI]':>34s}{'S800 val':>22s}{'S800 test [95% CI]':>34s}")
for label, *_ in LADDER:
    cells = []
    for d, s in (("linnaeus", "validation"), ("linnaeus", "test"), ("s800", "validation"), ("s800", "test")):
        st, ca, ov, ci = rows[(label, d, s)]
        cells.append(f"{st['f1']:.3f} ({ca:.2f}/{ov:.2f})" + (f" [{ci['lo']:.2f}-{ci['hi']:.2f}]" if ci else ""))
    print(f"{label:64s}{cells[0]:>22s}{cells[1]:>34s}{cells[2]:>22s}{cells[3]:>34s}")
print("\nprecision / recall (strict), test:")
for label, *_ in LADDER:
    print(f"{label:64s}" + "".join(f"{d:>10s} P {rows[(label, d, 'test')][0]['precision']:.2f} R {rows[(label, d, 'test')][0]['recall']:.2f}   " for d in ("linnaeus", "s800")))
