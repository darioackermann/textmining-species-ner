"""Dictionary baselines on TEST, final evaluator: strict (+95% CI) / canonical / overlap F1, seen / unseen F1 (overlap-aware), precision / recall.
Reads results/predictions/dict-*.jsonl. Usage: python scripts/dict_report.py > results/dict_test_report.txt"""
import glob
from pathlib import Path
from species_ner import data, predictions
from species_ner.evaluation import evaluate
from species_ner.stats import bootstrap_ci
METHODS = [("train-lookup", "dict-train-lookup"), ("NCBI basic", "dict-ncbi-basic"), ("NCBI rules (v1)", "dict-ncbi-rules"), ("NCBI rules+pruning (v1)", "dict-ncbi-pruned"),
           ("NCBI rules (v2, post-hoc)", "dict-ncbi-v2-rules"), ("v2 + pruning", "dict-ncbi-v2-pruned"), ("v2 hybrid (+train mentions)", "dict-ncbi-v2-hybrid")]
SET = [("linnaeus", "linnaeus", "L->L"), ("s800", "s800", "S->S"), ("linnaeus", "s800", "L->S"), ("s800", "linnaeus", "S->L")]   # (train/source, test/target, name)
test = {d: data.load(d, "test") for d in ("linnaeus", "s800")}; train = {d: data.load(d, "train") for d in ("linnaeus", "s800")}
res = {}
for label, pre in METHODS:
    for src, tgt, nm in SET:
        f = glob.glob(f"results/predictions/{pre}__train={src}__test={tgt}-test.jsonl")
        if not f: continue
        pred = predictions.read(Path(f[0])); g = test[tgt]; st = evaluate(g, pred, train=train[src], seen_by="overlap")
        res[(label, nm)] = dict(strict=st["all"]["f1"], canon=evaluate(g, pred, mode="canonical")["all"]["f1"], ov=evaluate(g, pred, mode="overlap")["all"]["f1"],
                                seen=st["seen"]["f1"], unseen=st["unseen"]["f1"], p=st["all"]["precision"], r=st["all"]["recall"], ci=bootstrap_ci(g, pred, n=300)["f1"])
def table(title, key, ci=False):
    print(f"\n{title}\n{'method':30s}" + "".join(f"{n:>22s}" for _, _, n in SET))
    for label, _ in METHODS:
        cells = []
        for _, _, nm in SET:
            r = res.get((label, nm)); v = None if r is None else r[key]
            cells.append("n/a" if v is None else (f"{v:.3f} [{r['ci']['lo']:.2f}-{r['ci']['hi']:.2f}]" if ci else f"{v:.3f}"))
        print(f"{label:30s}" + "".join(f"{c:>22s}" for c in cells))
table("STRICT entity F1 on TEST (headline), 95% bootstrap CI", "strict", ci=True)
table("CANONICAL F1", "canon"); table("OVERLAP F1", "ov")
table("F1 on UNSEEN mentions only", "unseen"); table("F1 on SEEN mentions only", "seen")
print("\nPrecision / recall (strict):")
for label, _ in METHODS:
    print(f"{label:30s}" + "".join(f"{('P %.2f R %.2f' % (res[(label,nm)]['p'], res[(label,nm)]['r'])) if (label,nm) in res else 'n/a':>22s}" for _, _, nm in SET))
