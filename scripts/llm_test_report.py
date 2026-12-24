"""FINAL LLM results on TEST (frozen protocol, prompt P1b): strict (+95% CI) / canonical / overlap F1, P/R, seen/unseen (overlap-aware), error breakdown,
paired comparisons few-shot vs zero-shot and LLM vs dictionary. Usage: python scripts/llm_test_report.py [n_boot] > results/llm_test_report.txt"""
import glob, sys
from pathlib import Path
from species_ner import data, predictions
from species_ner.evaluation import error_breakdown, evaluate
from species_ner.stats import bootstrap_ci, paired_bootstrap

NB = int(sys.argv[1]) if len(sys.argv) > 1 else 300
N = {"linnaeus": 7142, "s800": 1630}
MODELS = ["gpt-6.1-sol", "deepseek-v4-pro"]
CONFIGS = [("zero-shot L", "linnaeus", "linnaeus", 0), ("zero-shot S", "s800", "s800", 0), ("L->L k=20", "linnaeus", "linnaeus", 20), ("S->S k=20", "s800", "s800", 20),
           ("L->S k=20", "s800", "linnaeus", 20), ("S->L k=20", "linnaeus", "s800", 20)]       # (name, target, examples/train source, k)
gold = {d: data.load(d, "test") for d in N}; train = {d: data.load(d, "train") for d in N}
def llm(m, tgt, src, k):
    f = sorted(glob.glob(f"results/predictions/llm-{m}__shots={k}__source={src}__target={tgt}-test-n{N[tgt]}-seed0__prompt=P1b__cfg*.jsonl"))
    p = predictions.read(Path(f[-1])); assert len(p) == N[tgt], (m, tgt, src, k, len(p)); return p
def dic(name, tgt):   # training-free dictionaries: predictions do not depend on the source
    return predictions.read(Path(glob.glob(f"results/predictions/dict-{name}__train={tgt}__test={tgt}-test.jsonl")[0]))
P = {(m, c[0]): llm(m, c[1], c[2], c[3]) for m in MODELS for c in CONFIGS}
print("FINAL TEST RESULTS, LLMs, prompt P1b (strict F1 [95% CI] | canonical | overlap | P | R | seen F1 | unseen F1 | boundary/FP/FN)")
for m in MODELS:
    for name, tgt, src, k in CONFIGS:
        g, p = gold[tgt], P[(m, name)]; st = evaluate(g, p, train=train[src], seen_by="overlap"); ci = bootstrap_ci(g, p, n=NB)["f1"]; eb = error_breakdown(g, p)
        print(f"{m:16s}{name:13s} {st['all']['f1']:.3f} [{ci['lo']:.3f}-{ci['hi']:.3f}] | {evaluate(g, p, mode='canonical')['all']['f1']:.3f} | {evaluate(g, p, mode='overlap')['all']['f1']:.3f}"
              f" | P {st['all']['precision']:.3f} R {st['all']['recall']:.3f} | seen {st['seen']['f1']:.3f} | unseen {st['unseen']['f1']:.3f} | {eb['boundary_only']}/{eb['pure_fp']}/{eb['pure_fn']}")
print("\nPAIRED: few-shot minus zero-shot (strict F1 difference [95% CI])")
for m in MODELS:
    for name, tgt, src, k in CONFIGS[2:]:
        z = P[(m, "zero-shot L" if tgt == "linnaeus" else "zero-shot S")]
        d = paired_bootstrap(gold[tgt], P[(m, name)], z, n=NB); print(f"  {m:16s}{name:11s} {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
print("\nPAIRED: deepseek-v4-pro minus gpt-6.1-sol (strict F1)")
for name, tgt, src, k in CONFIGS:
    d = paired_bootstrap(gold[tgt], P[("deepseek-v4-pro", name)], P[("gpt-6.1-sol", name)], n=NB); print(f"  {name:13s} {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
print("\nPAIRED: best LLM configuration per target minus dictionary (strict F1)")
for tgt in N:
    for dn in ("ncbi-rules", "ncbi-v2-rules", "ncbi-v2-hybrid"):
        dp = dic(dn, tgt) if dn != "ncbi-v2-hybrid" else predictions.read(Path(glob.glob(f"results/predictions/dict-ncbi-v2-hybrid__train={tgt}__test={tgt}-test.jsonl")[0]))
        for m in MODELS:
            cands = [c for c in CONFIGS if c[1] == tgt and c[2] == tgt]      # in-domain settings only (zero-shot and k=20)
            best = max(cands, key=lambda c: evaluate(gold[tgt], P[(m, c[0])])["all"]["f1"])
            d = paired_bootstrap(gold[tgt], P[(m, best[0])], dp, n=NB)
            print(f"  {tgt:9s}{m:16s}{best[0]:13s} vs {dn:15s} {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
