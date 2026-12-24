"""Apply the PRE-REGISTERED P1 vs P1b decision rule (report/worklog.md, written before the runs were launched) to the full validation runs.

Default = P1. Switch to P1b only if ALL hold:
  (1) mean strict F1 over the 4 model x dataset cells is higher for P1b by >= 0.010
  (2) mean canonical F1 of P1b is not lower than that of P1
  (3) for neither model does P1b have lower strict F1 than P1 in BOTH datasets
Usage: python scripts/decide_prompt.py [n_boot]
"""
import glob, re, sys
from pathlib import Path
from species_ner import data, predictions
from species_ner.evaluation import error_breakdown, evaluate
from species_ner.stats import paired_bootstrap

NB = int(sys.argv[1]) if len(sys.argv) > 1 else 300
MODELS, DATASETS = ["gpt-6.1-sol", "deepseek-v4-pro"], ["linnaeus", "s800"]
FULL = {"linnaeus": 4078, "s800": 830}
cells, missing = {}, []
for m in MODELS:
    for ds in DATASETS:
        gold = data.load(ds, "validation")
        for pr in ("P1", "P1b"):
            f = sorted(glob.glob(f"results/predictions/llm-{m}__shots=0__source={ds}__target={ds}-validation-n{FULL[ds]}-seed0__prompt={pr}__cfg*.jsonl"))
            if not f:
                missing.append((m, ds, pr)); continue
            pred = predictions.read(Path(f[-1]))
            if len(pred) < FULL[ds]:
                missing.append((m, ds, pr)); continue
            cells[(m, ds, pr)] = (gold, pred)
if missing:
    print("INCOMPLETE, cannot apply the rule yet:", missing); sys.exit(1)

print(f"{'model':16s}{'dataset':9s}{'prompt':7s}{'strict F1':>10s}{'canonical':>10s}{'overlap':>8s}   boundary/FP/FN      paired strict diff P1b-P1 [95% CI]")
rows = {}
for m in MODELS:
    for ds in DATASETS:
        for pr in ("P1", "P1b"):
            gold, pred = cells[(m, ds, pr)]
            rows[(m, ds, pr)] = (evaluate(gold, pred)["all"]["f1"], evaluate(gold, pred, mode="canonical")["all"]["f1"], evaluate(gold, pred, mode="overlap")["all"]["f1"])
            eb = error_breakdown(gold, pred)
            extra = ""
            if pr == "P1b":
                d = paired_bootstrap(gold, pred, cells[(m, ds, "P1")][1], n=NB)
                extra = f"   {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"
            s, c, o = rows[(m, ds, pr)]
            print(f"{m:16s}{ds:9s}{pr:7s}{s:10.3f}{c:10.3f}{o:8.3f}   {eb['boundary_only']:4d}/{eb['pure_fp']:4d}/{eb['pure_fn']:4d}{extra}")

mean = lambda pr, i: sum(rows[(m, ds, pr)][i] for m in MODELS for ds in DATASETS) / 4
d_strict, d_canon = mean("P1b", 0) - mean("P1", 0), mean("P1b", 1) - mean("P1", 1)
c1 = d_strict >= 0.010
c2 = d_canon >= 0.0
bad = [m for m in MODELS if all(rows[(m, ds, "P1b")][0] < rows[(m, ds, "P1")][0] for ds in DATASETS)]
c3 = not bad
print(f"\n(1) mean strict F1: P1 {mean('P1',0):.4f}  P1b {mean('P1b',0):.4f}  diff {d_strict:+.4f}  (need >= +0.0100)  -> {'PASS' if c1 else 'FAIL'}")
print(f"(2) mean canonical F1: P1 {mean('P1',1):.4f}  P1b {mean('P1b',1):.4f}  diff {d_canon:+.4f}  (need >= 0)        -> {'PASS' if c2 else 'FAIL'}")
print(f"(3) models where P1b is lower in BOTH datasets: {bad or 'none'}                                -> {'PASS' if c3 else 'FAIL'}")
print("\nVERDICT:", "SWITCH to P1b (all three criteria hold)" if (c1 and c2 and c3) else "KEEP P1 (default; at least one criterion failed)")
