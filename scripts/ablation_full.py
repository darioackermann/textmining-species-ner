"""Prompt ablation on the FULL validation splits (zero-shot, in-domain source): strict / canonical / overlap F1 with bootstrap CIs, seen/unseen
(overlap-aware), error breakdown, and paired differences between consecutive prompts. Usage: python scripts/ablation_full.py [n_boot]"""
import glob, re, sys
from pathlib import Path
from species_ner import data, predictions
from species_ner.evaluation import error_breakdown, evaluate, fmt
from species_ner.stats import bootstrap_ci, paired_bootstrap

NB = int(sys.argv[1]) if len(sys.argv) > 1 else 300
FULL = {"linnaeus": 4078, "s800": 830}
MODELS, PROMPTS = ["gpt-6.1-sol", "deepseek-v4-pro"], ["P0", "P1", "P1b", "P2"]
print(f"{'dataset':9s}{'model':16s}{'prompt':7s}{'strict F1 [95% CI]':24s}{'canon.':>7s}{'overlap':>8s}{'seenF1':>8s}{'unseenF1':>9s}   boundary/FP/FN")
for ds in ("linnaeus", "s800"):
    gold, train = data.load(ds, "validation"), data.load(ds, "train")
    for m in MODELS:
        P = {}
        for pr in PROMPTS:
            f = sorted(glob.glob(f"results/predictions/llm-{m}__shots=0__source={ds}__target={ds}-validation-n{FULL[ds]}-seed0__prompt={pr}__cfg*.jsonl"))
            if f and len(predictions.read(Path(f[-1]))) >= FULL[ds]:
                P[pr] = predictions.read(Path(f[-1]))
        for pr, pred in P.items():
            st = evaluate(gold, pred, train=train, seen_by="overlap"); ci = bootstrap_ci(gold, pred, n=NB)["f1"]; eb = error_breakdown(gold, pred)
            print(f"{ds:9s}{m:16s}{pr:7s}{st['all']['f1']:.3f} [{ci['lo']:.3f}-{ci['hi']:.3f}]    {evaluate(gold, pred, mode='canonical')['all']['f1']:7.3f}"
                  f"{evaluate(gold, pred, mode='overlap')['all']['f1']:8.3f}{fmt(st['seen']['f1']):>8s}{fmt(st['unseen']['f1']):>9s}   {eb['boundary_only']:3d}/{eb['pure_fp']:3d}/{eb['pure_fn']:3d}")
        for a, b in (("P1", "P0"), ("P1b", "P1"), ("P2", "P1b")):
            if a in P and b in P:
                d = paired_bootstrap(gold, P[a], P[b], n=NB)
                print(f"{'':25s}{a:>4s} - {b:<4s} {d['diff']:+.3f}  [{d['lo']:+.3f}, {d['hi']:+.3f}]")
    print()
