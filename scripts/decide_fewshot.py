"""Apply the PRE-REGISTERED rule for the cross-dataset few-shot check (report/worklog.md): final few-shot prompts use P1b unless bare P0+examples has a
higher MEAN strict F1 over the 4 model x setting cells by >= 0.010. Also compares each k=20 run with zero-shot P1b on the SAME sentences."""
import glob, random, sys
from pathlib import Path
from species_ner import data, predictions
from species_ner.evaluation import error_breakdown, evaluate
from species_ner.stats import paired_bootstrap

NB = int(sys.argv[1]) if len(sys.argv) > 1 else 500
SETTINGS = [("s800", "linnaeus", 400, 830), ("linnaeus", "s800", 600, 4078)]    # target, example source, n sampled, full split size
MODELS = ["gpt-6.1-sol", "deepseek-v4-pro"]
def load(m, shots, src, tgt, n, pr):
    f = sorted(glob.glob(f"results/predictions/llm-{m}__shots={shots}__source={src}__target={tgt}-validation-n{n}-seed0__prompt={pr}__cfg*.jsonl"))
    return predictions.read(Path(f[-1])) if f else None
rows, missing = {}, []
print(f"{'target <- examples':22s}{'model':16s}{'prompt':7s}{'strict F1':>10s}{'canon.':>8s}{'overlap':>8s}  boundary/FP/FN   | zero-shot P1b same sentences: F1  paired diff (k20 - zero) [95% CI]")
for tgt, src, n, full in SETTINGS:
    sub = random.Random(0).sample(data.load(tgt, "validation"), n)
    for m in MODELS:
        zs = load(m, 0, tgt, tgt, full, "P1b")
        for pr in ("P0", "P1b"):
            p = load(m, 20, src, tgt, n, pr)
            if p is None or len(p) < n or zs is None:
                missing.append((tgt, m, pr)); continue
            s = evaluate(sub, p)["all"]["f1"]; c = evaluate(sub, p, mode="canonical")["all"]["f1"]; o = evaluate(sub, p, mode="overlap")["all"]["f1"]
            rows[(tgt, m, pr)] = s; eb = error_breakdown(sub, p)
            extra = ""
            if pr == "P1b":
                d = paired_bootstrap(sub, p, {k: zs.get(k, []) for k in p}, n=NB)
                extra = f"   | {evaluate(sub, {k: zs.get(k, []) for k in p})['all']['f1']:.3f}  {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"
            print(f"{tgt+' <- '+src:22s}{m:16s}{pr:7s}{s:10.3f}{c:8.3f}{o:8.3f}  {eb['boundary_only']:3d}/{eb['pure_fp']:3d}/{eb['pure_fn']:3d}{extra}")
if missing:
    print("\nINCOMPLETE:", missing); sys.exit(1)
m0 = sum(v for k, v in rows.items() if k[2] == "P0") / 4; m1 = sum(v for k, v in rows.items() if k[2] == "P1b") / 4
print(f"\nmean strict F1 over the 4 cells: bare P0+examples {m0:.4f} | P1b+examples {m1:.4f} | P0 - P1b = {m0-m1:+.4f}  (P0 must exceed P1b by >= +0.0100 to be chosen)")
print("VERDICT:", "use P0 for the final few-shot runs" if m0 - m1 >= 0.010 else "KEEP P1b for the final few-shot runs")
