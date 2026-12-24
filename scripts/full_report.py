"""Extended evaluation of finished LLM prompt-comparison runs (validation, n=300): strict / overlap / canonical F1 with bootstrap
CIs, the strict-error breakdown, overlap-aware seen/unseen F1, and paired P0->P1->P2 differences. Usage: python scripts/full_report.py [n_boot]"""
import glob, random, re, sys
from collections import defaultdict
from pathlib import Path
from species_ner import data, predictions
from species_ner.evaluation import error_breakdown, evaluate, fmt
from species_ner.stats import bootstrap_ci, paired_bootstrap

NB = int(sys.argv[1]) if len(sys.argv) > 1 else 300
runs = defaultdict(dict)                      # (target, model) -> {prompt: (subset sentences, predictions, train)}
for f in sorted(glob.glob("results/predictions/llm-*__shots=0__source=*-validation-n300-seed0__prompt=P*__cfg*.jsonl")):
    m = re.match(r"llm-(.+?)__shots=0__source=(\w+)__target=(\w+)-validation-n300-seed0__prompt=(P\d)", Path(f).name)
    model, src, tgt, prompt = m.groups()
    pred = predictions.read(Path(f))
    if len(pred) < 290:
        continue
    sub = random.Random(0).sample(data.load(tgt, "validation"), 300)
    runs[(tgt, model)][prompt] = (sub, pred, data.load(src, "train"))

print(f"{'target':9s}{'model':25s}{'pr':3s} {'strict F1 [95% CI]':24s}{'overlap':>8s}{'canon.':>7s}  {'seenF1':>7s}{'unseenF1':>9s}  boundary/FP/FN")
for (tgt, model), byp in sorted(runs.items()):
    for prompt, (sub, pred, train) in sorted(byp.items()):
        st = evaluate(sub, pred, train=train, seen_by="overlap"); ov = evaluate(sub, pred, mode="overlap")["all"]["f1"]
        ca = evaluate(sub, pred, mode="canonical")["all"]["f1"]; ci = bootstrap_ci(sub, pred, n=NB)["f1"]; eb = error_breakdown(sub, pred)
        print(f"{tgt:9s}{model:25s}{prompt:3s} {st['all']['f1']:.3f} [{ci['lo']:.3f}-{ci['hi']:.3f}]    {ov:8.3f}{ca:7.3f}  {fmt(st['seen']['f1']):>7s}{fmt(st['unseen']['f1']):>9s}  {eb['boundary_only']:3d}/{eb['pure_fp']:3d}/{eb['pure_fn']:3d}")

print("\npaired bootstrap, strict F1 difference (A - B), 95% CI; p = share of resamples where A is not better than B")
for (tgt, model), byp in sorted(runs.items()):
    for a, b in (("P1", "P0"), ("P2", "P1")):
        if a in byp and b in byp:
            sub = byp[a][0]; d = paired_bootstrap(sub, byp[a][1], byp[b][1], n=NB)
            print(f"  {tgt:9s}{model:25s}{a}-{b}: {d['diff']:+.3f}  [{d['lo']:+.3f}, {d['hi']:+.3f}]  p={d['p_not_better']:.3f}")
