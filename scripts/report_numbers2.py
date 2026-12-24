"""Metrics table (strict/canonical/overlap) and paired bootstrap contrasts for the final report (test, 2000 resamples)."""
import glob
from pathlib import Path
from species_ner import data, predictions
from species_ner.evaluation import evaluate
from species_ner.stats import bootstrap_ci, paired_bootstrap
N = {"linnaeus": 7142, "s800": 1630}; gold = {d: data.load(d, "test") for d in N}
def llm(m, tgt, src, k):
    f = sorted(glob.glob(f"results/predictions/llm-{m}__shots={k}__source={src}__target={tgt}-test-n{N[tgt]}-seed0__prompt=P1b__cfg*.jsonl")); return predictions.read(Path(f[-1]))
def dic(name, src, tgt): return predictions.read(Path(f"results/predictions/dict-{name}__train={src}__test={tgt}-test.jsonl"))
B = 2000
print("== strict / canonical / overlap (in-domain)")
for lab, fn in [("rules v2", lambda t: dic("ncbi-v2-rules", t, t)), ("hybrid v2", lambda t: dic("ncbi-v2-hybrid", t, t)), ("GPT 0", lambda t: llm("gpt-6.1-sol", t, t, 0)), ("GPT 20", lambda t: llm("gpt-6.1-sol", t, t, 20)),
                ("DS 0", lambda t: llm("deepseek-v4-pro", t, t, 0)), ("DS 20", lambda t: llm("deepseek-v4-pro", t, t, 20))]:
    row = []
    for t in N:
        row += [evaluate(gold[t], fn(t), mode=m)["all"]["f1"] for m in ("strict", "canonical", "overlap")]
    print(f"{lab:10s}", " ".join(f"{x:.3f}" for x in row))
print("== CI of strict F1 (95%)")
for lab, t, p in [("GPT20 L", "linnaeus", llm("gpt-6.1-sol", "linnaeus", "linnaeus", 20)), ("hybrid L", "linnaeus", dic("ncbi-v2-hybrid", "linnaeus", "linnaeus")), ("GPT0 S", "s800", llm("gpt-6.1-sol", "s800", "s800", 0))]:
    c = bootstrap_ci(gold[t], p, n=B)["f1"]; print(lab, c)
print("== paired: B minus A (strict F1)")
def pb(lab, t, a, b):
    r = paired_bootstrap(gold[t], a, b, n=B); print(f"{lab:48s}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
for m, nm in (("gpt-6.1-sol", "GPT"), ("deepseek-v4-pro", "DS")):
    pb(f"{nm} L->L 20ex - 0shot", "linnaeus", llm(m, "linnaeus", "linnaeus", 0), llm(m, "linnaeus", "linnaeus", 20))
    pb(f"{nm} S->S 20ex - 0shot", "s800", llm(m, "s800", "s800", 0), llm(m, "s800", "s800", 20))
    pb(f"{nm} L->S 20ex - 0shot", "s800", llm(m, "s800", "s800", 0), llm(m, "s800", "linnaeus", 20))
    pb(f"{nm} S->L 20ex - 0shot", "linnaeus", llm(m, "linnaeus", "linnaeus", 0), llm(m, "linnaeus", "s800", 20))
pb("S800: GPT0 - rules v2", "s800", dic("ncbi-v2-rules", "s800", "s800"), llm("gpt-6.1-sol", "s800", "s800", 0))
pb("S800: GPT0 - hybrid v2", "s800", dic("ncbi-v2-hybrid", "s800", "s800"), llm("gpt-6.1-sol", "s800", "s800", 0))
pb("L: GPT20 - rules v2", "linnaeus", dic("ncbi-v2-rules", "linnaeus", "linnaeus"), llm("gpt-6.1-sol", "linnaeus", "linnaeus", 20))
pb("L: GPT20 - hybrid v2", "linnaeus", dic("ncbi-v2-hybrid", "linnaeus", "linnaeus"), llm("gpt-6.1-sol", "linnaeus", "linnaeus", 20))
pb("L: GPT20 - rules v1", "linnaeus", dic("ncbi-rules", "linnaeus", "linnaeus"), llm("gpt-6.1-sol", "linnaeus", "linnaeus", 20))
pb("L: hybrid - GPT20 (S->L cross) check hybrid S->L vs GPT S->L", "linnaeus", dic("ncbi-v2-hybrid", "s800", "linnaeus"), llm("gpt-6.1-sol", "linnaeus", "s800", 20))
