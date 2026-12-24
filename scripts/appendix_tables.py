"""LaTeX rows for the appendix 'full test results' table (strict P / R / F1 and 95% CI half-width, all systems, four settings)."""
import glob, sys
from pathlib import Path
from species_ner import data, predictions
from species_ner.stats import bootstrap_ci
N = {"linnaeus": 7142, "s800": 1630}; gold = {d: data.load(d, "test") for d in N}
SETS = [("linnaeus", "linnaeus"), ("s800", "s800"), ("linnaeus", "s800"), ("s800", "linnaeus")]   # (source, target)
def llm(m, tgt, src, k):
    f = sorted(glob.glob(f"results/predictions/llm-{m}__shots={k}__source={src}__target={tgt}-test-n{N[tgt]}-seed0__prompt=P1b__cfg*.jsonl")); return predictions.read(Path(f[-1]))
def dic(name, src, tgt): return predictions.read(Path(f"results/predictions/dict-{name}__train={src}__test={tgt}-test.jsonl"))
ROWS = [("Train-lookup", lambda s, t: dic("train-lookup", s, t)), ("NCBI names", lambda s, t: dic("ncbi-basic", s, t)), ("NCBI rules v1", lambda s, t: dic("ncbi-rules", s, t)),
        ("\\ \\ + pruning", lambda s, t: dic("ncbi-pruned", s, t)), ("NCBI rules v2", lambda s, t: dic("ncbi-v2-rules", s, t)), ("\\ \\ + pruning", lambda s, t: dic("ncbi-v2-pruned", s, t)),
        ("Hybrid v2", lambda s, t: dic("ncbi-v2-hybrid", s, t)), "---",
        ("GPT, 0-shot", lambda s, t: llm("gpt-6.1-sol", t, t, 0)), ("GPT, 20-shot", lambda s, t: llm("gpt-6.1-sol", t, s, 20)),
        ("DeepSeek, 0-shot", lambda s, t: llm("deepseek-v4-pro", t, t, 0)), ("DeepSeek, 20-shot", lambda s, t: llm("deepseek-v4-pro", t, s, 20))]
out = []
for r in ROWS:
    if r == "---": out.append("\\hline"); continue
    lab, fn = r; cells = []
    for s, t in SETS:
        ci = bootstrap_ci(gold[t], fn(s, t), n=1000)
        P, R, F = ci["precision"]["point"], ci["recall"]["point"], ci["f1"]
        hw = max(F["hi"] - F["point"], F["point"] - F["lo"])
        cells += [f"{P:.3f}"[1:] if P < 1 else "1", f"{R:.3f}"[1:], f"{F['point']:.3f}"[1:], "$\\pm$" + f"{hw:.3f}"[1:]]
    out.append(lab + " & " + " & ".join(cells) + " \\\\")
tex = "\n".join(out); Path("results/appendix_full_results_rows.tex").write_text(tex + "\n"); print(tex)

# ---- error breakdown rows (in-domain, strict): boundary-only / false alarm / miss
from species_ner.evaluation import error_breakdown
ER = [("NCBI rules v2", lambda t: dic("ncbi-v2-rules", t, t)), ("Hybrid v2", lambda t: dic("ncbi-v2-hybrid", t, t)), ("GPT, 0-shot", lambda t: llm("gpt-6.1-sol", t, t, 0)),
      ("GPT, 20-shot", lambda t: llm("gpt-6.1-sol", t, t, 20)), ("DeepSeek, 0-shot", lambda t: llm("deepseek-v4-pro", t, t, 0)), ("DeepSeek, 20-shot", lambda t: llm("deepseek-v4-pro", t, t, 20))]
rows = []
for lab, fn in ER:
    cells = []
    for t in ("linnaeus", "s800"):
        e = error_breakdown(gold[t], fn(t)); cells += [str(e["boundary_only"]), str(e["pure_fp"]), str(e["pure_fn"])]
    rows.append(lab + " & " + " & ".join(cells) + " \\\\")
Path("results/appendix_error_rows.tex").write_text("\n".join(rows) + "\n"); print("\n".join(rows))
