"""Compact, ACL-sized figures for the final report (text width 6.3in, font 7pt). Usage: uv run --extra viz python scripts/make_report_figures.py [outdir]
Numbers: validation ablation = scripts/ablation_full.py; ladder = results/dict_fair_check.txt (test); person-word recall = results/report_numbers.json (scripts/report_numbers.py)."""
import json, sys
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from species_ner import data

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "report/final_figures"); OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, BASE = "#191919", "#555555", "#e7e7e7", "#c2c2c2"
C = {"sol": "#257de0", "ds": "#f47230", "dict": "#00b894", "L": "#6a4ce2", "S": "#008a17"}
plt.rcParams.update({"font.size": 7, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.fontsize": 6.5})
NAME = {"linnaeus": "LINNAEUS", "s800": "Species-800"}

# ---- A: prompt ablation on the full validation splits (zero-shot, strict F1, 95% CI)
AB = {("linnaeus", "sol"): [(.805, .778, .833), (.805, .779, .831), (.820, .795, .848), (.935, .916, .949)], ("linnaeus", "ds"): [(.808, .782, .833), (.795, .764, .821), (.809, .781, .837), (.929, .911, .944)],
      ("s800", "sol"): [(.695, .647, .742), (.759, .708, .799), (.763, .713, .810), (.769, .722, .810)], ("s800", "ds"): [(.707, .662, .755), (.747, .707, .794), (.770, .724, .815), (.772, .733, .812)]}
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.0), sharey=True)
for ax, tgt in zip(axes, NAME):
    for j, (m, col) in enumerate((("sol", C["sol"]), ("ds", C["ds"]))):
        for i, (f, lo, hi) in enumerate(AB[(tgt, m)]):
            x = i + (j - 0.5) * 0.36; ax.bar(x, f, width=0.34, color=col, zorder=2); ax.plot([x, x], [lo, hi], color=INK2, lw=0.9, zorder=3); ax.text(x, hi + 0.01, f"{f:.2f}", ha="center", fontsize=6, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(["P0\nbare", "P1\nguidelines", "P1b\nno strain", "P2\noracle"]); ax.set_ylim(0.5, 1.03); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.set_title(NAME[tgt] + " (validation)")
axes[0].set_ylabel("strict F1, zero-shot"); axes[1].legend(handles=[Patch(color=C["sol"], label="GPT-6.1-Sol"), Patch(color=C["ds"], label="DeepSeek-V4-Pro")], frameon=False, loc="upper left", ncol=2)
fig.tight_layout(pad=0.4); fig.savefig(OUT / "fig_prompt_ablation.png"); plt.close(fig)

# ---- B: dictionary knowledge ladder (test, strict F1)
LAD = {"linnaeus": [.441, .509, .667, .667, .809, .901, .901], "s800": [.505, .536, .650, .650, .645, .640, .662]}
REF = {"linnaeus": (.714, .880), "s800": (.730, .724)}
XL = ["raw\nNCBI", "+junk\nfilter", "+abbr.\nplurals", "+human", "+patient\nwoman", "+person\nwords", "+span\next."]
fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.1), sharey=True)
for ax, tgt in zip(axes, NAME):
    v = LAD[tgt]; ax.bar(range(7), v, width=0.62, color=C["dict"], zorder=2)
    for i, x in enumerate(v): ax.text(i, x + 0.01, f"{x:.2f}", ha="center", fontsize=6, color=INK)
    for val, ls in ((REF[tgt][0], "--"), (REF[tgt][1], ":")): ax.axhline(val, color=C["sol"], ls=ls, lw=1.1, zorder=3)
    if tgt == "linnaeus":
        ax.text(-0.45, REF[tgt][1] + 0.008, f"GPT 20 in-domain ex. {REF[tgt][1]:.2f}", fontsize=6, color=C["sol"], va="bottom"); ax.text(-0.45, REF[tgt][0] + 0.008, f"GPT zero-shot {REF[tgt][0]:.2f}", fontsize=6, color=C["sol"], va="bottom")
    else: ax.text(-0.45, 0.745, f"GPT zero-shot {REF[tgt][0]:.2f} (dashed), 20 in-domain ex. {REF[tgt][1]:.2f} (dotted)", fontsize=6, color=C["sol"], va="bottom")
    ax.set_xticks(range(7)); ax.set_xticklabels(XL, fontsize=5.6); ax.set_ylim(0.3, 1.0); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.set_title(NAME[tgt] + " (test)")
axes[0].set_ylabel("strict F1 of the\ntraining-free dictionary")
fig.tight_layout(pad=0.4); fig.savefig(OUT / "fig_dictionary_ladder.png"); plt.close(fig)

# ---- C: conventions: (a) share of occurrences annotated per word (train), (b) LLM recall on person-word mentions of LINNAEUS test
WORDS = ["patients", "patient", "people", "children", "women", "men", "participants", "persons", "human", "subjects", "individuals", "mice", "yeast", "bacteria"]
share = {}
for ds in NAME:
    tag, un = Counter(), Counter()
    for s in data.load(ds, "train"):
        t = {i for sp in s.spans for i in range(*sp)}
        for i, w in enumerate(s.tokens):
            if w.lower() in WORDS: (tag if i in t else un)[w.lower()] += 1
    share[ds] = (tag, un)
R = json.load(open("results/report_numbers.json"))["person8"]
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw={"width_ratios": [1.15, 1]})
n = len(WORDS)
for i, w in enumerate(WORDS):
    y = n - 1 - i; pts = []
    for ds, mk, col in (("linnaeus", "o", C["L"]), ("s800", "D", C["S"])):
        tg, un = share[ds][0][w], share[ds][1][w]
        if tg + un: pts.append(100 * tg / (tg + un)); a.scatter(pts[-1], y, s=22, marker=mk, color=col, zorder=3, edgecolor="white", linewidth=0.5)
    if len(pts) == 2: a.plot(pts, [y, y], color=BASE, lw=1.2, zorder=1)
    a.text(-4, y, f"{w} ({share['linnaeus'][0][w] + share['linnaeus'][1][w]}/{share['s800'][0][w] + share['s800'][1][w]})", ha="right", va="center", fontsize=6.3, color=INK)
a.set_ylim(-0.7, n - 0.3); a.set_xlim(-2, 102); a.set_yticks([]); a.spines["left"].set_visible(False); a.xaxis.grid(True, color=GRID, lw=0.5); a.set_axisbelow(True)
a.set_xlabel("occurrences annotated as species mention, train (%)")
a.legend(handles=[Line2D([], [], marker="o", color=C["L"], ls="", label="LINNAEUS"), Line2D([], [], marker="D", color=C["S"], ls="", label="Species-800")], frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.30), ncol=1)
conds = [("0-shot", "0-shot"), ("20 ex. from S800", "20 ex. from S"), ("20 ex. from LINNAEUS", "20 ex. from L")]
for j, (m, col, nm) in enumerate((("gpt-6.1-sol", C["sol"], "GPT-6.1-Sol"), ("deepseek-v4-pro", C["ds"], "DeepSeek-V4-Pro"))):
    for i, (cl, key) in enumerate(conds):
        v = 100 * R[f"{m}|{key}"]["person"][0]; x = i + (j - 0.5) * 0.36
        b.bar(x, v, width=0.34, color=col, zorder=2); b.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=6.3, color=INK)
b.set_xticks(range(3)); b.set_xticklabels([c[0].replace(" from", "\nfrom") for c in conds]); b.set_ylim(0, 112); b.yaxis.grid(True, color=GRID, lw=0.5); b.set_axisbelow(True)
b.set_ylabel("recall on the 465 person-word\nmentions of LINNAEUS test (%)"); b.legend(handles=[Patch(color=C["sol"], label="GPT-6.1-Sol"), Patch(color=C["ds"], label="DeepSeek-V4-Pro")], frameon=False, loc="upper left")
a.set_title("(a) Which words are annotated (n LINNAEUS/S800)", loc="left", fontsize=7); b.set_title("(b) Person words: LLM recall", loc="left", fontsize=7)
fig.tight_layout(pad=0.4); fig.savefig(OUT / "fig_conventions.png"); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.png")))
