"""Figures for the hand-over / report (test results + conventions). Usage: uv run --extra viz python scripts/make_figures.py
BERT rows appear automatically if results/predictions/bert-<name>__train=<src>__test=<tgt>-test.jsonl exist (same JSONL format)."""
import glob, re, sys
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from species_ner import data, predictions
from species_ner.evaluation import canonical_span, error_breakdown, evaluate
from species_ner.stats import bootstrap_ci

OUT = Path("report/handover/figures"); OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C = {"sol": "#257de0", "ds": "#f47230", "dict": "#00b894", "bert": "#f2a600", "L": "#6a4ce2", "S": "#008a17"}      # validated reference palette slots
plt.rcParams.update({"font.size": 10, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 200, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK})
N = {"linnaeus": 7142, "s800": 1630}; NAME = {"linnaeus": "LINNAEUS", "s800": "Species-800"}
gold = {d: data.load(d, "test") for d in N}
def llm(m, tgt, src, k):
    f = sorted(glob.glob(f"results/predictions/llm-{m}__shots={k}__source={src}__target={tgt}-test-n{N[tgt]}-seed0__prompt=P1b__cfg*.jsonl")); return predictions.read(Path(f[-1]))
def dic(name, tgt):
    return predictions.read(Path(glob.glob(f"results/predictions/dict-{name}__train={tgt}__test={tgt}-test.jsonl")[0]))
def methods(tgt):   # ordered (label, color, hatch, predictions)
    out = [("NCBI dictionary, rules (training-free)", C["dict"], "", dic("ncbi-v2-rules", tgt)), ("NCBI dictionary + train mentions (hybrid)", C["dict"], "///", dic("ncbi-v2-hybrid", tgt)),
           ("gpt-6.1-sol, zero-shot", C["sol"], "", llm("gpt-6.1-sol", tgt, tgt, 0)), ("gpt-6.1-sol, 20 examples (in-domain)", C["sol"], "///", llm("gpt-6.1-sol", tgt, tgt, 20)),
           ("deepseek-v4-pro, zero-shot", C["ds"], "", llm("deepseek-v4-pro", tgt, tgt, 0)), ("deepseek-v4-pro, 20 examples (in-domain)", C["ds"], "///", llm("deepseek-v4-pro", tgt, tgt, 20))]
    for f in sorted(glob.glob(f"results/predictions/bert-*__train={tgt}__test={tgt}-test.jsonl")):
        out.append((f"BERT ({Path(f).name.split('__')[0][5:]}, in-domain)", C["bert"], "", predictions.read(Path(f))))
    return out
def label_bars(ax, y, x, text, fs=9): ax.text(x, y, text, va="center", ha="left", fontsize=fs, color=INK)

# ---------- Fig 1: headline strict F1 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
for ax, tgt in zip(axes, N):
    ms = methods(tgt)
    for i, (lab, col, hatch, pred) in enumerate(ms):
        f1 = evaluate(gold[tgt], pred)["all"]["f1"]; ci = bootstrap_ci(gold[tgt], pred, n=200)["f1"]; y = len(ms) - 1 - i
        ax.barh(y, f1, height=0.62, color=col, hatch=hatch, edgecolor="white" if hatch else col, linewidth=0, zorder=2)
        ax.plot([ci["lo"], ci["hi"]], [y, y], color=INK2, lw=1.4, zorder=3); label_bars(ax, y, ci["hi"] + 0.012, f"{f1:.3f}")
    ax.set_yticks(range(len(ms))); ax.set_yticklabels([m[0] for m in ms][::-1]); ax.set_xlim(0, 1.05); ax.set_title(f"{NAME[tgt]} (test)"); ax.set_xlabel("strict entity F1 (bar), 95% CI (whisker)")
    ax.xaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
fig.suptitle("Strict F1 on the test splits: dictionary vs LLMs (hatched = uses training data or examples)", x=0.01, ha="left", fontweight="bold", color=INK)
fig.tight_layout(); fig.savefig(OUT / "fig1_headline_test_f1.png"); plt.close(fig)

# ---------- Fig 2: conventions - share of occurrences tagged, per corpus (train) ----------
WORDS = [("patients", "person words"), ("patient", ""), ("people", ""), ("children", ""), ("women", ""), ("men", ""), ("participants", ""), ("persons", ""), ("human", "'human'"), ("humans", ""),
         ("subjects", "other person words"), ("individuals", ""), ("controls", ""), ("adults", ""), ("mice", "animals / plants"), ("mouse", ""), ("yeast", ""), ("ants", ""), ("insects", ""), ("birds", ""), ("bacteria", "group words")]
share = {}
for ds in N:
    tag, un = Counter(), Counter()
    for s in data.load(ds, "train"):
        t = {i for sp in s.spans for i in range(*sp)}
        for i, w in enumerate(s.tokens):
            if w.lower() in {x for x, _ in WORDS} | {"ant"}: (tag if i in t else un)[w.lower()] += 1
    share[ds] = (tag, un)
fig, ax = plt.subplots(figsize=(8.6, 7.2)); n = len(WORDS)
for i, (w, grp) in enumerate(WORDS):
    y = n - 1 - i; vals = {}
    for ds in N:
        tag, un = share[ds]; tg, nt = tag[w] + (tag["ant"] if w == "ants" else 0), un[w] + (un["ant"] if w == "ants" else 0)
        vals[ds] = (100 * tg / (tg + nt) if tg + nt else None, tg + nt)
    pts = [v[0] for v in vals.values() if v[0] is not None]
    if len(pts) == 2: ax.plot(pts, [y, y], color=BASE, lw=2, zorder=1)
    for ds, mk, col in (("linnaeus", "o", C["L"]), ("s800", "D", C["S"])):
        if vals[ds][0] is not None: ax.scatter(vals[ds][0], y, s=58, marker=mk, color=col, zorder=3, edgecolor="white", linewidth=0.8)
    ax.text(-4, y, f"{w}  (n={vals['linnaeus'][1]} / {vals['s800'][1]})", ha="right", va="center", fontsize=9, color=INK)
ax.set_ylim(-0.7, n - 0.3); ax.set_xlim(-2, 102); ax.set_yticks([]); ax.set_xlabel("share of occurrences annotated as a species mention, in the TRAIN split (%)")
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.spines["left"].set_visible(False)
for y, lab in ((n - 0.4, None),): pass
for start, lab in ((0, "person words"), (8, "'human'"), (10, "other person words"), (14, "animals / plants"), (20, "group words")):
    ax.axhline(n - 0.5 - start, color=GRID, lw=1) if start else None
ax.legend(handles=[Line2D([], [], marker="o", color=C["L"], ls="", label="LINNAEUS"), Line2D([], [], marker="D", color=C["S"], ls="", label="Species-800")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
ax.set_title("The two corpora annotate different words", loc="left", pad=26); fig.subplots_adjust(left=0.38, right=0.97, top=0.9)
fig.savefig(OUT / "fig2_conventions_words.png"); plt.close(fig)

# ---------- Fig 3: LINNAEUS person-word recall under different conditions ----------
PERSON = {"patient", "patients", "people", "persons", "person", "children", "women", "woman", "men", "man", "participants", "participant", "boys", "girls", "infants"}
def recall_split(pred):
    r = {"person": [0, 0], "other": [0, 0]}
    for s in gold["linnaeus"]:
        p = set(pred.get(s.id, []))
        for sp in s.spans:
            k = "person" if s.mention(sp).lower() in PERSON else "other"; r[k][1] += 1; r[k][0] += sp in p
    return {k: 100 * a / b for k, (a, b) in r.items()}, {k: b for k, (a, b) in r.items()}
conds = [("zero-shot", 0, "linnaeus"), ("20 examples\nfrom S800", 20, "s800"), ("20 examples\nfrom LINNAEUS", 20, "linnaeus")]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True); cnt = None
for ax, kind, ttl in zip(axes, ("person", "other"), ("mentions of person words (patients, people, children, ...)", "all other mentions")):
    for j, (m, col, nm) in enumerate((("gpt-6.1-sol", C["sol"], "gpt-6.1-sol"), ("deepseek-v4-pro", C["ds"], "deepseek-v4-pro"))):
        for i, (cl, k, src) in enumerate(conds):
            rec, cnt = recall_split(llm(m, "linnaeus", src, k)); ax.bar(i + (j - 0.5) * 0.36, rec[kind], width=0.34, color=col, zorder=2); ax.text(i + (j - 0.5) * 0.36, rec[kind] + 1.5, f"{rec[kind]:.0f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels([c[0] for c in conds]); ax.set_ylim(0, 108); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_title(f"{ttl}\n(n = {cnt[kind]} gold mentions)", fontsize=10)
axes[0].set_ylabel("recall on LINNAEUS test (%)"); axes[0].legend(handles=[Patch(color=C["sol"], label="gpt-6.1-sol"), Patch(color=C["ds"], label="deepseek-v4-pro")], frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93))
fig.suptitle("Zero-shot LLMs miss almost every 'patients'-type mention; examples that carry the LINNAEUS convention fix it", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "fig3_person_word_effect.png"); plt.close(fig)

# ---------- Fig 4: strict vs canonical vs overlap ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
for ax, tgt in zip(axes, N):
    ms = methods(tgt)
    for i, (lab, col, hatch, pred) in enumerate(ms):
        y = len(ms) - 1 - i; v = [evaluate(gold[tgt], pred, mode=m)["all"]["f1"] for m in ("strict", "canonical", "overlap")]
        ax.plot([v[0], v[2]], [y, y], color=BASE, lw=2.5, zorder=1)
        for x, mk, sz in zip(v, ("o", "D", "s"), (60, 46, 52)): ax.scatter(x, y, marker=mk, s=sz, color=col, zorder=3, edgecolor="white", linewidth=0.8)
        label_bars(ax, y, v[2] + 0.012, f"+{100*(v[2]-v[0]):.0f} pts", fs=8.5)
    ax.set_yticks(range(len(ms))); ax.set_yticklabels([m[0] for m in ms][::-1]); ax.set_xlim(0.3, 1.06 if tgt == "linnaeus" else 0.98); ax.set_title(NAME[tgt]); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xlabel("F1")
axes[1].legend(handles=[Line2D([], [], marker=m, color=INK2, ls="", label=l) for m, l in (("o", "strict"), ("D", "canonical (strain / sp. nov. tails removed)"), ("s", "overlap"))], frameon=False, loc="lower left", fontsize=9)
fig.suptitle("Span conventions cost S800 far more than LINNAEUS: gap between strict and overlap F1", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "fig4_strict_canonical_overlap.png"); plt.close(fig)

# ---------- Fig 5: error breakdown on test ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
for ax, tgt in zip(axes, N):
    ms = methods(tgt)
    for i, (lab, col, hatch, pred) in enumerate(ms):
        e = error_breakdown(gold[tgt], pred); y = len(ms) - 1 - i; x0 = 0
        for key, fc, ht in (("boundary_only", "white", "////"), ("pure_fp", INK2, ""), ("pure_fn", BASE, "")):
            ax.barh(y, e[key], left=x0, height=0.62, color=fc, hatch=ht, edgecolor=INK2 if ht else fc, linewidth=0.6 if ht else 0, zorder=2)
            if e[key] > (60 if tgt == "linnaeus" else 25): ax.text(x0 + e[key] / 2, y, str(e[key]), ha="center", va="center", fontsize=8.5, color="white" if key == "pure_fp" else INK, bbox=dict(fc="white", ec="none", pad=0.6) if ht else None)
            x0 += e[key]
        label_bars(ax, y, x0 + 6, f"{x0} errors", fs=8.5)
    ax.set_yticks(range(len(ms))); ax.set_yticklabels([m[0] for m in ms][::-1]); ax.set_title(f"{NAME[tgt]} (test, strict)"); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_xlabel("number of errors")
fig.legend(handles=[Patch(facecolor="white", edgecolor=INK2, hatch="////", label="boundary-only (right organism, other span)"), Patch(color=INK2, label="false alarm (nothing in the gold overlaps)"), Patch(color=BASE, label="miss (no prediction overlaps)")], frameon=False, loc="lower center", ncol=3, fontsize=9)
fig.suptitle("What the errors are: LLMs mostly raise false alarms (or miss the convention); the dictionary mostly misses", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / "fig5_error_breakdown_test.png"); plt.close(fig)

# ---------- Fig 6: prompt ablation on full validation (values from scripts/ablation_full.py; strict F1 with 95% CI) ----------
AB = {("linnaeus", "sol"): [(.805, .778, .833), (.805, .779, .831), (.820, .795, .848), (.935, .916, .949)], ("linnaeus", "ds"): [(.808, .782, .833), (.795, .764, .821), (.809, .781, .837), (.929, .911, .944)],
      ("s800", "sol"): [(.695, .647, .742), (.759, .708, .799), (.763, .713, .810), (.769, .722, .810)], ("s800", "ds"): [(.707, .662, .755), (.747, .707, .794), (.770, .724, .815), (.772, .733, .812)]}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for ax, tgt in zip(axes, N):
    for j, (m, col) in enumerate((("sol", C["sol"]), ("ds", C["ds"]))):
        for i, (f, lo, hi) in enumerate(AB[(tgt, m)]):
            x = i + (j - 0.5) * 0.36; ax.bar(x, f, width=0.34, color=col, zorder=2); ax.plot([x, x], [lo, hi], color=INK2, lw=1.3, zorder=3); ax.text(x, hi + 0.012, f"{f:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(["P0\nbare", "P1\nguidelines", "P1b\nno strain\nclause", "P2\n+ corpus convention\n(oracle)"], fontsize=9); ax.set_ylim(0.5, 1.04); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_title(f"{NAME[tgt]} (full validation split)")
axes[0].set_ylabel("strict F1 (zero-shot)"); axes[0].legend(handles=[Patch(color=C["sol"], label="gpt-6.1-sol"), Patch(color=C["ds"], label="deepseek-v4-pro")], frameon=False, loc="upper left", ncol=2, bbox_to_anchor=(0.0, 1.0))
fig.suptitle("Prompt ablation (validation): guidelines help S800; on LINNAEUS only stating the corpus convention helps", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "fig6_prompt_ablation_validation.png"); plt.close(fig)

# ---------- Fig 7: dictionary knowledge ladder (values from scripts/dict_fair_check.py, TEST strict F1) ----------
LAD = {"linnaeus": [.441, .509, .667, .667, .809, .901, .901], "s800": [.505, .536, .650, .650, .645, .640, .662]}
LLMREF = {"linnaeus": (.714, .880), "s800": (.730, .724)}          # gpt-6.1-sol zero-shot, 20 in-domain examples (test)
XL = ["raw NCBI\nnames", "+ junk\nfilter", "+ abbrev.\n+ plurals", "+ 'human(s)'", "+ patient,\nwoman\n(literature)", "+ full person\nword list\n(engineered)", "+ span\nextension"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
for ax, tgt in zip(axes, N):
    v = LAD[tgt]; ax.bar(range(7), v, width=0.62, color=C["dict"], zorder=2)
    for i, x in enumerate(v): ax.text(i, x + 0.012, f"{x:.2f}", ha="center", fontsize=9, color=INK)
    for val, ls, lab in ((LLMREF[tgt][0], "--", "gpt-6.1-sol zero-shot"), (LLMREF[tgt][1], ":", "gpt-6.1-sol, 20 in-domain examples")):
        ax.axhline(val, color=C["sol"], ls=ls, lw=1.8, zorder=3); ax.text(6.45, val + 0.008, f"{lab} {val:.2f}", ha="right", fontsize=8.5, color=C["sol"], va="bottom", bbox=dict(fc="white", ec="none", pad=0.8))
    ax.set_xticks(range(7)); ax.set_xticklabels(XL, fontsize=8); ax.set_ylim(0.3, 1.0); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_title(f"{NAME[tgt]} (test)")
axes[0].set_ylabel("strict F1 of the training-free dictionary")
fig.suptitle("How much knowledge does the dictionary need? On LINNAEUS two words ('patient', 'woman') add 0.14; the rest of the engineering adds 0.09", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "fig7_dictionary_knowledge_ladder.png"); plt.close(fig)

print("wrote", sorted(p.name for p in OUT.glob("*.png")))
