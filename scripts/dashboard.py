"""Live dashboard for the LLM experiments (local, read-only, stdlib only).

    uv run python scripts/dashboard.py [--port 8765] [--hours 3] [--expected 300]

Reads results/llm_cache/<model>/*.json (one file per finished call: prompt, raw answer, token usage) as they appear, scores
every answer against the gold spans (live precision / recall / F1 per run) and serves a self-refreshing page at
http://127.0.0.1:<port>. Binds to localhost only; serves no files, only the two JSON endpoints and the page.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from species_ner import data, usage
from species_ner.evaluation import canonical_span, error_breakdown, evaluate
from species_ner.stats import bootstrap_ci
from species_ner.llm import prompts, registry
from species_ner.llm.parse import parse_mentions
from species_ner.spans import mentions_to_spans

CACHE = usage.RESULTS / "llm_cache"
ARGS = None
SINCE = 0.0
FEWSHOT_N: dict[str, int] = {}               # expected sample size per target dataset for few-shot runs
GOLD: dict[tuple[str, str], dict] = {}          # (dataset, split) -> {sentence id: Sentence}
INDEX: dict[str, tuple[float, dict]] = {}       # path -> (mtime, scored record)


def gold(dataset: str, split: str) -> dict:
    if (dataset, split) not in GOLD:
        GOLD[(dataset, split)] = {s.id: s for s in data.load(dataset, split)}
    return GOLD[(dataset, split)]


def variant_of(prompt: str) -> str:
    if "Do NOT mark" not in prompt:
        return "P0"
    if "words for people" in prompt or "every word that refers to people" in prompt:
        return "P2"
    return "P1b" if "designation that follows a species name" in prompt else "P1"


def _ov(a, b):
    return a[0] < b[1] and b[0] < a[1]


def score_for(path: Path, sent, mtime: float) -> dict:
    rec = json.loads(path.read_text())
    mentions = parse_mentions(rec["raw"])
    spans = set(mentions_to_spans(sent.tokens, mentions)) if mentions else set()
    g = set(sent.spans)
    u = rec["usage"]
    # classify every mistake like evaluation.error_breakdown: boundary (same organism, other span) / false alarm / miss
    marks, used = [{"k": "tp", "p": sent.mention(x)} for x in sorted(spans & g)], set()
    missed = sorted(g - spans)
    for x in sorted(spans - g):
        y = next((y for y in missed if _ov(x, y)), None)
        if y:
            marks.append({"k": "bd", "p": sent.mention(x), "g": sent.mention(y), "canon": canonical_span(sent.tokens, x) == canonical_span(sent.tokens, y)})
            used.add(y)
        else:
            marks.append({"k": "fp", "p": sent.mention(x)})
    marks += [{"k": "fn", "g": sent.mention(y)} for y in missed if y not in used]
    ds, split = sent.id.rsplit("-", 1)[0].split("-", 1)
    return {"t": mtime, "model": path.parent.name, "id": sent.id, "ds": ds, "split": split, "variant": variant_of(rec["prompt"]),
            "shots": rec["prompt"].count("Answer:") - 1, "pred_spans": sorted(spans), "bad": mentions is None, "text": sent.text, "marks": marks,
            "in": u["input"], "cached": u["cached"], "out": u["output"]}


def score(path: Path, mtime: float) -> dict | None:
    sid = json.loads(path.read_text())["id"]
    ds, split = sid.rsplit("-", 1)[0].split("-", 1)
    sent = gold(ds, split).get(sid)
    return score_for(path, sent, mtime) if sent else None


NAMES: dict[str, str] = {}                  # model key -> config name used in the cache key (as in llm/run.py)
SAMPLES: dict[tuple, list] = {}
KEYS: dict[tuple, Path] = {}
SCORED: dict[tuple, dict] = {}
CI: dict[tuple, dict] = {}                  # bootstrap CIs cached per (run, n)


TRAIN: dict[str, list] = {}
EXAMPLES: dict[tuple, list] = {}


def get_sample(ds: str, split: str, shots: int) -> list:
    """The run's sentences, rebuilt like llm-pilot does (seeded sample; the whole split for --full zero-shot runs)."""
    key = (ds, split, shots)
    if key not in SAMPLES:
        sents = list(gold(ds, split).values())
        if shots == 0 and ARGS.full:
            SAMPLES[key] = sents
        else:
            n = FEWSHOT_N.get(ds, ARGS.expected) if shots else ARGS.expected
            SAMPLES[key] = random.Random(ARGS.seed).sample(sents, min(n, len(sents)))
    return SAMPLES[key]


def _examples(src: str, shots: int) -> list:
    if (src, shots) not in EXAMPLES:
        if src not in TRAIN:
            TRAIN[src] = data.load(src, "train")
        EXAMPLES[(src, shots)] = prompts.pick_examples(TRAIN[src], shots, seed=ARGS.seed)
    return EXAMPLES[(src, shots)]


def sample_records(model: str, ds: str, split: str, variant: str, shots: int = 0, src: str | None = None) -> list[dict]:
    """Look every sentence of the run's sample up by its prompt, exactly like the runner: repeated sentences count once per
    occurrence and answers reused from earlier runs are included. For few-shot runs the dataset that supplied the examples is
    inferred (the one whose prompts exist in the cache)."""
    sample = get_sample(ds, split, shots)
    if model not in NAMES:
        NAMES[model] = registry.MODELS[model].make().name
    instr = prompts.instruction(variant, ds)

    def path_for(s, src):
        k = (model, ds, variant, shots, src, s.id)
        if k not in KEYS:
            prompt = prompts.few_shot(s, _examples(src, shots), instr) if shots else prompts.zero_shot(s, instr)
            KEYS[k] = CACHE / model / f"{hashlib.sha256(f'{NAMES[model]}\n{prompt}'.encode()).hexdigest()}.json"
        return KEYS[k]

    out = []
    for s in sample:
        path = path_for(s, src)
        if not path.exists():
            continue
        m = path.stat().st_mtime
        ck = (str(path), s.id, m)
        if ck not in SCORED:
            try:
                SCORED[ck] = score_for(path, s, m)
            except Exception:
                continue
        out.append(SCORED[ck])
    return out


def detect_sources(model: str, ds: str, split: str, variant: str, shots: int) -> list[str]:
    """Which dataset(s) supplied the few-shot examples of this run: every source whose prompts exist in the cache."""
    if not shots:
        return [None]
    sample = get_sample(ds, split, shots)[:60]
    if model not in NAMES:
        NAMES[model] = registry.MODELS[model].make().name
    instr, found = prompts.instruction(variant, ds), []
    for src in ("linnaeus", "s800"):
        ex = _examples(src, shots)
        if any((CACHE / model / f"{hashlib.sha256(f'{NAMES[model]}\n{prompts.few_shot(s, ex, instr)}'.encode()).hexdigest()}.json").exists() for s in sample):
            found.append(src)
    return found


def refresh(since: float) -> list[dict]:
    recs = []
    for d in CACHE.iterdir():
        if d.name not in registry.MODELS:
            continue
        for f in d.glob("*.json"):
            m = f.stat().st_mtime
            if m < since:
                continue
            key = str(f)
            if key not in INDEX or INDEX[key][0] != m:
                try:
                    INDEX[key] = (m, score(f, m))
                except Exception:       # half-written file: pick it up on the next poll
                    continue
            if INDEX[key][1]:
                recs.append(INDEX[key][1])
    return recs


def state() -> dict:
    now = time.time()
    recs = refresh(SINCE if SINCE else now - ARGS.hours * 3600)       # one record per cache file written in the window
    latest: dict[tuple, dict] = {}
    for r in recs:
        k = (r["model"], r["ds"], r["split"], r["variant"], r["shots"], r["id"])
        if k not in latest or r["t"] > latest[k]["t"]:
            latest[k] = r
    active: dict[tuple, list] = defaultdict(list)                      # runs seen in the window -> their window records
    for k, r in latest.items():
        active[k[:5]].append(r)
    out, groups_to_emit = [], []
    for (model, ds, split, variant, shots), window in active.items():
        if model == "echo":
            continue
        for src in detect_sources(model, ds, split, variant, shots):
            groups_to_emit.append((model, ds, split, variant, shots, src, window))
    for model, ds, split, variant, shots, src, window in groups_to_emit:
        rs = sample_records(model, ds, split, variant, shots, src) or window
        if len(rs) < ARGS.min_n:                                        # hide 3-sentence smoke tests
            continue
        spec = registry.MODELS[model]
        gl = [gold(ds, split)[r["id"]] for r in rs]
        pr = {r["id"]: [tuple(x) for x in r["pred_spans"]] for r in rs}
        st, ov, ca, eb = (evaluate(gl, pr)["all"], evaluate(gl, pr, mode="overlap")["all"], evaluate(gl, pr, mode="canonical")["all"], error_breakdown(gl, pr))
        bucket = len(rs) if len(rs) >= len(get_sample(ds, split, shots)) else len(rs) // max(1, len(get_sample(ds, split, shots)) // 20)
        ck = (model, ds, split, variant, shots, src, bucket)
        if ck not in CI and len(rs) >= 30:
            CI[ck] = bootstrap_ci(gl, pr, n=200)["f1"]
        ci = CI.get(ck)
        p, rc, f1 = st["precision"], st["recall"], st["f1"]
        i, c, o = (sum(r[x] for r in rs) for x in ("in", "cached", "out"))
        last = max(r["t"] for r in window)
        n = len(rs)
        exp = len(get_sample(ds, split, shots))
        full = n >= exp
        out.append({"model": model, "ds": ds, "split": split, "variant": variant, "shots": shots, "src": src, "n": n, "expected": exp,
                    "p": p, "r": rc, "f1": f1, "f1_ov": ov["f1"], "f1_ca": ca["f1"], "eb": eb, "ci": [ci["lo"], ci["hi"]] if ci else None, "bad": sum(r["bad"] for r in rs), "in": i, "cached": c, "out": o,
                    "out_per_call": o / n, "cost": registry.cost_usd(spec, i, c, o),
                    "per_min": sum(1 for r in window if now - r["t"] < 120) / 2, "age": now - last,
                    "state": "done" if full and now - last >= 20 else ("running" if now - last < 45 else "idle")})
    out.sort(key=lambda g: (g["ds"], g["shots"], g["src"] or "", g["variant"], g["model"]))
    feed = sorted(latest.values(), key=lambda r: -r["t"])[:150]
    try:
        ledger = list(usage._runs())
    except Exception:
        ledger = []
    fresh_cost = sum(registry.cost_usd(registry.MODELS[r["model"]], r["in"], r["cached"], r["out"]) for r in recs)
    return {"now": now, "hours": ARGS.hours if not SINCE else round((now - SINCE) / 3600, 1), "groups": out, "feed": feed,
            "totals": {"calls": len(recs), "cost": fresh_cost, "in": sum(r["in"] for r in recs), "out": sum(r["out"] for r in recs),
                       "ledger_calls": sum(r["calls"] for r in ledger), "ledger_cost": sum(r["cost"] for r in ledger),
                       "ledger_in": sum(r["input"] for r in ledger), "ledger_out": sum(r["output"] for r in ledger)}}


def prompt_texts() -> dict:
    res = {}
    for ds in ("linnaeus", "s800"):
        ex = next(s for s in data.load(ds, "validation") if s.spans and len(s.tokens) < 30)
        for v in ("P0", "P1", "P1b", "P2"):
            ins = prompts.instruction(v, ds)
            res[f"{v}|{ds}"] = {"instruction": ins, "example": prompts.zero_shot(ex, ins), "chars": len(ins)}
    return res


PAGE = (Path(__file__).with_suffix(".html")).read_text() if Path(__file__).with_suffix(".html").exists() else "dashboard.html missing"


SNAPSHOT = {"json": json.dumps({"loading": True, "groups": [], "feed": [], "totals": {}}), "t": 0.0}


def refresher() -> None:
    """Recompute the (slow) state continuously in ONE background thread; HTTP requests just return the latest snapshot."""
    while True:
        t0 = time.time()
        try:
            SNAPSHOT.update(json=json.dumps(state()), t=time.time())
        except Exception as e:  # keep serving the previous snapshot
            print("state() failed:", type(e).__name__, e, flush=True)
        time.sleep(max(1.0, 2.0 - (time.time() - t0)))


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/state":
            body, ctype = SNAPSHOT["json"], "application/json"
        elif path == "/api/prompts":
            body, ctype = json.dumps(prompt_texts()), "application/json"
        elif path == "/":
            body, ctype = Path(__file__).with_suffix(".html").read_text(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        b = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--hours", type=float, default=3.0, help="only show calls from the last N hours")
    ap.add_argument("--since", default="", help='only calls after this local time, e.g. "2026-12-20 20:00" (overrides --hours)')
    ap.add_argument("--min-n", type=int, default=20, help="hide runs with fewer answers (smoke tests)")
    ap.add_argument("--seed", type=int, default=0, help="sample seed of the runs (llm-pilot --seed)")
    ap.add_argument("--full", action="store_true", help="runs cover the WHOLE split (llm-pilot --n huge): progress is out of the split size")
    ap.add_argument("--fewshot-n", default="", help='sample sizes of few-shot runs per target dataset, e.g. "linnaeus:600,s800:400"')
    ap.add_argument("--expected", type=int, default=300, help="sentences per run (progress bars)")
    ARGS = ap.parse_args()
    FEWSHOT_N.update({k: int(v) for k, v in (x.split(":") for x in ARGS.fewshot_n.split(",") if x)})
    if ARGS.since:
        SINCE = time.mktime(time.strptime(ARGS.since, "%Y-%m-%d %H:%M"))
    print(f"dashboard on http://127.0.0.1:{ARGS.port}  (window {ARGS.hours} h, expected n={ARGS.expected})", flush=True)
    import threading
    threading.Thread(target=refresher, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", ARGS.port), H).serve_forever()
