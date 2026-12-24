"""Aggregate token usage over ALL LLM runs (results/llm/*.json) -> per-model table for the report.

`new_*` = fresh API usage (what was actually consumed); runs from before those fields existed fall back to the
run totals. Failed/stopped runs are included (status field). Manual probes live in results/llm/manual_probes.json.
Cost is the API LIST-price equivalent; for `claude-cli/` models the real limit is the subscription allowance.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"


def _runs():
    for f in sorted((RESULTS / "llm").glob("*.json")):
        d = json.loads(f.read_text())
        if f.name == "manual_probes.json":
            for r in d["probes"]:
                yield {"model": r["model"], "tag": r["tag"], "status": "manual", "date": d.get("date", ""),
                       "calls": r["calls"], "input": r["input"], "cached": r.get("cached", 0), "output": r["output"],
                       "cost": r.get("cost", 0.0)}
            continue
        if d["model_config"].startswith("echo"):
            continue  # offline stub: no real usage
        s = d["stats"]
        yield {"model": d["model_config"].split("/effort")[0].split("/T=")[0], "tag": f.stem, "status": d.get("status", "ok"),
               "date": d.get("date", ""), "calls": s["api_calls"],
               "input": s.get("new_input_tokens", s["input_tokens"]), "cached": s.get("new_cached_tokens", s["cached_tokens"]),
               "output": s.get("new_output_tokens", s["output_tokens"]), "cost": s["new_cost_usd"] if "new_input_tokens" in s else s["cost_usd"]}


def summarize() -> str:
    by = defaultdict(lambda: dict(runs=0, calls=0, input=0, cached=0, output=0, cost=0.0))
    for r in _runs():
        a = by[r["model"]]
        a["runs"] += 1
        for k in ("calls", "input", "cached", "output", "cost"):
            a[k] += r[k]
    lines = ["| model | runs | API calls | input tokens | (cached) | output tokens | list-price cost (USD) |", "|---|---|---|---|---|---|---|"]
    tot = dict(runs=0, calls=0, input=0, cached=0, output=0, cost=0.0)
    for m, a in sorted(by.items()):
        lines.append(f"| {m} | {a['runs']} | {a['calls']:,} | {a['input']:,} | {a['cached']:,} | {a['output']:,} | {a['cost']:.4f} |")
        for k in tot:
            tot[k] += a[k]
    lines.append(f"| **total** | {tot['runs']} | {tot['calls']:,} | {tot['input']:,} | {tot['cached']:,} | {tot['output']:,} | {tot['cost']:.4f} |")
    lines.append("\nDictionary and BERT experiments use no LLM tokens. Output tokens include thinking tokens where a model bills them.")
    return "\n".join(lines)
