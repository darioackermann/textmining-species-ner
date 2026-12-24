from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import data, predictions
from .dictionary import from_training_data
from .evaluation import evaluate, fmt

RESULTS = Path(__file__).resolve().parents[2] / "results"


def _load_train(names: list[str]):
    return [s for n in names for s in data.load(n, "train")]


def cmd_stats(a):
    for name in data.DATASETS:
        for split in data.SPLIT_FILES:
            sents = data.load(name, split)
            n = sum(len(s.spans) for s in sents)
            u = len({s.mention(sp).lower() for s in sents for sp in s.spans})
            print(f"{name:9s} {split:10s} sentences={len(sents):6d} mentions={n:6d} unique={u:5d}")


def cmd_dict(a):
    train = _load_train(a.train)
    tagger = from_training_data(train)
    test = data.load(a.test, a.split)
    preds = {s.id: tagger.tag(s.tokens) for s in test}
    tag = f"dict-trainlookup__train={'+'.join(a.train)}__test={a.test}-{a.split}"
    predictions.write(RESULTS / "predictions" / f"{tag}.jsonl", preds)
    res = evaluate(test, preds, train=train)
    (RESULTS / f"{tag}.json").write_text(json.dumps(res, indent=2))
    print(tag)
    for k, v in res.items():
        print(f"  {k:7s} P={fmt(v['precision'])} R={fmt(v['recall'])} F1={fmt(v['f1'])} (gold={v['n_gold']})")


def cmd_eval(a):
    train = _load_train(a.train) if a.train else None
    test = data.load(a.test, a.split)
    pred = predictions.read(Path(a.pred))
    if len(pred) < len(test):   # prediction files list every sentence that was attempted (empty list = predicted nothing)
        print(f"note: scoring only the {len(pred)} of {len(test)} sentences present in the predictions file\n")
        test = [x for x in test if x.id in pred]
    if not a.full:
        print(json.dumps(evaluate(test, pred, train=train, mode=a.mode), indent=2))
        return
    from .evaluation import error_breakdown
    from .stats import bootstrap_ci
    print(f"{a.pred}\n")
    for mode in ("strict", "overlap", "canonical"):
        r = evaluate(test, pred, train=train, mode=mode, seen_by="overlap")
        ci = bootstrap_ci(test, pred, mode=mode, n=a.boot)["f1"]
        line = f"{mode:10s} F1 {fmt(r['all']['f1'])} [95% CI {ci['lo']:.3f}-{ci['hi']:.3f}]  P {fmt(r['all']['precision'])}  R {fmt(r['all']['recall'])}"
        if train is not None:
            line += f"  | seen F1 {fmt(r['seen']['f1'])} (n={r['seen']['n_gold']})  unseen F1 {fmt(r['unseen']['f1'])} (n={r['unseen']['n_gold']})"
        print(line)
    print("strict errors:", error_breakdown(test, pred), "  (seen/unseen use seen_by='overlap')")


def cmd_pilot(a):
    """Small, spending-capped LLM run on a seeded validation sample (see report/worklog.md)."""
    import datetime
    import random

    from .llm import prompts, registry
    from .llm.run import BudgetExceeded, RunStats, run as llm_run

    if a.list:
        for k, m in registry.MODELS.items():
            print(f"{k:20s} in=${m.price_in}/M cached=${m.price_cached}/M out=${m.price_out}/M  {m.note}")
        return
    spec = registry.MODELS[a.model]
    llm = spec.make()
    pool = _load_train([a.source])
    sents = data.load(a.target, a.split)
    sub = random.Random(a.seed).sample(sents, min(a.n, len(sents)))
    instr = prompts.instruction(a.prompt, a.target)
    if a.shots > 0:
        examples = prompts.pick_examples(pool, a.shots, seed=a.seed)
        build = lambda s: prompts.few_shot(s, examples, instr)  # noqa: E731
    else:
        build = lambda s: prompts.zero_shot(s, instr)  # noqa: E731
    est_in = sum(len(build(s)) for s in sub) / 4
    est = registry.cost_usd(spec, int(est_in), 0, 30 * len(sub))
    print(f"{a.model}: {len(sub)} sentences, ~{est_in/1e3:.0f}k input tokens, rough cost <= ${est:.3f} (cap ${a.max_cost:.2f})")
    import hashlib
    cfg = hashlib.sha1(llm.name.encode()).hexdigest()[:6]  # different config (effort, thinking, max_tokens) -> different file
    tag = f"llm-{a.model}__shots={a.shots}__source={a.source}__target={a.target}-{a.split}-n{len(sub)}-seed{a.seed}__prompt={a.prompt}__cfg{cfg}"
    st, status, res = RunStats(), "ok", None
    try:
        preds, _ = llm_run(llm, sub, build, RESULTS / "llm_cache" / a.model, spec=spec, max_new_cost=a.max_cost, stats=st, workers=a.workers)
        res = evaluate(sub, preds, train=pool)
        predictions.write(RESULTS / "predictions" / f"{tag}.jsonl", preds)
    except BudgetExceeded as e:
        status = "budget_stopped"
        print("STOPPED:", e)
    except Exception as e:  # keep partial token counts even when the API errors mid-run
        status = f"error: {type(e).__name__}: {str(e)[:200]}"
        print("ERROR:", status)
    finally:  # every run, including failed ones, leaves a token summary (see `species-ner usage`)
        (RESULTS / "llm").mkdir(exist_ok=True)
        (RESULTS / "llm" / f"{tag}.json").write_text(json.dumps(
            {"model_config": llm.name, "date": datetime.date.today().isoformat(), "status": status,
             "stats": st.as_dict(), "metrics": res}, indent=1))
    print(tag)
    if res:
        for k, v in res.items():
            print(f"  {k:7s} P={fmt(v['precision'])} R={fmt(v['recall'])} F1={fmt(v['f1'])} (gold={v['n_gold']}, pred={v['n_pred']})")
    print(f"  tokens in={st.input_tokens} (cached {st.cached_tokens}) out={st.output_tokens} | new API calls {st.api_calls}, new tokens "
          f"in={st.new_input_tokens} out={st.new_output_tokens} | cost ${st.cost_usd:.4f} (new ${st.new_cost_usd:.4f}) | "
          f"format failures {st.format_failures}/{st.n} | unmatched mentions {st.unmatched_mentions}")


def cmd_usage(a):
    from .usage import RESULTS as R, summarize
    table = summarize()
    print(table)
    (R / "token_usage.md").write_text(table + "\n")


def main():
    from .env import load_dotenv
    load_dotenv()  # API keys from the gitignored .env
    p = argparse.ArgumentParser(prog="species-ner")
    sub = p.add_subparsers(required=True)
    sub.add_parser("stats").set_defaults(fn=cmd_stats)

    d = sub.add_parser("dict", help="train-lookup dictionary baseline")
    d.add_argument("--train", nargs="+", default=["linnaeus"], choices=list(data.DATASETS))
    d.add_argument("--test", default="linnaeus", choices=list(data.DATASETS))
    d.add_argument("--split", default="test")
    d.set_defaults(fn=cmd_dict)

    e = sub.add_parser("eval", help="score any predictions JSONL")
    e.add_argument("--pred", required=True)
    e.add_argument("--test", required=True, choices=list(data.DATASETS))
    e.add_argument("--split", default="test")
    e.add_argument("--train", nargs="*", help="datasets whose train split defines 'seen'")
    e.add_argument("--mode", default="strict", choices=["strict", "overlap", "canonical"])
    e.add_argument("--full", action="store_true", help="strict + overlap + canonical F1 with bootstrap CIs, error breakdown, seen/unseen")
    e.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for --full")
    e.set_defaults(fn=cmd_eval)

    sub.add_parser("usage", help="token usage per model over all LLM runs").set_defaults(fn=cmd_usage)

    q = sub.add_parser("llm-pilot", help="small spending-capped LLM run on a validation sample")
    q.add_argument("--model", default="echo")
    q.add_argument("--list", action="store_true", help="list registered models and prices")
    q.add_argument("--target", default="s800", choices=list(data.DATASETS))
    q.add_argument("--source", default="linnaeus", choices=list(data.DATASETS), help="train split for few-shot examples / seen-unseen")
    q.add_argument("--split", default="validation")
    q.add_argument("--shots", type=int, default=0)
    q.add_argument("--prompt", default="P0", choices=["P0", "P1", "P1b", "P2"], help="P0 bare | P1 generic guidelines | P1b P1 without the strain clause (post-hoc) | P2 + target-corpus convention (oracle)")
    q.add_argument("--n", type=int, default=300, help="sample size (a huge value = the whole split)")
    q.add_argument("--workers", type=int, default=1, help="concurrent API calls")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--max-cost", type=float, default=1.0, help="hard cap (USD) on NEW spend for this run")
    q.set_defaults(fn=cmd_pilot)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
