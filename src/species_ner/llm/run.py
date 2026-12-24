"""Run an LLM over sentences: on-disk cache (resumable), usage/cost accounting, hard spending cap."""
from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..data import Sentence, Span
from ..spans import mentions_to_spans
from .client import LLM
from .parse import parse_mentions
from .registry import ModelSpec, cost_usd


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class RunStats:
    n: int = 0
    api_calls: int = 0
    format_failures: int = 0
    unmatched_mentions: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0        # total spend this run incl. calls replayed from cache (what the run consumed)
    new_cost_usd: float = 0.0    # only calls made now (what the spending cap applies to)
    new_input_tokens: int = 0    # tokens of calls made now (fresh API usage); the totals above include cache replays
    new_cached_tokens: int = 0
    new_output_tokens: int = 0

    def as_dict(self):
        return self.__dict__.copy()


def run(llm: LLM, sentences: list[Sentence], build_prompt: Callable[[Sentence], str], cache_dir: Path,
        spec: ModelSpec | None = None, max_new_cost: float | None = None,
        stats: RunStats | None = None, workers: int = 1) -> tuple[dict[str, list[Span]], RunStats]:
    """workers > 1 calls the API concurrently (results are still processed in sentence order). The spending cap stops NEW calls as soon
    as it is exceeded; calls already in flight may still finish (overshoot <= workers calls), and all finished answers stay cached."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    preds: dict[str, list[Span]] = {}
    st = stats if stats is not None else RunStats()   # caller may pass one to keep partial counts on failure
    stop = threading.Event()

    def fetch(sent: Sentence):
        if stop.is_set():
            return sent, None, False
        prompt = build_prompt(sent)
        key = hashlib.sha256(f"{llm.name}\n{prompt}".encode()).hexdigest()
        f = cache_dir / f"{key}.json"
        if f.exists():
            return sent, json.loads(f.read_text()), False
        c = llm.complete(prompt)
        rec = {"id": sent.id, "prompt": prompt, "raw": c.text, "stop_reason": c.stop_reason,
               "usage": {"input": c.input_tokens, "cached": c.cached_tokens, "output": c.output_tokens}}
        f.write_text(json.dumps(rec))
        return sent, rec, True

    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    results = pool.map(fetch, sentences) if pool else map(fetch, sentences)
    try:
        for sent, rec, fresh in results:
            if rec is None:                      # stopped: remaining sentences are not processed
                break
            if fresh:
                st.api_calls += 1
                st.new_input_tokens += rec["usage"]["input"]; st.new_cached_tokens += rec["usage"]["cached"]; st.new_output_tokens += rec["usage"]["output"]
            u = rec["usage"]
            st.input_tokens += u["input"]; st.cached_tokens += u["cached"]; st.output_tokens += u["output"]
            if spec:
                c_usd = cost_usd(spec, u["input"], u["cached"], u["output"])
                st.cost_usd += c_usd
                if fresh:
                    st.new_cost_usd += c_usd
                    if max_new_cost is not None and st.new_cost_usd > max_new_cost:
                        raise BudgetExceeded(f"spending cap ${max_new_cost:.2f} exceeded after {st.n + 1} sentences "
                                             f"(${st.new_cost_usd:.2f}); finished calls are cached, rerun resumes")
            mentions = parse_mentions(rec["raw"])
            st.n += 1
            if mentions is None:
                st.format_failures += 1
                mentions = []
            spans = mentions_to_spans(sent.tokens, mentions)
            found = {sent.mention(s).lower().replace(" ", "") for s in spans}
            st.unmatched_mentions += sum(1 for m in {m.lower().replace(" ", "") for m in mentions} if m not in found)
            preds[sent.id] = spans
    except BaseException:
        stop.set()                               # stop issuing new API calls (budget cap, API error, Ctrl-C)
        raise
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    return preds, st
