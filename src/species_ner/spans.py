"""Helpers shared by dictionary and LLM methods: strings -> token spans."""
from __future__ import annotations

from .data import Span


def _squash(s: str) -> str:
    return "".join(s.split()).lower()


def mentions_to_spans(tokens: list[str], mentions: list[str], max_len: int = 12) -> list[Span]:
    """Map surface strings (e.g. LLM output) to token spans, whitespace-insensitively.

    Every occurrence of every mention is tagged; longer matches win over overlapping
    shorter ones. Mentions that cannot be located are dropped (count them upstream
    if you want a 'hallucination rate').
    """
    wanted = {_squash(m) for m in mentions if m.strip()}
    candidates: list[Span] = []
    for i in range(len(tokens)):
        acc = ""
        for j in range(i, min(i + max_len, len(tokens))):
            acc += tokens[j].lower()
            if acc in wanted:
                candidates.append((i, j + 1))
    candidates.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
    taken: list[Span] = []
    for s in candidates:
        if all(s[1] <= t[0] or s[0] >= t[1] for t in taken):
            taken.append(s)
    return sorted(taken)
