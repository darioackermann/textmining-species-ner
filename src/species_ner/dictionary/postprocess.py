"""Span-extension rules for strain / nomenclature tails the dictionary does not contain."""
from __future__ import annotations

import re

from ..data import Span

_CODE = re.compile(r"[A-Z]{1,5}|\S*\d\S*")
_NOV = {"nov", "n", "gen", "comb"}


def extend_span(tokens: list[str], span: Span, nov: bool = True, hyphen: bool = True, strain: bool = True) -> Span:
    s, e = span
    n = len(tokens)
    mention = tokens[s:e]
    if nov and e + 1 < n and tokens[e].lower() == "sp" and tokens[e + 1] == ".":
        j = e + 2
        if j < n and tokens[j].lower() in _NOV:
            j += 1
            if j < n and tokens[j] == ".":
                j += 1
            return s, j
    if hyphen and len(mention) == 1 and re.fullmatch(r"[A-Z]{2,}", mention[0]) \
            and e + 1 < n and tokens[e] == "-" and re.fullmatch(r"\d+[a-z]?", tokens[e + 1]):
        return s, e + 2
    if strain and len(mention) >= 2 and re.fullmatch(r"[A-Z][a-z]+", mention[0]) \
            and all(re.fullmatch(r"[a-z]+", t) for t in mention[1:2]) and not any(c.isdigit() for t in mention for c in t):
        if tokens[e:e + 3] == ["(", "T", ")"]:
            return s, e + 3
        j = e
        while j < n and j - e < 6 and (_CODE.fullmatch(tokens[j]) or tokens[j] in "-()"):
            j += 1
        while j > e and not (_CODE.fullmatch(tokens[j - 1]) or tokens[j - 1] == ")"):
            j -= 1
        tail = tokens[e:j]
        if tail and any(any(c.isdigit() for c in t) for t in tail) and tail.count("(") == tail.count(")"):
            if tokens[j:j + 3] == ["(", "T", ")"]:
                j += 3
            return s, j
    return span


def extend_all(tokens: list[str], spans: list[Span], **kw) -> list[Span]:
    out: list[Span] = []
    for sp in spans:
        new = extend_span(tokens, sp, **kw)
        if out and new[0] < out[-1][1]:  # would overlap previous span -> keep original
            new = sp
        out.append(new)
    return out
