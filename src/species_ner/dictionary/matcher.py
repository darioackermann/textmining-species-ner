"""Longest-match, case-insensitive dictionary tagger over dataset tokens.

Entries are stored as a set of lowercased token tuples (a trie over millions of NCBI
names costs too much memory); matching tries window lengths from longest to shortest.
"""
from __future__ import annotations

import re
from typing import Iterable

from ..data import Sentence, Span

_TOKEN = re.compile(r"\w+|[^\w\s]")


def tokenize_name(name: str) -> tuple[str, ...]:
    """Split a dictionary entry roughly like the datasets do (punctuation = own token)."""
    return tuple(t.lower() for t in _TOKEN.findall(name))


class DictionaryTagger:
    def __init__(self, names: Iterable[str], stoplist: Iterable[str] = (), min_chars: int = 1):
        stop = {tokenize_name(s) for s in stoplist}
        self.entries: set[tuple[str, ...]] = set()
        for name in names:
            key = tokenize_name(name)
            if key and len(name) >= min_chars and key not in stop:
                self.entries.add(key)
        self.max_len = max((len(k) for k in self.entries), default=0)
        self._first = {k[0] for k in self.entries}

    def tag(self, tokens: list[str]) -> list[Span]:
        low = [t.lower() for t in tokens]
        spans, i = [], 0
        while i < len(low):
            end = None
            if low[i] in self._first:
                for n in range(min(self.max_len, len(low) - i), 0, -1):
                    if tuple(low[i:i + n]) in self.entries:
                        end = i + n
                        break
            if end:
                spans.append((i, end))
                i = end
            else:
                i += 1
        return spans


def from_training_data(train: list[Sentence], **kw) -> DictionaryTagger:
    """'Memorisation' baseline: dictionary = every gold mention in the training split."""
    return DictionaryTagger({s.mention(sp) for s in train for sp in s.spans}, **kw)
