"""Learn a stoplist from the TRAIN split: drop dictionary entries that mostly misfire.

An entry is dropped if on train it is predicted >= min_fires times with precision
< max_precision (e.g. ambiguous words such as 'gag', 'plasmid', 'subject'). Uses only
the train split, so it is allowed under the evaluation protocol; it makes the dictionary
a (weakly) supervised hybrid, so report it as a separate row.
"""
from __future__ import annotations

from collections import Counter

from ..data import Sentence
from .matcher import DictionaryTagger


def learn_stoplist(tagger: DictionaryTagger, train: list[Sentence], min_fires: int = 2,
                   max_precision: float = 0.5) -> set[str]:
    fires, hits = Counter(), Counter()
    for s in train:
        gold = set(s.spans)
        for sp in tagger.tag(s.tokens):
            key = " ".join(t.lower() for t in s.tokens[sp[0]:sp[1]])
            fires[key] += 1
            hits[key] += sp in gold
    return {k for k, n in fires.items() if n >= min_fires and hits[k] / n < max_precision}
