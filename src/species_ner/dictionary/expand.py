"""Rule-based expansions of the NCBI names (each is an ablation switch).

Motivated by a miss analysis on train+validation (NOT test): NCBI lacks plural common
names, abbreviated binomials ("C. elegans"), and the human terms LINNAEUS annotates.
"""
from __future__ import annotations

import re
from typing import Iterable

HUMAN_TERMS_V2 = [t for t in ("human humans patient patients person persons people man men woman women child children boy boys girl girls infant infants participant participants").split()]  # without subject(s), volunteer(s)

# Human terms. LINNAEUS tags these as Homo sapiens; S800 does not (check per-dataset effect!).
HUMAN_TERMS = [
    "human", "humans", "patient", "patients", "person", "persons", "people", "man", "men",
    "woman", "women", "child", "children", "boy", "boys", "girl", "girls", "infant", "infants",
    "participant", "participants", "volunteer", "volunteers", "subject", "subjects",
]

_IRREGULAR = {"mouse": "mice", "man": "men", "woman": "women", "child": "children", "ox": "oxen",
              "goose": "geese", "louse": "lice", "fish": "fish", "sheep": "sheep", "deer": "deer",
              "calf": "calves", "wolf": "wolves", "leaf": "leaves"}
_BINOMIAL = re.compile(r"^[A-Z][a-z]+ [a-z]+$")


def abbreviate(sci_names: Iterable[str]) -> set[str]:
    """'Caenorhabditis elegans' -> 'C. elegans' (two-word binomials only)."""
    return {f"{n[0]}. {n.split(' ')[1]}" for n in sci_names if _BINOMIAL.match(n)}


def pluralize(names: Iterable[str]) -> set[str]:
    out = set()
    for n in names:
        head, _, last = n.rpartition(" ")
        low = last.lower()
        if not low.isalpha():
            continue
        if low in _IRREGULAR:
            p = _IRREGULAR[low]
        elif re.search(r"[^aeiou]y$", low):
            p = low[:-1] + "ies"
        elif re.search(r"(s|x|ch|sh)$", low):
            p = low + "es"
        else:
            p = low + "s"
        out.add(f"{head} {p}".strip())
    return out
