"""Prompt construction for zero- and few-shot species extraction.

Design choices to ablate (keep each as a config option, not hard-coded):
- instruction detail: bare vs. with annotation guidelines (what counts as a species mention:
  scientific names, common names like 'mice', strains?, genus-only?)
- output format: JSON list of surface strings (mapped back via spans.mentions_to_spans)
- k-shot example selection: random (seeded) vs. similar-to-query; ALWAYS from the train split
  of the dataset(s) the model is allowed to 'know', never from test.
"""
from __future__ import annotations

import json
import random

from ..data import Sentence

HEAD = "Extract all species names (scientific names and common names of organisms) from the biomedical text."
TAIL = "Return a JSON list of the exact strings as they appear in the text, or [] if there are none. Return only the JSON."
INSTRUCTION = f"{HEAD} {TAIL}"  # P0 (bare); byte-identical to the original prompt so earlier pilots stay comparable

# P1: generic guidelines, only rules on which LINNAEUS and S800 agree (evidence: configs/prompt_guidelines_draft.md)
_MARK = [
    'scientific names of species and of anything below species, e.g. "Escherichia coli", "E . coli", "Aspergillus nidulans", '
    'including a strain, isolate or serotype written as part of the name ("E . coli K-12")',
    'genus names when the text uses them to refer to the organism, e.g. "Bdellovibrio"',
    'common names of organisms, singular or plural, e.g. "mice", "yeast", "rice", "brown trout", "cattle"',
    'virus names and virus acronyms, e.g. "HIV - 1", "HCV", "influenza A virus"',
    'the word "human" / "humans"',
]
_NOT = [
    'general group words and adjectives: "bacteria", "fungi", "viruses", "plants", "animals", "mammals", "fungal", "viral"',
    'names of higher taxa (family, order, class, phylum), e.g. "Alphaproteobacteria", "Hypocreales", "Formicidae"',
    "genes, proteins, diseases, cell lines or chemicals, even when they contain an organism name",
]
# P2 = P1 + the single rule on which the corpora disagree (an ORACLE condition: tells the model the target convention)
# P1b (post-hoc revision, motivated by validation boundary errors): no strain clause in the first rule, plus a "do not include" rule
_MARK_B0 = 'scientific names of species and of anything below species, e.g. "Escherichia coli", "E . coli", "Aspergillus nidulans"'
_NOT_STRAIN = 'a strain, isolate or serotype designation that follows a species name: in "Variovorax paradoxus strain B4" mark only "Variovorax paradoxus"'
_P2_MARK = {"linnaeus": 'these words for people, which refer to the species human: "patients", "patient", "people", "persons", "children", "women", "men", "participants"; and "murine" (= mouse)'}
_P2_NOT = {"linnaeus": 'other words for people, e.g. "subjects", "individuals", "controls", "adults", "child"',
           "s800": 'other words for people ("patients", "people", "women", "children"): only "human" / "humans" counts'}


def instruction(variant: str = "P0", dataset: str | None = None) -> str:
    """P0 bare | P1 generic guidelines | P1b = P1 without the strain clause (post-hoc) | P2 guidelines + target-corpus person-word convention."""
    if variant == "P0":
        return INSTRUCTION
    mark, notm = list(_MARK), list(_NOT)
    if variant == "P2":
        if dataset not in ("linnaeus", "s800"):
            raise ValueError("P2 needs dataset= 'linnaeus' or 's800'")
        mark += [_P2_MARK[dataset]] if dataset in _P2_MARK else []
        notm += [_P2_NOT[dataset]] if dataset in _P2_NOT else []
    elif variant == "P1b":
        mark[0] = _MARK_B0
        notm.append(_NOT_STRAIN)
    elif variant != "P1":
        raise ValueError(f"unknown prompt variant {variant!r}")
    guide = ("Mentions of organisms are marked as in the NCBI Taxonomy.\n\nMark as a mention:\n" + "\n".join(f"- {m};" for m in mark)
             + "\n\nDo NOT mark:\n" + "\n".join(f"- {m};" for m in notm)
             + "\n\nCopy every mention exactly as written in the text, with its original spacing.")
    return f"{HEAD}\n\n{guide}\n\n{TAIL}"


def zero_shot(sentence: Sentence, instr: str = INSTRUCTION) -> str:
    return f"{instr}\n\nText: {sentence.text}\nAnswer:"


def pick_examples(pool: list[Sentence], k: int, seed: int = 0, positive_frac: float = 0.5) -> list[Sentence]:
    rng = random.Random(seed)
    pos = [s for s in pool if s.spans]
    neg = [s for s in pool if not s.spans]
    n_pos = round(k * positive_frac)
    return rng.sample(pos, min(n_pos, len(pos))) + rng.sample(neg, min(k - n_pos, len(neg)))


def few_shot(sentence: Sentence, examples: list[Sentence], instr: str = INSTRUCTION) -> str:
    shots = "\n\n".join(
        f"Text: {e.text}\nAnswer: {json.dumps([e.mention(sp) for sp in e.spans])}" for e in examples
    )
    return f"{instr}\n\n{shots}\n\nText: {sentence.text}\nAnswer:"
