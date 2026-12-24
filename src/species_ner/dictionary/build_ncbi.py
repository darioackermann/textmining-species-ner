"""Build species dictionaries from NCBI Taxonomy (taxdump).

names.dmp fields: tax_id | name | unique name | name class
nodes.dmp fields: tax_id | parent | rank | ...

Names are split into groups (see GROUPS); `assemble` picks groups and expansions.
"""
from __future__ import annotations

import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

from ..data import DATA_DIR

URL = "https://ftp.ncbi.nlm.nih.gov/pub/taxonomy/taxdump.tar.gz"
TAXDUMP = DATA_DIR / "raw" / "taxdump"
SPECIES_AND_BELOW = {"species", "subspecies", "varietas", "forma", "strain", "isolate", "serotype", "serogroup", "biotype", "pathogroup", "forma specialis", "morph", "subvariety", "subsection"}

GROUPS = {  # group -> (name classes, ranks or None)
    "sci": ({"scientific name", "synonym", "equivalent name"}, SPECIES_AND_BELOW),
    "common": ({"genbank common name", "common name"}, SPECIES_AND_BELOW),
    "acronym": ({"acronym", "genbank acronym"}, SPECIES_AND_BELOW),
    "genus": ({"scientific name", "synonym"}, {"genus"}),
}


def ensure_taxdump() -> None:
    if (TAXDUMP / "names.dmp").exists():
        return
    TAXDUMP.mkdir(parents=True, exist_ok=True)
    tgz = TAXDUMP / "taxdump.tar.gz"
    if not tgz.exists():
        urllib.request.urlretrieve(URL, tgz)
    with tarfile.open(tgz) as t:
        for name in ("names.dmp", "nodes.dmp"):  # extract by explicit name only
            (TAXDUMP / name).write_bytes(t.extractfile(name).read())


def _rows(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield [x.strip() for x in line.rstrip("\n").rstrip("|").split("\t|\t")]


# nodes.dmp division ids (division.dmp): 7 synthetic/chimeric, 8 unassigned, 11 environmental samples.
# These hold junk "species" such as 'other', 'none', 'unknown', 'not shown', 'synthetic'.
JUNK_DIVISIONS = {"7", "8", "11"}


def load_names(exclude_junk_divisions: bool = False) -> list[tuple[str, str, str, str]]:
    """(tax_id, name, name_class, rank) for every entry in names.dmp."""
    ensure_taxdump()
    nodes = {r[0]: (r[2], r[4]) for r in _rows(TAXDUMP / "nodes.dmp")}
    out = []
    for r in _rows(TAXDUMP / "names.dmp"):
        rank, div = nodes.get(r[0], ("", ""))
        if exclude_junk_divisions and div in JUNK_DIVISIONS:
            continue
        out.append((r[0], r[1], r[3], rank))
    return out


def groups(names=None) -> dict[str, set[str]]:
    """Name sets per group (sci / common / acronym / genus)."""
    names = names if names is not None else load_names()
    return {g: {n for _, n, c, r in names if c in cl and (rk is None or r in rk)}
            for g, (cl, rk) in GROUPS.items()}


def assemble(g: dict[str, set[str]], use=("sci",), abbrev=False, plurals=False, human=False, extra=()) -> set[str]:
    """Combine groups and optional expansions into one dictionary."""
    from . import expand
    out: set[str] = set().union(*(g[k] for k in use))
    if abbrev:
        out |= expand.abbreviate(g["sci"])
    if plurals and "common" in use:
        out |= expand.pluralize(g["common"])
    if isinstance(human, (list, tuple, set, frozenset)):      # explicit list of human terms (knowledge-ladder experiments)
        out |= set(human)
    elif human:
        out |= set(expand.HUMAN_TERMS_V2 if human == "v2" else expand.HUMAN_TERMS)
    out |= set(extra)
    return out


def summary(names=None) -> Counter:
    names = names if names is not None else load_names()
    return Counter((c, r) for _, _, c, r in names)
