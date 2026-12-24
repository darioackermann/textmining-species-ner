"""Load LINNAEUS / Species-800 as token-level sentences with gold spans.

The HF dataset scripts are legacy (not loadable with recent `datasets`), so we
download the zips they point to and parse the CoNLL-style TSVs ourselves.
Spans are (start, end) token indices, end exclusive, per sentence.
"""
from __future__ import annotations

import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

DATASETS = {
    "linnaeus": {
        "url": "https://huggingface.co/datasets/cambridgeltl/linnaeus/resolve/main/data/linnaeus.zip",
        "dir": "linnaeus",
    },
    "s800": {
        "url": "https://huggingface.co/datasets/spyysalo/species_800/resolve/main/data/s800.zip",
        "dir": "s800",
    },
}
SPLIT_FILES = {"train": "train.tsv", "validation": "devel.tsv", "test": "test.tsv"}

Span = tuple[int, int]


@dataclass
class Sentence:
    id: str
    tokens: list[str]
    spans: list[Span] = field(default_factory=list)  # gold, token indices, end exclusive

    @property
    def text(self) -> str:
        return " ".join(self.tokens)

    def mention(self, span: Span) -> str:
        return " ".join(self.tokens[span[0]:span[1]])


def download(name: str, data_dir: Path = DATA_DIR) -> Path:
    """Fetch and unzip a dataset into data/raw/<name>/ (idempotent)."""
    target = data_dir / "raw" / name
    if (target / SPLIT_FILES["train"]).exists():
        return target
    target.mkdir(parents=True, exist_ok=True)
    zpath = target / "archive.zip"
    urllib.request.urlretrieve(DATASETS[name]["url"], zpath)
    prefix = DATASETS[name]["dir"] + "/"
    with zipfile.ZipFile(zpath) as z:
        for member in z.namelist():
            if member.startswith(prefix) and member.endswith(".tsv"):
                (target / Path(member).name).write_bytes(z.read(member))
    zpath.unlink()
    return target


def bio_to_spans(tags: list[str]) -> list[Span]:
    """Tags like 'B', 'I', 'O', 'B-Species'. A stray I starts a new span."""
    spans, start = [], None
    for i, tag in enumerate(tags + ["O"]):
        kind = tag[0]
        if kind in ("B", "O") or (kind == "I" and start is None):
            if start is not None:
                spans.append((start, i))
                start = None
            if kind in ("B", "I"):
                start = i
    return spans


def parse_conll(text: str, prefix: str) -> list[Sentence]:
    sentences, tokens, tags = [], [], []

    def flush():
        if tokens:
            sentences.append(Sentence(f"{prefix}-{len(sentences)}", list(tokens), bio_to_spans(tags)))
            tokens.clear()
            tags.clear()

    for line in text.splitlines():
        if not line.strip() or line.startswith("-DOCSTART-"):
            flush()
            continue
        token, tag = line.rsplit("\t", 1)
        tokens.append(token)
        tags.append(tag.strip())
    flush()
    return sentences


def load(name: str, split: str, data_dir: Path = DATA_DIR) -> list[Sentence]:
    path = download(name, data_dir) / SPLIT_FILES[split]
    return parse_conll(path.read_text(encoding="utf-8"), f"{name}-{split}")
