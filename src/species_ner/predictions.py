"""Shared prediction format — agree on this with your colleague.

One JSON object per line: {"id": "<sentence id>", "spans": [[start, end], ...]}
Token indices, end exclusive, same sentences/ids as `data.load`. The BERT models can
write the same file, so one evaluator scores everything.
"""
from __future__ import annotations

import json
from pathlib import Path

from .data import Span


def write(path: Path, preds: dict[str, list[Span]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for sid, spans in preds.items():
            f.write(json.dumps({"id": sid, "spans": [list(s) for s in spans]}) + "\n")


def read(path: Path) -> dict[str, list[Span]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        out[row["id"]] = [tuple(s) for s in row["spans"]]
    return out
