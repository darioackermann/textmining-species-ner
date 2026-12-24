"""Parse raw LLM output into mention strings (tolerant of code fences / chatter)."""
from __future__ import annotations

import json
import re


def parse_mentions(raw: str) -> list[str] | None:
    """Return list of strings, or None if unparseable (count these as format failures)."""
    m = re.search(r"\[.*\]", raw, flags=re.S)
    if not m:
        return None
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return [x for x in items if isinstance(x, str)] if isinstance(items, list) else None
