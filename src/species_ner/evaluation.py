"""Entity-level P/R/F1 with seen/unseen breakdown. Three matching modes (all reported side by side in the research):

  strict     exact span match (headline metric, comparable with the literature and the BERT models)
  overlap    any overlap counts (lenient; same organism, different span = correct)
  canonical  strict match AFTER cutting strain/isolate/serotype and 'sp . nov .' tails from BOTH gold and predictions
             (a symmetric sensitivity check; it must be applied to every method alike)

'seen' = the mention's lowercased surface form occurs as a gold mention in the training data of the model under test.
For recall the gold mention is checked. For precision, `seen_by="surface"` (default, original behaviour) checks the predicted
string; `seen_by="overlap"` lets a predicted span inherit the subset of the gold mention it overlaps (so a boundary variant
such as "X strain B4" of a seen mention "X" is not counted as an unseen false alarm) and falls back to its own string otherwise.
"""
from __future__ import annotations

from .data import Sentence, Span


def seen_mentions(train: list[Sentence]) -> set[str]:
    return {s.mention(sp).lower() for s in train for sp in s.spans}


def _overlap(a: Span, b: Span) -> bool:
    return a[0] < b[1] and b[0] < a[1]


_TAIL_WORDS = {"strain", "strains", "isolate", "isolates", "serotype", "serovar"}
_NOV = {"nov", "n"}


def canonical_span(tokens: list[str], span: Span) -> Span:
    """Cut a trailing strain/isolate/serotype designation ('X strain B4') or 'sp . nov .'-style tail from a span.
    The cut word must not be the first token (e.g. 'strain Bacillus subtilis ...' is left alone)."""
    s, e = span
    for i in range(s + 1, e):
        if tokens[i].lower() in _TAIL_WORDS:
            e = i
            break
    for i in range(s + 1, e - 2):
        if tokens[i].lower() in ("sp", "gen", "comb") and tokens[i + 1] == "." and tokens[i + 2].lower() in _NOV:
            e = i
            break
    return (s, e) if e > s else span


def _canon_list(tokens: list[str], spans: list[Span]) -> list[Span]:
    seen, out = set(), []
    for sp in spans:
        c = canonical_span(tokens, sp)
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def canonicalize(gold: list[Sentence], pred: dict[str, list[Span]]) -> tuple[list[Sentence], dict[str, list[Span]]]:
    g2 = [Sentence(s.id, s.tokens, _canon_list(s.tokens, s.spans)) for s in gold]
    p2 = {s.id: _canon_list(s.tokens, pred.get(s.id, [])) for s in gold}
    return g2, p2


def error_breakdown(gold: list[Sentence], pred: dict[str, list[Span]]) -> dict[str, int]:
    """Strict errors split into: boundary_only (a wrong span overlapping a missed gold mention: costs 1 FP + 1 FN under strict),
    pure_fp (false alarm overlapping nothing), pure_fn (miss with no overlapping prediction)."""
    tp = boundary = pure_fp = pure_fn = 0
    for s in gold:
        g, p = set(s.spans), set(pred.get(s.id, []))
        tp += len(g & p)
        wrong_p, missed_g = p - g, g - p
        for x in wrong_p:
            if any(_overlap(x, y) for y in missed_g):
                boundary += 1
            else:
                pure_fp += 1
        pure_fn += sum(1 for y in missed_g if not any(_overlap(x, y) for x in wrong_p))
    return {"tp": tp, "boundary_only": boundary, "pure_fp": pure_fp, "pure_fn": pure_fn}


def evaluate(
    gold: list[Sentence],
    pred: dict[str, list[Span]],
    train: list[Sentence] | None = None,
    mode: str = "strict",       # "strict" | "overlap" | "canonical"  (see module docstring)
    seen_by: str = "surface",   # "surface" | "overlap"
) -> dict[str, dict]:
    if mode == "canonical":
        gold, pred = canonicalize(gold, pred)
        mode = "strict"
    known = seen_mentions(train) if train is not None else None
    subsets = ["all"] + (["seen", "unseen"] if known is not None else [])
    counts = {k: [0, 0, 0] for k in subsets}  # [tp counted on preds, n_pred, n_gold]
    tp_gold = {k: 0 for k in subsets}

    def keys(sent: Sentence, span: Span):
        yield "all"
        if known is not None:
            yield "seen" if sent.mention(span).lower() in known else "unseen"

    for sent in gold:
        g, p = sent.spans, pred.get(sent.id, [])
        for sp in g:
            hit = any((sp == q) if mode == "strict" else _overlap(sp, q) for q in p)
            for k in keys(sent, sp):
                counts[k][2] += 1
                tp_gold[k] += hit
        for sp in p:
            hit = any((sp == q) if mode == "strict" else _overlap(sp, q) for q in g)
            pkeys = keys(sent, sp)
            if seen_by == "overlap" and known is not None:
                anchor = next((q for q in g if _overlap(sp, q)), None)
                if anchor is not None:
                    pkeys = keys(sent, anchor)
            for k in pkeys:
                counts[k][1] += 1
                counts[k][0] += hit

    out = {}
    for k, (tp_p, n_pred, n_gold) in counts.items():
        # None = undefined (no predictions -> precision; no gold -> recall/F1), not zero.
        precision = tp_p / n_pred if n_pred else None
        recall = tp_gold[k] / n_gold if n_gold else None
        if recall is None:
            f1 = None
        else:  # with no predictions F1 is 0 by convention (recall is 0 as well)
            p_ = precision or 0.0
            f1 = 2 * p_ * recall / (p_ + recall) if p_ + recall else 0.0
        out[k] = {"precision": precision, "recall": recall, "f1": f1, "n_pred": n_pred, "n_gold": n_gold}
    return out


def fmt(x: float | None, nd: int = 3) -> str:
    """Format a metric; undefined values print as 'n/a'."""
    return "n/a" if x is None else f"{x:.{nd}f}"
