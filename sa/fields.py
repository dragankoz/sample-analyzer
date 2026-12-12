"""Every analyzed property is stored as a field: value + confidence (0..1) + source.

When several sources give a value for the same property, `decide` picks one, keeps the others
as alternatives, and reports a disagreement so the file can go on the review queue.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


def F(value: Any, confidence: float, source: str, **extra: Any) -> dict:
    """Build a field dict. Extra keys (e.g. unit, note) are kept alongside."""
    d = {"value": _clean(value), "confidence": round(float(max(0.0, min(1.0, confidence))), 3), "source": source}
    for k, v in extra.items():
        if v is not None:
            d[k] = _clean(v)
    return d


def _clean(v: Any) -> Any:
    """Make numpy / float values JSON friendly and compact."""
    try:
        import numpy as np

        if isinstance(v, np.generic):
            v = v.item()
        elif isinstance(v, np.ndarray):
            v = v.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")):
            return None
        return round(v, 4)
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    return v


@dataclass
class Candidate:
    value: Any
    confidence: float
    source: str


@dataclass
class Decision:
    field: dict
    disagreement: str | None = None
    candidates: list[Candidate] = field(default_factory=list)


def decide(
    name: str,
    candidates: list[Candidate],
    same: Callable[[Any, Any], bool] | None = None,
    min_conf_to_flag: float = 0.5,
) -> Decision | None:
    """Pick the best-supported value.

    Candidates that agree (per `same`) pool their support; the winning group's best candidate
    becomes the value. Confidence rises when independent sources agree and drops when a
    confident source disagrees. A disagreement between two candidates that are both at least
    `min_conf_to_flag` confident is reported for the review queue.
    """
    cands = [c for c in candidates if c is not None and c.value is not None]
    if not cands:
        return None
    same = same or (lambda a, b: a == b)

    groups: list[list[Candidate]] = []
    for c in sorted(cands, key=lambda c: -c.confidence):
        for g in groups:
            if same(g[0].value, c.value):
                g.append(c)
                break
        else:
            groups.append([c])

    def support(g: list[Candidate]) -> float:
        # Independent agreeing sources: 1 - prod(1 - c)
        p = 1.0
        for c in g:
            p *= 1.0 - c.confidence
        return 1.0 - p

    groups.sort(key=support, reverse=True)
    win = groups[0]
    best = win[0]
    conf = support(win)
    disagreement = None
    if len(groups) > 1:
        rival = groups[1]
        rival_best = rival[0]
        # Penalize by the strongest disagreeing source.
        conf = conf * (1.0 - 0.5 * rival_best.confidence)
        if best.confidence >= min_conf_to_flag and rival_best.confidence >= min_conf_to_flag:
            disagreement = (
                f"{name}: {best.source} says {best.value!r} but {rival_best.source} says {rival_best.value!r}"
            )

    alts = [{"value": _clean(c.value), "confidence": round(c.confidence, 3), "source": c.source} for c in cands if c is not best]
    fld = F(best.value, conf, best.source, agreeing_sources=[c.source for c in win[1:]] or None, alternatives=alts or None)
    return Decision(field=fld, disagreement=disagreement, candidates=cands)
