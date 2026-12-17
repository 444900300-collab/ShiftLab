"""Label-blind ranking. No target-new predictions or outcomes enter this module."""

import math
import random
from dataclasses import dataclass

from .inputs import FAMILY, POOL, TARGETS


@dataclass(frozen=True)
class Reference:
    pair: str
    side: str
    correct: tuple[int, ...]

    @property
    def name(self):
        return f"{self.pair}_{self.side}"


@dataclass(frozen=True)
class Features:
    target: str
    old: tuple[int, ...]
    confidence: tuple[float, ...]
    refs: tuple[Reference, ...]

    def __post_init__(self):
        if self.target not in TARGETS:
            raise ValueError("Unknown target")
        if not self.old or len(self.old) != len(self.confidence):
            raise ValueError("Misaligned old-model features")
        if not all(math.isfinite(x) for x in self.confidence):
            raise ValueError("Nonfinite confidence")
        if not self.refs or len({r.name for r in self.refs}) != len(self.refs):
            raise ValueError("Empty or duplicate reference identifiers")
        for ref in self.refs:
            if ref.pair not in FAMILY or ref.side not in ("old", "new"):
                raise ValueError("Unknown reference")
            if FAMILY[ref.pair] == FAMILY[self.target]:
                raise ValueError("Target-family leakage")
            if ref.pair not in POOL or len(ref.correct) != len(self.old):
                raise ValueError("Unexpected or misaligned reference")
        if len({r.correct for r in self.refs}) != len(self.refs):
            raise ValueError("Duplicate reference correctness vectors")


def subset(refs, mask):
    if not 1 <= mask < (1 << len(refs)):
        raise ValueError("Panel mask is outside the nonempty reference subsets")
    return tuple(ref for i, ref in enumerate(refs) if mask & (1 << i))


def budget_size(n, pct):
    if not isinstance(pct, int) or not 0 <= pct <= 100:
        raise ValueError("Budget must be an integer percentage from 0 to 100")
    return n * pct // 100


def rank_groups(features, mask, lowconf=False):
    """Return descending priority groups. Each tuple is one exact tie."""
    panel = subset(features.refs, mask)
    buckets = {}
    for i, passed in enumerate(features.old):
        if passed:
            wrong = sum(1 - ref.correct[i] for ref in panel)
            key = (-wrong, features.confidence[i] if lowconf else 0)
            buckets.setdefault(key, []).append(i)
    return tuple(tuple(buckets[key]) for key in sorted(buckets))


def draw(groups, n, seed):
    """Draw one concrete shortlist. The main replay integrates over all such draws."""
    rng = random.Random(seed)
    selected = []
    for group in groups:
        if len(selected) == n:
            break
        selected.extend(rng.sample(group, min(n - len(selected), len(group))))
    return selected


def pair_metrics(sources, held_out, indices):
    """Equally weight the two other tasks, using reference outcomes on ALL rows."""
    if held_out in sources or len(sources) != 2:
        raise ValueError("Pair statistics require exactly two other tasks")
    i, j = indices
    measures = []
    for refs in sources.values():
        a, b = refs[i].correct, refs[j].correct
        n = len(a)
        pa, pb = (n - sum(a)) / n, (n - sum(b)) / n
        both = sum(not x and not y for x, y in zip(a, b)) / n
        scale = math.sqrt(pa * pb * (1 - pa) * (1 - pb))
        if not scale:
            raise ValueError("Undefined error correlation for a constant reference")
        measures.append(((both - pa * pb) / scale, 1 - (pa + pb) / 2, pa + pb - 2 * both))
    return tuple((x + y) / 2 for x, y in zip(*measures))
