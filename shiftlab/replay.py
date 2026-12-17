"""Build isolated feature views, rank panels and evaluate their expected recall."""

import csv
import hashlib
import io
from decimal import Decimal, ROUND_HALF_UP
from itertools import combinations

from .inputs import FAMILY, MANIFEST, POOL, TARGETS, TASKS
from .ranking import Features, Reference, budget_size, pair_metrics, rank_groups, subset

BUDGETS = (5, 10, 20)
FIELDS = (
    "task", "target_pair", "budget_pct", "eligible_old_correct", "regressions", "rerun_n",
    "mask", "reference_models", "num_models", "num_families", "found_random_tie",
    "recall_random_tie_pct", "found_lowconf_tie", "recall_lowconf_tie_pct",
    "other_tasks_mean_error_phi", "other_tasks_mean_accuracy", "other_tasks_mean_disagreement",
)
N_ROWS = len(TASKS) * len(TARGETS) * len(BUDGETS) * 63


def feature_view(logs, target):
    refs = tuple(
        Reference(pair, side, getattr(logs[pair], side))
        for pair in POOL if FAMILY[pair] != FAMILY[target]
        for side in ("old", "new")
    )
    if len(refs) != 6:
        raise ValueError("Expected six references from three other families")
    return Features(target, logs[target].old, logs[target].confidence, refs)


def frozen_panels(views, task):
    """Compute priorities and auxiliary statistics without a target-new outcome argument."""
    if set(views) != set(TASKS):
        raise ValueError("Unexpected task set")
    current = views[task]
    sources = {key: value.refs for key, value in views.items() if key != task}
    names = tuple(r.name for r in current.refs)
    for refs in sources.values():
        if tuple(r.name for r in refs) != names:
            raise ValueError("Reference identities change between tasks")
    pairs = {(1 << i) | (1 << j): pair_metrics(sources, task, (i, j))
             for i, j in combinations(range(len(names)), 2)}
    for mask in range(1, 1 << len(names)):
        yield (mask, subset(current.refs, mask), pairs.get(mask, (None,) * 3),
               rank_groups(current, mask), rank_groups(current, mask, lowconf=True))


def outcomes(old, new):
    if len(old) != len(new):
        raise ValueError("Outcome length mismatch")
    return tuple(int(passed and not now) for passed, now in zip(old, new))


def expected_found(groups, labels, budget):
    """Uniform tie-breaking expectation, with fractional credit only at the boundary."""
    remaining, found = budget, 0.0
    for group in groups:
        if remaining == 0:
            break
        mass = sum(labels[i] for i in group)
        take = min(len(group), remaining)
        found += mass * (take / len(group))
        remaining -= take
    if remaining or budget < 0:
        raise ValueError("Budget outside the eligible population")
    return found


def recall(hit, total):
    return hit / total * 100 if total else None


def decimal(x):
    # The original replay used JavaScript toFixed(7): round exact binary ties away from zero.
    if x is None:
        return ""
    return format(Decimal.from_float(x).quantize(Decimal("0.0000001"), rounding=ROUND_HALF_UP), "f")


def experiment(logs, task, target):
    views = {key: feature_view(data, target) for key, data in logs.items()}
    # Freeze every ranking for this target before reading its new correctness vector.
    plans = tuple(frozen_panels(views, task))
    old = views[task].old
    labels = outcomes(old, logs[task][target].new)
    eligible, total = sum(old), sum(labels)
    for pct in BUDGETS:
        n = budget_size(eligible, pct)
        for mask, panel, metrics, primary, secondary in plans:
            a = expected_found(primary, labels, n)
            b = expected_found(secondary, labels, n)
            yield (task, target, pct, eligible, total, n, mask,
                   "+".join(ref.name for ref in panel), len(panel),
                   len({FAMILY[ref.pair] for ref in panel}),
                   decimal(a), decimal(recall(a, total)), decimal(b), decimal(recall(b, total)),
                   *map(decimal, metrics))


def replay(logs):
    return [row for task in TASKS for target in TARGETS for row in experiment(logs, task, target)]


def csv_bytes(columns, rows):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def verify(data, reference=None):
    """Compare all rows with the frozen digest. Optional reference enables precise diagnostics."""
    actual = hashlib.sha256(data).hexdigest()
    expected = MANIFEST["expected_sha256"]
    if reference is not None:
        if hashlib.sha256(reference).hexdigest() != expected:
            raise ValueError("The reference file differs from the published digest")
        if data != reference:
            first = data.decode().splitlines()
            second = reference.decode().splitlines()
            for line, (a, b) in enumerate(zip(first, second), 1):
                if a != b:
                    raise ValueError(f"Mismatch at line {line}\ncomputed: {a}\nexpected: {b}")
            raise ValueError("Output length or line endings differ from the reference")
    if actual != expected or data.count(b"\n") != N_ROWS + 1:
        raise ValueError(f"Replay verification failed: SHA-256 {actual}, expected {expected}")
    return actual
