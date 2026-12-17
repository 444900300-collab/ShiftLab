"""Descriptive summaries and optional paired question bootstrap for the primary rule."""

from collections import defaultdict
from statistics import fmean

from .inputs import TARGETS, TASKS
from .replay import BUDGETS, FIELDS, csv_bytes, decimal, feature_view, outcomes

RECALL_COLUMNS = ("recall_random_tie_pct", "recall_lowconf_tie_pct")


def summaries(rows):
    grouped = defaultdict(list)
    pairs = defaultdict(list)
    for row in rows:
        r = dict(zip(FIELDS, row))
        pct, k = r["budget_pct"], r["num_models"]
        group = (r["task"], r["target_pair"])
        for task in (group[0], "all"):
            for families in (r["num_families"], "all"):
                grouped[pct, task, k, families].append(r)
        if k == 2:
            pairs[pct, group].append(r)

    summary = []
    for key, records in grouped.items():
        means = [decimal(fmean(float(r[c]) for r in records if r[c] != ""))
                 if any(r[c] != "" for r in records) else "" for c in RECALL_COLUMNS]
        summary.append((*key, len(records), *means))
    rankings = []
    for (pct, (task, target)), options in pairs.items():
        for strategy, column, order in (
            ("min_error_phi", "other_tasks_mean_error_phi", 1),
            ("max_accuracy", "other_tasks_mean_accuracy", -1),
            ("max_disagreement", "other_tasks_mean_disagreement", -1),
        ):
            chosen = min(options, key=lambda r: (order * float(r[column]), r["mask"]))
            rankings.append((task, target, pct, strategy, chosen["mask"],
                             chosen["reference_models"], chosen[RECALL_COLUMNS[0]]))
    return {
        "summary.csv": csv_bytes(
            ("budget_pct", "task", "num_models", "num_families", "panels", *RECALL_COLUMNS),
            summary),
        "pair_policies.csv": csv_bytes(
            ("task", "target_pair", "budget_pct", "source_rule", "mask",
             "reference_models", "recall_random_tie_pct"), rankings),
    }


# The six columns are adjacent old/new pairs from three other families.
MASKS = tuple((m, tuple((m & code).bit_count() for code in range(64)),
               (m.bit_count(), sum(bool(m & family) for family in (3, 12, 48))))
              for m in range(1, 64))
CONTRASTS = {
    "two_models_more_families": ((2, 2), (2, 1)),
    "three_models_more_families": ((3, 3), (3, 2)),
    "four_models_more_families": ((4, 3), (4, 2)),
    "six_minus_five": ((6, 3), (5, 3)),
    "six_minus_one": ((6, 3), (1, 1)),
    "six_minus_three_distinct": ((6, 3), (3, 3)),
}


def compact(view, new):
    # One value per question. Bit 6 stores the outcome for evaluation only.
    labels = outcomes(view.old, new)
    return tuple(
        sum((1 - ref.correct[i]) << j for j, ref in enumerate(view.refs)) + 64 * labels[i]
        if ok else -1 for i, ok in enumerate(view.old)
    )


def contrasts(codes, indices):
    """Histogram evaluation equivalent to expected_found at the 10% budget."""
    hist = [0] * 129  # -1 maps to a separate bucket of ineligible items
    for i in indices:
        hist[codes[i]] += 1
    total = sum(hist[64:128])
    if not total:
        raise ValueError("Bootstrap draw contains no regressions; contrast is undefined")
    budget = sum(hist[:128]) // 10
    support = [(c, hist[c] + hist[c + 64], hist[c + 64])
               for c in range(64) if hist[c] or hist[c + 64]]
    groups = defaultdict(list)
    for _, scores, group in MASKS:
        counts, events = [0] * 7, [0] * 7
        for code, n, g in support:
            bucket = scores[code]
            counts[bucket] += n
            events[bucket] += g
        hits, left = 0.0, budget
        for j in range(group[0], -1, -1):
            if left == 0:
                break
            if counts[j]:
                take = min(left, counts[j])
                hits += events[j] * (take / counts[j])
                left -= take
        groups[group].append(hits * 100 / total)
    means = {g: fmean(v) for g, v in groups.items()}
    return [means[a] - means[b] for a, b in CONTRASTS.values()]


def _averages(rows):
    return [fmean(col) for col in zip(*rows)]


def bootstrap(logs, repetitions=2000, seed=20261216):
    """Match the original LCG and one-based percentile ranks 50 and 1950."""
    if repetitions < 40 or repetitions % 40:
        raise ValueError("Repetitions must be a positive multiple of 40")
    state = seed
    compacted = {task: [compact(feature_view(logs[task], t), logs[task][t].new) for t in TARGETS]
                 for task in TASKS}
    draws = defaultdict(list)
    for step in range(repetitions + 1):
        current = []
        for task, cases in compacted.items():
            n = len(cases[0])
            if not step:
                sample = range(n)
            else:
                sample = []
                for _ in range(n):
                    state = (1664525 * state + 1013904223) % (2 ** 32)
                    sample.append((state * n) >> 32)
            result = _averages(contrasts(codes, sample) for codes in cases)
            draws[task].append(result)
            current.append(result)
        draws["all"].append(_averages(current))
    output = []
    for task, values in draws.items():
        for name, col in zip(CONTRASTS, zip(*values)):
            ordered = sorted(col[1:])
            low, high = ordered[repetitions // 40 - 1], ordered[39 * repetitions // 40 - 1]
            output.append((task, name, decimal(col[0]), decimal(low), decimal(high), repetitions, seed))
    return csv_bytes(("task", "contrast", "difference_pp", "lower_pp", "upper_pp",
                      "resamples", "seed"), output)
