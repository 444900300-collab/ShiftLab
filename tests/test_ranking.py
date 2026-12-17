import unittest
from dataclasses import replace
from itertools import combinations
from statistics import fmean

from shiftlab.analysis import compact, contrasts, summaries
from shiftlab.inputs import FAMILY, TASKS, Log
from shiftlab.ranking import Features, Reference, budget_size, draw, pair_metrics, rank_groups, subset
from shiftlab.replay import (decimal, expected_found, feature_view, frozen_panels, outcomes,
                             recall, replay)


def fixture(offset=0):
    """Six distinct, nonconstant reference columns per target with no shared external data."""
    records = {}
    for i, name in enumerate(FAMILY):
        def column(shift):
            return tuple(int((j + shift + offset) % 30 < 20) for j in range(30))
        records[name] = Log(("A",) * 30, ("A",) * 30, ("B",) * 30, column(2*i),
                            column(2*i + 1), tuple(j / 30 for j in range(30)))
    return records


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.view = Features(
            "qwen", (1, 1, 0, 1), (0.7, 0.2, 0.1, 0.2),
            (Reference("llama", "old", (0, 0, 0, 1)),
             Reference("mistral", "old", (0, 0, 0, 0))),
        )

    def test_mask_order_lowconf_and_eligibility(self):
        self.assertEqual(rank_groups(self.view, 3), ((0, 1), (3,)))
        self.assertEqual(rank_groups(self.view, 3, True), ((1,), (0,), (3,)))
        self.assertEqual(rank_groups(self.view, 2, True), ((1, 3), (0,)))
        self.assertEqual(subset(self.view.refs, 2), self.view.refs[1:])
        for mask in (0, -1, 4):
            with self.assertRaises(ValueError):
                subset(self.view.refs, mask)

    def test_reference_identifiers_and_values(self):
        r = self.view.refs[0]
        for other in (r, replace(r, pair="mistral"), replace(r, side="invalid"),
                      replace(r, pair="unknown"), replace(r, correct=(0,))):
            with self.assertRaises(ValueError):
                replace(self.view, refs=(r, other))

    def test_family_aliases_are_blocked(self):
        for target, pair in (("qwen", "qwen2"), ("qwen", "qwen"), ("llama", "llama23"),
                             ("mistral", "mistral"), ("gemma12", "gemma12")):
            with self.subTest(pair=pair), self.assertRaisesRegex(ValueError, "family"):
                replace(self.view, target=target, refs=(replace(self.view.refs[0], pair=pair),))

    def test_exact_tie_expectation_against_exhaustive_sampling(self):
        groups = ((0,), (1, 2, 3, 4), (5,))
        event = (1, 0, 0, 0, 1, 1)
        exact = fmean(1 + sum(event[i] for i in pick) for pick in combinations(groups[1], 2))
        self.assertEqual(expected_found(groups, event, 3), exact)
        self.assertEqual(expected_found(groups, event, 0), 0)
        self.assertEqual(expected_found(groups, event, 6), 3)
        with self.assertRaises(ValueError):
            expected_found(groups, event, 7)

    def test_zero_events_do_not_claim_perfect_recall(self):
        self.assertIsNone(recall(0, 0))
        self.assertEqual(decimal(None), "")
        self.assertEqual(outcomes((1, 0, 0, 1), (0, 1, 0, 1)), (1, 0, 0, 0))
        with self.assertRaises(ValueError):
            outcomes((1,), ())

    def test_integer_budget_and_seeded_shortlist(self):
        self.assertEqual(budget_size(1050, 5), 52)
        self.assertEqual(budget_size(0, 20), 0)
        for pct in (-1, 101, 0.1):
            with self.assertRaises(ValueError):
                budget_size(1050, pct)
        groups = rank_groups(self.view, 3)
        selected = draw(groups, 2, 42)
        self.assertEqual(selected, draw(groups, 2, 42))
        self.assertEqual(set(selected), {0, 1})

    def test_half_up_original_javascript_boundary(self):
        self.assertEqual(decimal(12.00390625), "12.0039063")
        self.assertEqual(decimal(-0.00390625), "-0.0039063")


class LeakageTests(unittest.TestCase):
    def test_mutating_target_outcomes_cannot_change_rankings_or_selection(self):
        logs = {task: fixture(i) for i, task in enumerate(TASKS)}
        task = "GPQA"
        def plans():
            return tuple(frozen_panels({t: feature_view(data, "qwen") for t, data in logs.items()}, task))
        before = plans()
        for data in logs.values():
            x = data["qwen"]
            data["qwen"] = replace(x, new=tuple(1 - a for a in x.new), new_pred=("X",) * 30)
        self.assertEqual(before, plans())

    def test_heldout_reference_changes_do_not_affect_source_statistics(self):
        views = {task: feature_view(fixture(), "qwen") for task in TASKS}
        def stats():
            return [p[2] for p in frozen_panels(views, "GPQA")]
        before = stats()
        view = views["GPQA"]
        refs = tuple(replace(r, correct=tuple(1 - a for a in r.correct)) for r in view.refs)
        views["GPQA"] = replace(view, refs=refs)
        self.assertEqual(before, stats())
        with self.assertRaisesRegex(ValueError, "other tasks"):
            pair_metrics({"GPQA": refs, "GSM8K": refs}, "GPQA", (0, 1))

    def test_reordered_source_panels_rejected(self):
        views = {task: feature_view(fixture(), "qwen") for task in TASKS}
        views["GPQA"] = replace(views["GPQA"], refs=views["GPQA"].refs[::-1])
        with self.assertRaisesRegex(ValueError, "identities"):
            tuple(frozen_panels(views, "GSM8K"))

    def test_pair_metrics_hand_calculation(self):
        a, b = self_refs = (Reference("mistral", "old", (1, 1, 0, 0)),
                            Reference("llama", "old", (1, 0, 0, 1)))
        self.assertEqual(pair_metrics({"a": self_refs, "b": self_refs}, "held", (0, 1)),
                         (0, 0.5, 0.5))
        with self.assertRaisesRegex(ValueError, "constant"):
            pair_metrics({"a": (replace(a, correct=(0,) * 4), b), "b": self_refs}, "held", (0, 1))

    def test_synthetic_replay_visits_all_keys_and_secondary_analysis(self):
        data = {task: fixture(i) for i, task in enumerate(TASKS)}
        rows = replay(data)
        self.assertEqual(len({(r[0], r[1], r[2], r[6]) for r in rows}), 2268)
        self.assertEqual(sum(r[14] != "" for r in rows), 540)
        self.assertEqual(len(summaries(rows)["pair_policies.csv"].splitlines()), 109)
        logs = data["GPQA"]
        view = feature_view(logs, "qwen")
        compacted = compact(view, logs["qwen"].new)
        delta = contrasts(compacted, range(30))[0]
        means = [fmean(float(r[11]) for r in rows if r[:3] == ("GPQA", "qwen", 10)
                       and r[8:10] == (2, families)) for families in (1, 2)]
        self.assertAlmostEqual(delta, means[1] - means[0], places=6)
