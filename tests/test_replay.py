"""The committed aggregate is an oracle only. Replay never reads it to compute scores."""

import csv
import io
import os
import unittest
from dataclasses import replace
from pathlib import Path
from statistics import fmean

from shiftlab.__main__ import REFERENCE
from shiftlab.analysis import compact, contrasts
from shiftlab.inputs import MANIFEST, TARGETS, TASKS, load_logs
from shiftlab.replay import (FIELDS, csv_bytes, experiment, feature_view, frozen_panels,
                             replay, verify)

CACHE = Path(os.environ.get("SHIFTLAB_DATA_DIR", ".cache/shiftlab"))


class ReferenceTests(unittest.TestCase):
    def test_digest_and_full_factorial_keys(self):
        data = REFERENCE.read_bytes()
        self.assertEqual(verify(data), MANIFEST["expected_sha256"])
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
        expected = {(t, a, b, m) for t in TASKS for a in TARGETS
                    for b in (5, 10, 20) for m in range(1, 64)}
        keys = {(r["task"], r["target_pair"], int(r["budget_pct"]), int(r["mask"])) for r in rows}
        self.assertEqual(keys, expected)
        self.assertEqual(len(rows), len(keys))

    def test_tamper_detection(self):
        actual = REFERENCE.read_bytes()
        changed = actual.replace(b"qwen", b"xxxx", 1)
        with self.assertRaisesRegex(ValueError, "line 2"):
            verify(changed, actual)
        with self.assertRaisesRegex(ValueError, "reference file"):
            verify(actual, changed)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            verify(changed)


@unittest.skipUnless("SHIFTLAB_DATA_DIR" in os.environ or CACHE.exists(),
                     "Run python -m shiftlab fetch first for the real-data integration tests")
class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.logs = load_logs(CACHE, offline=True)
        cls.rows = replay(cls.logs)

    def test_all_rows_byte_for_byte(self):
        result = csv_bytes(FIELDS, self.rows)
        self.assertEqual(verify(result, REFERENCE.read_bytes()), MANIFEST["expected_sha256"])

    def test_published_counts(self):
        cases = [r for r in self.rows if r[2] == 10 and r[6] == 63]
        self.assertEqual(len(cases), 12)
        self.assertEqual([sum(r[k] for r in cases) for k in (3, 4, 5)], [7901, 1576, 785])
        self.assertAlmostEqual(fmean(float(r[11]) for r in cases), 23.89479396, places=6)
        self.assertAlmostEqual(fmean(float(r[13]) for r in cases), 24.68596634, places=6)

    def test_shuffled_target_changes_scores_but_cannot_change_plan(self):
        task, target = "GPQA", "qwen"
        mutated = {t: logs.copy() for t, logs in self.logs.items()}
        original = mutated[task][target]
        mutated[task][target] = replace(original, new=original.new[::-1],
                                        new_pred=original.new_pred[::-1])

        def plans(data):
            views = {t: feature_view(logs, target) for t, logs in data.items()}
            return tuple(frozen_panels(views, task))

        self.assertEqual(plans(self.logs), plans(mutated))
        self.assertNotEqual(list(experiment(self.logs, task, target)),
                            list(experiment(mutated, task, target)))

    def test_histogram_bootstrap_matches_direct_ranking(self):
        for task in TASKS:
            for target in TARGETS:
                data = self.logs[task]
                codes = compact(feature_view(data, target), data[target].new)
                values = contrasts(codes, range(len(codes)))
                panels = [r for r in self.rows if r[:3] == (task, target, 10)]
                by_size = {n: fmean(float(r[11]) for r in panels if r[8] == n) for n in range(1, 7)}
                self.assertAlmostEqual(values[3], by_size[6] - by_size[5], places=6)
                self.assertAlmostEqual(values[4], by_size[6] - by_size[1], places=6)
