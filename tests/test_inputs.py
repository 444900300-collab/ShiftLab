import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from shiftlab import inputs
from shiftlab.__main__ import main

HEADER = b"gold,old_pred,new_pred,old_correct,new_correct,conf_old,negative_flip,positive_flip\n"
SAMPLE = HEADER + b"A,A,C,1,0,0.7,1,0\nB,C,B,0,1,-0.3,0,1\n"


class InputTests(unittest.TestCase):
    def test_valid_rows_and_negative_confidence(self):
        log = inputs.parse(SAMPLE, 2, "sample")
        self.assertEqual(log.confidence, (0.7, -0.3))
        self.assertEqual(log.new, (0, 1))

    def test_malformed_inputs_are_rejected(self):
        invalid = (
            b"", SAMPLE.replace(b"gold", b"old_pred"),
            SAMPLE.replace(b"old_correct", b"missing"),
            SAMPLE.replace(b"0.7", b"nan"), SAMPLE.replace(b"0.7", b"inf"),
            SAMPLE.replace(b"A,A,C", b",A,C"), SAMPLE.replace(b"A,A,C", b"A,A,C,C"),
            SAMPLE.replace(b"1,0,0.7", b"1,2,0.7"), SAMPLE.replace(b"0.7,1,0", b"0.7,0,0"),
            SAMPLE.replace(b"0.7,1,0", b"0.7,1,1"), SAMPLE + SAMPLE.splitlines(True)[1],
        )
        for data in invalid:
            with self.subTest(row=data[-40:]), self.assertRaises(ValueError):
                inputs.parse(data, 2, "sample")

    def test_alignment_and_shared_checkpoint(self):
        base = inputs.parse(SAMPLE, 2, "sample")
        logs = dict.fromkeys(inputs.FAMILY, base)
        for earlier, later in inputs.ADJACENT:
            logs[earlier] = replace(base, new_pred=logs[later].old_pred, new=logs[later].old)
        inputs.align(logs, "fixture")
        shuffled = replace(base, gold=("B", "A"))
        with self.assertRaisesRegex(ValueError, "gold sequence"):
            inputs.align({**logs, "mistral": shuffled}, "fixture")
        for earlier, later in inputs.ADJACENT:
            with self.assertRaisesRegex(ValueError, "shared checkpoint"):
                inputs.align({**logs, earlier: base}, "fixture")
        del logs["gemma12"]
        with self.assertRaisesRegex(ValueError, "missing"):
            inputs.align(logs, "fixture")

    def test_offline_does_not_fetch(self):
        with tempfile.TemporaryDirectory() as path, patch.object(inputs, "urlopen") as request:
            with self.assertRaises(FileNotFoundError):
                inputs.materialize(Path(path), offline=True)
            request.assert_not_called()

    def test_broken_cache_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as path, patch.object(inputs, "urlopen") as request:
            first = next(iter(inputs.MANIFEST["files"]))
            file = Path(path) / first
            file.write_bytes(b"unexpected")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                inputs.materialize(Path(path))
            self.assertEqual(file.read_bytes(), b"unexpected")
            request.assert_not_called()

    def test_download_is_pinned_and_checked(self):
        spec = {"size": len(SAMPLE), "sha256": hashlib.sha256(SAMPLE).hexdigest()}
        with patch.object(inputs, "urlopen", return_value=io.BytesIO(SAMPLE)) as request:
            self.assertEqual(inputs.fetch("example.csv", spec), SAMPLE)
            url = request.call_args.args[0].full_url
            self.assertIn("/" + inputs.MANIFEST["commit"] + "/results/example.csv", url)
        with patch.object(inputs, "urlopen", return_value=io.BytesIO(SAMPLE + b"x")):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                inputs.fetch("example.csv", spec)

    def test_reject_hash_change_of_equal_size(self):
        data = b"ab"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            inputs.check_digest(b"ac", {"size": 2, "sha256": hashlib.sha256(data).hexdigest()}, "x")

    def test_strict_mode_fails_before_downloading(self):
        self.assertFalse(inputs.provenance()["prospective_ready"])
        for action in ("audit", "reproduce"):
            with patch("sys.argv", ["shiftlab", action, "--require-prospective"]), \
                    patch.object(inputs, "urlopen") as request, redirect_stderr(io.StringIO()) as err:
                self.assertEqual(main(), 1)
                self.assertIn("Prospective audit blocked", err.getvalue())
                request.assert_not_called()
