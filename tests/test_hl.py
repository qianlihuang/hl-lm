"""Offline regression tests for the research environment. Never load canonical data."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hl import feedback, splits
from hl.runner import confirm, freeze, refit, replay, run
from scripts import eval as judge


class SplitTests(unittest.TestCase):
    def test_assignment_matches_record_8(self):
        ids = [str(i).encode() for i in range(25000)]
        s = splits.partition(ids, 8122026)
        self.assertEqual(
            [len(s[k]) for k in ("inner", "cal", "fit", "dev", "confirm")],
            [20000, 2500, 22500, 1250, 1250],
        )
        self.assertEqual(s["fit"], s["inner"] + s["cal"])
        self.assertEqual(len(set(s["fit"] + s["dev"] + s["confirm"])), 25000)
        self.assertEqual(s, splits.partition(ids, 8122026))
        self.assertNotEqual(s["dev"], splits.partition(ids, 1)["dev"])

    def test_duplicate_and_small(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            splits.partition(splits.TOY + [b" " + splits.TOY[0] + b"\r\n"], 7)
        with self.assertRaises(ValueError):
            splits.partition([b"a", b"b"], 7)

    def test_full_fit_cannot_calibrate(self):
        s = splits.partition(splits.TOY, 7)
        with self.assertRaisesRegex(ValueError, "overlap"):
            splits.check_disjoint(s["fit"], s["cal"])
        splits.check_disjoint(s["inner"], s["cal"])

    def test_reject_wrong_train_file(self):
        with tempfile.TemporaryDirectory() as d, patch.object(judge, "ROOT", Path(d)):
            (Path(d) / "data").mkdir()
            (Path(d) / "data/train.txt").write_bytes(b"not the expected input")
            with self.assertRaisesRegex(ValueError, "canonical"):
                splits.load(7, False)


class Uniform:
    def reset(self):
        self.n = 0

    def predict(self):
        return [1 / 256] * 256

    def update(self, b):
        self.n += 1


class FeedbackTests(unittest.TestCase):
    def test_byte_weighted_not_story_weighted(self):
        a = feedback.score(Uniform(), [b"a", b"bc d!"])
        self.assertEqual((a["bytes"], a["bits"], a["bpb"]), (6, 48.0, 8.0))
        b = copy.deepcopy(a)
        b["rows"][0]["bits"] -= 4
        b["rows"][1]["bits"] += 1
        b["slices"]["word_start"]["bits"] -= 3
        b["bits"] -= 3
        b["bpb"] = 7.5
        out = feedback.compare(a, b, draws=100)
        self.assertEqual(out["gain_bpb"], 0.5)
        self.assertEqual(out["saved_bits"], 3)
        self.assertEqual((out["wins"], out["losses"]), (1, 1))
        self.assertEqual(out["worst"][0]["story"], 1)
        self.assertEqual(out, feedback.compare(a, b, draws=100))

    def test_reordered_equal_length_stories(self):
        a = feedback.score(Uniform(), [b"ab", b"cd"])
        b = feedback.score(Uniform(), [b"cd", b"ab"])
        with self.assertRaisesRegex(ValueError, "aligned"):
            feedback.compare(a, b)

    def test_zero_target_rejected(self):
        model = Uniform()
        model.predict = lambda: [1.0] + [0.0] * 255
        with self.assertRaises(ValueError):
            feedback.score(model, [b"c"])

    def test_same_support_as_official(self):
        docs = [b"Hello, Lily!", b" A:-) ", "café".encode()]
        a = feedback.score(Uniform(), docs)
        self.assertEqual((a["bits"], a["bytes"]), judge.evaluate_stories(Uniform(), docs))
        self.assertEqual(sum(x["bytes"] for x in a["slices"].values()), a["bytes"])

    def test_bool_bits_rejected(self):
        a = feedback.score(Uniform(), [b"a"])
        a["rows"][0]["bits"] = True
        with self.assertRaisesRegex(ValueError, "invalid loss"):
            feedback.validate(a)


class RunTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.cal = self.root / "cal"
        self.dev = self.root / "dev"

    def test_toy_lifecycle_without_validation_or_download(self):
        with patch.object(judge, "_read_split", side_effect=AssertionError):
            a = run(self.cal, "cal", 7, True, "support should improve")
            self.assertEqual(a["stage"], "cal")
            self.assertEqual(replay(self.cal)["bpb"], a["bpb"])
            with self.assertRaises(ValueError):
                freeze(self.cal)
            b = refit(self.cal, self.dev)
            self.assertEqual(b["stage"], "dev")
            with self.assertRaises(ValueError):
                feedback.compare(a, b)
            with self.assertRaises((FileNotFoundError, ValueError)):
                confirm(self.dev)
            freeze(self.dev)
            h = confirm(self.dev)
            self.assertEqual(h["stage"], "confirm")
            self.assertNotIn("rows", h)
            with self.assertRaises(FileExistsError):
                confirm(self.dev)
            with self.assertRaises(FileExistsError):
                run(self.dev, "dev", 7, True, "another idea")

    def test_artifact_and_switches_bound(self):
        with patch.dict("os.environ", {"HL_LM_MIX": "0.4"}):
            result = run(self.dev, "dev", 7, True, "baseline")
        self.assertEqual(result["recipe"]["flags"]["HL_LM_MIX"], "0.4")
        with (
            patch.dict("os.environ", {"HL_LM_MIX": "0.5"}),
            self.assertRaisesRegex(ValueError, "recipe"),
        ):
            replay(self.dev)
        with patch.dict("os.environ", {"HL_LM_MIX": "0.4"}):
            (self.dev / "model.bin").write_bytes(b"wrong model")
            with self.assertRaisesRegex(ValueError, "artifact"):
                replay(self.dev)

    def test_fingerprint_ignores_ds_store(self):
        from hl import runner

        d = self.root / "pkg"
        d.mkdir()
        (d / "mod.py").write_text("x = 1\n", encoding="utf-8")
        before = runner.fingerprint(d)
        (d / ".DS_Store").write_bytes(b"junk")
        self.assertEqual(runner.fingerprint(d), before)
