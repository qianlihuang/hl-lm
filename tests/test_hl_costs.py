"""Trade-off reports use the train folds and synthetic models only."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hl import __main__ as cli
from hl import costs, runner
from scripts import eval as judge


def command(*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), patch.object(sys, "argv", ["hl", *map(str, args)]):
        cli.main()
    return json.loads(out.getvalue())


class Delivery(unittest.TestCase):
    def test_bigger_but_better(self):
        x = costs.delivery(100, 0.5, [0.25, 0.75], 8)
        self.assertEqual(x["extra_bytes"], 8)
        self.assertEqual(x["break_even_bytes"], 128)
        self.assertEqual(x["candidate_saves"], "above")
        self.assertEqual(x["net_saved_bytes"], -1.75)
        self.assertEqual(x["net_saved_ci95"], [-4.875, 1.375])

    def test_smaller_but_worse(self):
        x = costs.delivery(160, -0.5, [-0.6, -0.4], -8)
        self.assertEqual(x["break_even_bytes"], 128)
        self.assertEqual(x["candidate_saves"], "below")
        self.assertEqual(x["net_saved_bytes"], -2)

    def test_parallel_lines_and_dominance(self):
        for gain, extra, label in [
            (0, 0, "tie"),
            (0, -1, "always"),
            (0, 1, "never"),
            (1, 0, "always"),
            (1, -1, "always"),
            (-1, 0, "never"),
            (-1, 1, "never"),
        ]:
            x = costs.delivery(100, gain, [gain, gain], extra)
            self.assertIsNone(x["break_even_bytes"])
            self.assertEqual(x["candidate_saves"], label)


class Costs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.run_dir = cls.root / "run"
        cls.measurement = cls.root / "time.json"
        with patch.object(judge, "_read_split", side_effect=AssertionError):
            cls.result = runner.run(cls.run_dir, "cal", 3, True, "Self comparison is a tie")
            cls.sample = command(
                "measure", cls.run_dir, cls.measurement, "--start", 1, "--stories", 2, "--repeats", 2
            )

    def test_offline_existing_runs_need_no_model_or_new_artifact(self):
        with patch.object(runner, "checked", side_effect=AssertionError):
            out = command("costs", self.run_dir, self.run_dir)
        self.assertEqual(out["text_bytes"], self.result["bytes"])
        self.assertEqual(out["artifact"]["candidate_saves"], "tie")
        self.assertEqual(out["artifact"]["net_saved_ci95"], [0.0, 0.0])
        self.assertNotIn("artifact_plus_source", out)
        self.assertNotIn("warm", out["base"])
        self.assertGreater(out["base"]["load_score_seconds"], 0)

    def test_measure_and_compare(self):
        self.assertEqual(runner.read(self.measurement), self.sample)
        self.assertEqual(self.sample["bytes"], sum(r["bytes"] for r in self.result["rows"][1:3]))
        self.assertEqual(len(self.sample["seconds"]), 2)
        with patch.object(runner, "checked", side_effect=AssertionError):
            out = command(
                "costs",
                self.run_dir,
                self.run_dir,
                "--bytes",
                10**8,
                "--measurements",
                self.measurement,
                self.measurement,
            )
        self.assertEqual(out["artifact_plus_source"]["candidate_saves"], "tie")
        self.assertEqual(out["base"]["code_bytes"], judge.code_size_bytes(runner.ROOT / "hl_lm"))
        self.assertEqual(out["warm_extra_seconds"], 0)
        warm = out["base"]["warm"]
        self.assertAlmostEqual(
            warm["bytes_per_sec"], 2 * self.sample["bytes"] / sum(self.sample["seconds"])
        )
        self.assertEqual(out["text_bytes"], 10**8)

    def test_timing_must_match_run_and_sample(self):
        bad = self.root / "bad.json"
        for fields in (
            {"run_sha256": "other"},
            {"bytes": 1},
            {"seconds": [0, 0]},
            {"seconds": [float("nan"), 1]},
            {"seconds": [1]},
            {"code_bytes": True},
            {"load_seconds": -1},
            {"start": -1},
            {"stories": 0},
            {"protocol": "old"},
        ):
            bad.write_text(json.dumps({**self.sample, **fields}))
            with self.assertRaises(ValueError, msg=fields):
                costs.compare(self.run_dir, self.run_dir, 256, (self.measurement, bad))
        second = self.root / "other.json"
        costs.measure(self.run_dir, second, 0, 2, 2)
        with self.assertRaisesRegex(ValueError, "sample"):
            costs.compare(self.run_dir, self.run_dir, 256, (self.measurement, second))

    def test_bad_range_never_scores(self):
        with patch.object(runner, "model_class", side_effect=AssertionError):
            for args in [(-1, 1, 1), (1, 0, 1), (0, 100, 1), (1, 1, 0)]:
                with self.assertRaises(ValueError):
                    costs.measure(self.run_dir, self.root / "unused", *args)
        with self.assertRaises(ValueError):
            costs.compare(self.run_dir, self.run_dir, 0, None)

    def test_reject_invalid_replay_and_preserve_reports(self):
        dest = self.root / "invalid.json"
        with (
            patch.object(judge, "evaluate_stories", return_value=(999.0, 10)),
            self.assertRaisesRegex(ValueError, "replay"),
        ):
            costs.measure(self.run_dir, dest, 0, None, 1)
        self.assertFalse(dest.exists())
        with self.assertRaises(FileExistsError):
            costs.measure(self.run_dir, self.measurement, 0, 1, 1)
        self.assertEqual(self.sample, runner.read(self.measurement))

    def test_same_run_cannot_have_different_source_sizes(self):
        other = self.root / "other-size.json"
        runner.write(other, {**self.sample, "code_bytes": self.sample["code_bytes"] + 10})
        with self.assertRaisesRegex(ValueError, "source"):
            costs.compare(self.run_dir, self.run_dir, 100, (self.measurement, other))

    def test_warmup_not_in_mean(self):
        output = self.root / "single.json"
        rows = self.result["rows"][:1]
        with patch.object(judge, "evaluate_stories", wraps=judge.evaluate_stories) as score:
            timed = costs.measure(self.run_dir, output, 0, 1, 2)
        self.assertEqual(timed["bytes"], rows[0]["bytes"])
        self.assertEqual(score.call_count, 3)
        self.assertEqual(len(timed["seconds"]), 2)
