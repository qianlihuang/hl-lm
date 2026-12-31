import json
import tempfile
import unittest
from pathlib import Path

from hl import cases, runner


class Cases(unittest.TestCase):
    def test_record_8_mixid(self):
        data = json.loads((runner.ROOT / "hl/memory/mixid.json").read_text())
        wrong = cases.winner(data["in_sample"])
        right = cases.winner(data["out_of_fold"])
        self.assertEqual((wrong, right), ("1.0", "0.4"))
        fresh = data["fresh_bpb"]
        self.assertGreater(fresh[wrong], fresh["0.0"])
        self.assertLess(fresh[right], fresh["0.0"])
        self.assertAlmostEqual(fresh[wrong] - fresh[right], 0.0039791844)

    def test_rank_and_reject_non_cal(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            runner.run(a, "cal", 7, True, "a")
            runner.run(b, "dev", 7, True, "b")
            self.assertEqual(cases.select([a])["selected"], str(a))
            with self.assertRaisesRegex(ValueError, "cal"):
                cases.select([a, b])
            with self.assertRaisesRegex(ValueError, "duplicate"):
                cases.select([a, a])
            self.assertEqual(cases.winner({"first": 0.8, "second": 0.8}), "first")

    def test_prefix_probe_resets(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "new"
            runner.run(folder, "dev", 9, True, "focus on gender")
            a = cases.probe(folder, "Ada smiled.", [" She", " He"], [])
            b = cases.probe(folder, "Ada smiled.", [" He", " She"], [])
            self.assertEqual(a, b)
            self.assertTrue(a["bits"][" He"] > 0)
            self.assertLessEqual(runner.replay(folder, 0)["max_abs_bits"], 1e-7)

    def test_gap_can_mask_named_cue(self):
        # A synthetic reproduction of the discarded R8 previous-run assumption.
        class GapObserver:
            def reset(self):
                self.text = b""
                self.prev_word = b""

            def predict(self):
                return [1 / 256] * 256

            def update(self, byte):
                if self.text.endswith(b" ") and chr(byte).isalpha():
                    self.prev_word = b" "
                self.text += bytes([byte])

        out = cases.inspect_prefix(GapObserver(), "He met a girl named Lily", ["."], ["prev_word"])
        self.assertEqual(out["state"]["prev_word"], " ")
        self.assertEqual(out["bits"]["."], 8.0)

    def test_probe_slots_property_and_reset_drift(self):
        class SlottedModel:
            __slots__ = ("_seen", "drifts")

            def __init__(self, drifts=False):
                self._seen = 0
                self.drifts = drifts

            def reset(self):
                if not self.drifts:
                    self._seen = 0

            def predict(self):
                return [1 / 256] * 256

            def update(self, _byte):
                self._seen += 1

            @property
            def seen(self):
                return self._seen

        out = cases.inspect_prefix(SlottedModel(), "abc", ["d", "e"], ["seen"])
        self.assertEqual(out["state"], {"seen": 3})
        with self.assertRaisesRegex(ValueError, "missing state field"):
            cases.inspect_prefix(SlottedModel(), "abc", ["d"], ["unknown"])
        with self.assertRaisesRegex(ValueError, "duplicate continuation"):
            cases.inspect_prefix(SlottedModel(), "abc", ["d", "d"], ["seen"])
        with self.assertRaisesRegex(RuntimeError, "drifted across resets"):
            cases.inspect_prefix(SlottedModel(drifts=True), "abc", ["d", "e"], ["seen"])
