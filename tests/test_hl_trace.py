"""Offline checks for prefix-level research observations."""

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hl import contrast, feedback, runner, trace
from scripts import eval as judge


class ByteModel:
    def reset(self):
        self.prefix = b""

    def predict(self):
        return [1 / 256] * 256

    def update(self, byte):
        self.prefix += bytes([byte])


class WordModel(ByteModel):
    # Three static words with two distinct groups. Extra copy mass can use new spellings.
    ids = {b"Cat": 3, b"cat": 4, b"mat": 5}
    groups = [0, 1, 2, 0, 0, 1]
    models = [(3,)]
    following = None

    def predict(self):
        extra = [(b"cat", 3), (b"Bat", 2), (b"Bat", 1)]
        self.following = ([11], [1, 2, 1], None, [1, 2], extra, None, None, None)
        return super().predict()


class Observe(unittest.TestCase):
    def test_three_faults_indistinguishable_from_byte_losses(self):
        """A causal toy channel. All three faults give exactly the same public predictions."""

        class Channel(ByteModel):
            ids = {b"Cat": 0, b"Dog": 1, b"Cot": 2, b"Dot": 3}
            groups = [0] * 4
            models = [(0,)]
            following = None

            def __init__(self, weights):
                self.weights = weights

            def predict(self):
                self.following = None
                if self.prefix != b"Cat Dog ":
                    return super().predict()
                starts = [0] * 256
                for token, i in self.ids.items():
                    starts[token[0]] += self.weights[i]
                self.following = starts, self.weights, None, [1], []
                return [(n + 1 / 16) / 32 for n in starts]

        # Cat and Dog are repeats. Cot and Dot are new. All faulty channels give C 6/16.
        story = b"Cat Dog Cat"
        base = Channel([4, 4, 4, 4])
        reference = trace.observe(base, story, True)
        failures = [Channel(w) for w in ([0, 4, 6, 6], [2, 2, 4, 8], [2, 6, 4, 4])]
        old = feedback.score(failures[0], [story])
        self.assertGreater(old["bits"], reference["bits"])
        for model in failures:
            self.assertEqual(feedback.score(model, [story]), old)

        def diagnosis(model):
            row = trace.observe(model, story, True)
            return contrast.summarize([(reference, row)])["repeat"]["channel"]

        lost, mass, within = map(diagnosis, failures)
        self.assertEqual((lost["lost"], lost["common"]), (1, 0))
        self.assertEqual((mass["group_bits"], mass["within_bits"]), (-1, 0))
        self.assertEqual((within["group_bits"], within["within_bits"], within["rank_worse"]), (0, -1, 1))
        clean = diagnosis(base)
        self.assertEqual((clean["lost"], clean["group_bits"], clean["within_bits"]), (0, 0, 0))

    def test_arbitrary_byte_model_non_ascii_and_causal_boundaries(self):
        story = "A.é a!".encode()
        result = trace.observe(ByteModel(), story)
        self.assertEqual(result["bits"], len(story) * 8)
        self.assertEqual([(e["offset"], e["repeat"]) for e in result["words"]], [(0, False), (5, True)])
        self.assertEqual(result["words"][0], trace.observe(ByteModel(), b"A?")["words"][0])
        with self.assertRaisesRegex(ValueError, "word channel"):
            trace.observe(ByteModel(), story, words=True)

    def test_case_variants_and_dynamic_duplicates_count_once(self):
        a, b, c, d, e = trace.observe(WordModel(), b"Cat cat Bat mat absent", words=True)["words"]
        self.assertFalse(a["repeat"])
        self.assertAlmostEqual(a["channel"]["group"], 1)
        self.assertEqual((b["repeat"], b["channel"]["rank"]), (True, 1))
        self.assertAlmostEqual(b["channel"]["prob"], 5 / 11)
        self.assertAlmostEqual(b["channel"]["group"], 6 / 11)
        self.assertEqual(c["channel"]["rank"], 2)
        self.assertAlmostEqual(c["channel"]["prob"], 3 / 11)
        self.assertEqual(d["channel"]["rank"], 3)
        self.assertAlmostEqual(d["channel"]["group"], 2 / 11)
        self.assertEqual(e["channel"]["prob"], 0)
        self.assertIsNone(e["channel"]["rank"])
        self.assertEqual(e["first_bits"] + e["rest_bits"], 48)

    def test_missing_boundary_and_missing_target_are_distinct(self):
        model = WordModel()
        model.predict = ByteModel.predict.__get__(model)
        model.following = None
        self.assertIsNone(trace.observe(model, b"absent", words=True)["words"][0]["channel"])

    def test_wrong_or_negative_mass_rejected(self):
        for weights in ([0, 0, 0], [-1, 4, 1], [math.nan, 2, 1]):
            with self.subTest(weights=weights), patch.object(WordModel, "predict", ByteModel.predict):
                m = WordModel()
                m.following = ([5], weights, None, [1, 2], [], None, None, None)
                with self.assertRaisesRegex(ValueError, "mass"):
                    trace.observe(m, b"cat", words=True)


class Export(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "dev"
        self.out = self.folder.parent / "rows.jsonl"
        self.base = runner.run(self.folder, "dev", 7, True, "replay decisions")

    def test_checked_replay_does_not_change_artifact_or_read_validation(self):
        with patch.object(judge, "_read_split", side_effect=AssertionError):
            model = runner.model_class().load(self.folder / "model.bin")
            stats = trace.export(self.folder, self.out, words=trace.has_word_channel(model))
            self.assertEqual(stats["stories"], self.base["eval_stories"])
            self.assertEqual(stats["bpb"], self.base["bpb"])
            self.assertEqual(runner.replay(self.folder)["max_abs_bits"], 0)
        lines = self.out.read_text().splitlines()
        self.assertEqual(json.loads(lines[0])["stage"], "dev")
        self.assertEqual(json.loads(lines[0])["observer_sha256"], runner.fingerprint(Path(trace.__file__)))
        self.assertNotIn("found a", self.out.read_text())
        with self.assertRaises(FileExistsError):
            trace.export(self.folder, self.out)
        self.assertEqual(self.out.read_text().splitlines(), lines)

    def test_single_story_and_unsupported_intervention(self):
        single = trace.export(self.folder, self.out, story=1)
        self.assertEqual(single["stories"], 1)
        self.assertEqual(single["bits"], self.base["rows"][1]["bits"])
        for kwargs in ({"story": -1}, {"story": 2}, {"disable": "typo"}):
            other = self.folder.parent / "bad"
            with self.assertRaises(ValueError):
                trace.export(self.folder, other, **kwargs)
            self.assertFalse(other.exists())
        with self.assertRaisesRegex(ValueError, "spectral"):
            trace.disable_components(ByteModel(), "em")

    def test_no_partial_trace_on_drift(self):
        with patch.object(trace, "observe", return_value={"bits": 1e5}):
            with self.assertRaisesRegex(ValueError, "drift"):
                trace.export(self.folder, self.out)
        self.assertFalse(self.out.exists())
        (self.folder / "model.bin").write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "artifact changed"):
            trace.export(self.folder, self.out)
