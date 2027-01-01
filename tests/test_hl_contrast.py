"""Known errors can produce the same target loss and require different fixes."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hl import contrast, runner, trace


def event(prob=0.25, group=0.5, rank=2, first=2.0, top=65):
    return {
        "offset": 0,
        "length": 2,
        "repeat": False,
        "first_bits": first,
        "rest_bits": 1.0,
        "hit": top == 65,
        "top": top,
        "channel": {"prob": prob, "group": group, "rank": rank},
    }


def row(e, bits=None):
    return {"bytes": 3, "id": "a" * 64, "bits": e["first_bits"] + 2 if bits is None else bits, "words": [e]}


def explain(base, cand):
    return contrast.summarize([(row(base), row(cand))], start=4)


class Attribution(unittest.TestCase):
    def test_same_loss_different_explanation_and_null_control(self):
        ref = event()
        # Both have p(target)=1/8 and identical next-byte predictions.
        mass = event(0.125, 0.25, 2, 3, 66)
        rank = event(0.125, 0.50, 4, 3, 66)
        a = explain(ref, mass)
        b = explain(ref, rank)
        self.assertEqual(a["saved_bits"], b["saved_bits"])
        self.assertEqual(a["saved_bits"], -1.0)
        x, y = a["new"]["channel"], b["new"]["channel"]
        self.assertEqual((x["group_bits"], x["within_bits"], x["rank_worse"]), (-1, 0, 0))
        self.assertEqual((y["group_bits"], y["within_bits"], y["rank_worse"]), (0, -1, 1))
        self.assertEqual(a["examples"]["disagreement"]["story"], 4)
        same = explain(ref, ref)
        self.assertEqual(same["examples"], {})
        self.assertEqual(same["new"]["channel"]["word_bits"], 0)

    def test_lost_coverage_not_in_log_ratio(self):
        base = event()
        for replacement, status in [(None, "inactive"), (event(0, 0.5, None)["channel"], "absent")]:
            other = event()
            other["channel"] = replacement
            stats = explain(base, other)["new"]["channel"]
            self.assertEqual(stats["candidate_" + status], 1)
            self.assertEqual(stats["lost"], 1)
            self.assertEqual(stats["common"], 0)
            self.assertEqual(stats["group_bits"], 0)
            self.assertEqual(explain(other, base)["new"]["channel"]["gained"], 1)

    def test_opposite_signs_and_bytes_separate(self):
        base, better = event(), event(0.25, 0.25, 1, 1.5)
        for x in base, better:
            x["repeat"] = True
        out = explain(base, better)
        channel = out["repeat"]["channel"]
        self.assertEqual(channel["group_bits"], -1)
        self.assertEqual(channel["within_bits"], 1)
        self.assertEqual(channel["word_bits"], 0)
        self.assertEqual(out["saved_bits"], 0.5)
        self.assertIn("opposed", out["examples"])
        self.assertNotIn("disagreement", out["examples"])

    def test_match_a_regression_to_a_nearby_win_in_the_same_group(self):
        def story(costs):
            words = [dict(event(first=c), offset=3 * i, repeat=i == 2) for i, c in enumerate(costs)]
            return {"id": "b" * 64, "bytes": 13, "bits": sum(costs) + 4, "words": words}

        base = story([3, 3, 3, 3])
        result = contrast.summarize([(base, story([1, 2, 1, 5]))])
        self.assertEqual(result["examples"]["first_regressed"]["offset"], 9)
        self.assertEqual(result["examples"]["nearby_win"]["offset"], 3)
        no_match = contrast.summarize([(base, story([3, 3, 1, 5]))])
        self.assertNotIn("nearby_win", no_match["examples"])

    def test_joint_interaction_and_matching_stories(self):
        rows = tuple(row(event(), bits) for bits in [12, 7, 8, 9])
        result = contrast.summarize([rows])
        self.assertEqual(result["saved_bits"], 5)
        self.assertEqual(result["interaction_bits"], -2)
        for key, value in (("id", "z" * 64), ("bytes", 4), ("words", [])):
            bad = dict(rows[-1], **{key: value})
            with self.assertRaises(ValueError):
                contrast.summarize([(*rows[:-1], bad)])

    def test_reject_misaligned_or_impossible_observations(self):
        for key, value in (("repeat", True), ("offset", 1), ("length", 1), ("first_bits", float("nan"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                explain(event(), dict(event(), **{key: value}))
        for obs in (event(0.8, 0.2), event(0, 0.1, 1), event(-1, 0.5, 2)):
            with self.assertRaises(ValueError):
                explain(event(), obs)

    def test_types_duplicates_and_impossible_top_bytes(self):
        for key in ("top", "first_bits", "length", "offset"):
            bad = row(dict(event(), **{key: True}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                contrast.summarize([(bad, bad)])
        rows = (row(event()), row(event()))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            contrast.summarize([rows, rows])
        for other in (dict(event(), hit=False), dict(event(), top=66)):
            with self.assertRaisesRegex(ValueError, "hit"):
                explain(event(), other)


class CompareFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b = (Path(tmp.name) / name for name in ("a", "b"))
        self.folder = Path(tmp.name) / "dev"
        runner.run(self.folder, "dev", 7, True, "known control")

    def edited(self, name, **change):
        path = self.a.parent / name
        header, rows = self.a.read_bytes().split(b"\n", 1)
        header = json.dumps(dict(json.loads(header), **change)).encode()
        data = header + b"\n" + rows.rsplit(b"\n", 2)[0] + b"\n"
        path.write_bytes(data + json.dumps({"sha256": hashlib.sha256(data).hexdigest()}).encode() + b"\n")
        return path

    def test_bound_ablation_arms_and_order(self):
        trace.export(self.folder, self.a)
        off, svd, em = [self.edited(k, disable=k) for k in ("both", "em", "svd")]
        foreign = self.edited("foreign", candidate_id="f" * 64)
        out = contrast.compare(off, self.a, (svd, em))
        self.assertEqual(out["interaction_bits"], 0)
        self.assertEqual([x[1] for x in out["sources"]], ["both", None, "em", "svd"])
        for args in [
            (self.a, off, (svd, em)),
            (off, foreign, (em, svd)),
            (off, self.a, (svd, svd)),
            (off, self.a, (svd,)),
        ]:
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "factorial"):
                contrast.compare(*args)

    def test_invalid_metadata_even_with_valid_checksum(self):
        trace.export(self.folder, self.a, story=0)
        for key, value in [
            ("candidate_id", None),
            ("environment", ""),
            ("story", -1),
            ("count", True),
            ("disable", "unknown"),
            ("words", 0),
        ]:
            altered = self.edited(key, **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                contrast.compare(altered, altered)

    def test_json_only_and_metadata_guards(self):
        trace.export(self.folder, self.a)
        with patch.object(runner, "model_class", side_effect=AssertionError):
            out = contrast.compare(self.a, self.a)
        self.assertEqual(out["gain_bpb"], 0)
        self.assertEqual(out["stories"], 2)
        self.assertEqual(out["eval_sha256"], runner.read_result(self.folder)["eval_sha256"])
        with self.assertRaisesRegex(ValueError, "mismatch: observer"):
            contrast.compare(self.a, self.edited("observer", observer_sha256="a" * 64))
        with self.assertRaisesRegex(ValueError, "mismatch: words"):
            contrast.compare(self.a, self.edited("words", words=True))
        trace.export(self.folder, self.b, story=1)
        with self.assertRaisesRegex(ValueError, "mismatch: story"):
            contrast.compare(self.a, self.b)

    def test_cross_fold_edits_truncation_and_trailing_rows(self):
        trace.export(self.folder, self.a, story=0)
        data = self.a.read_text().splitlines(keepends=True)
        row_edit = json.loads(data[1])
        row_edit["bits"] += 1
        for edit in [data[:-1], data + [data[1]], [data[0], json.dumps(row_edit) + "\n", data[2]]]:
            self.b.write_text("".join(edit))
            with self.assertRaises(ValueError):
                contrast.compare(self.a, self.b)
        other = self.folder.parent / "cal"
        runner.run(other, "cal", 7, True, "calibration")
        self.b.unlink()
        trace.export(other, self.b, story=0)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            contrast.compare(self.a, self.b)
