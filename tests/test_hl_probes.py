"""Paired fact changes and meaning-preserving controls on the public byte interface."""

import contextlib
import io
import json
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from hl import __main__ as cli
from hl import cases, probes, runner
from scripts import eval as judge


CASE = {
    "id": "key-1",
    "family": "location",
    "anchor": "The key is in the bag. It is in the ",
    "change": "The key is in the box. It is in the ",
    "control": "In the bag is the key. It is in the ",
    "choices": ["box.", "bag."],
    "answer": 1,
}


def command(*args):
    out = io.StringIO()
    with (
        patch.object(sys, "argv", ["hl", *map(str, args)]),
        contextlib.redirect_stdout(out),
    ):
        try:
            cli.main()
        except SystemExit as exc:
            raise AssertionError(f"CLI rejected {args[0]}") from exc
    return json.loads(out.getvalue())


class CLI(unittest.TestCase):
    def test_regrouping_questions_offline_matches_a_fresh_export(self):
        # Only the question changes. Reverse the choice order to exercise both columns.
        pair = [c for c in probes.story_panel() if c["id"] in ("owner-024", "owner-025")]
        question = runner.ROOT / "hl/memory/ask-jack.json"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, panel, saved, fresh = (root / k for k in ("run", "panel", "saved", "fresh"))
            runner.run(run, "dev", 7, True, "reuse owner questions")
            panel.write_text(json.dumps(pair))
            source = probes.export(run, saved, panel)
            probes.export(run, fresh, question)
            run.rename(root / "unavailable")
            actual = command("compare-probes", saved, saved, "--panel", question, "--case", "ask-jack")
            self.assertEqual(actual.pop("source_panel_sha256"), source["panel_sha256"])
            expected = command("compare-probes", fresh, fresh, "--case", "ask-jack")
            self.assertEqual(actual, expected)
            paths = runner.read(saved)["rows"]
            self.assertEqual(
                actual["example"]["base_cumulative_bits"],
                [paths[1][0][::-1], paths[0][0][::-1], paths[1][2][::-1]],
            )

    def test_offline_guide_replays_a_specific_case(self):
        guide = (runner.ROOT / "hl/README.md").read_text(encoding="utf-8")
        commands = ("python3 -m hl probe-set artifacts/toy ", "python3 -m hl compare-probes artifacts/toy")
        with tempfile.TemporaryDirectory() as tmp:
            runner.run(Path(tmp) / "toy", "dev", 7, True, "follow the guide")
            result = {}
            for line in guide.splitlines():
                if line.startswith(commands):
                    args = [arg.replace("artifacts/", tmp + "/") for arg in shlex.split(line)[3:]]
                    result = command(*args)
            self.assertIn("example", result)
            self.assertEqual(result["example"]["case"]["id"], "handoff-000")
            self.assertEqual(result["example"]["base_bits"], result["example"]["candidate_bits"])

    def test_retry_one_case_with_matching_panel_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "run"
            runner.run(folder, "dev", 7, True, "inspect one transfer")
            first, second = root / "first", root / "second"
            command("probe-set", folder, first, "--case", "handoff-000")
            summary = command("probe-set", folder, second, "--case", "handoff-001")
            self.assertEqual(list(summary["families"]), ["handoff"])
            self.assertEqual(summary["families"]["handoff"]["n"], 1)
            self.assertEqual(runner.read(second)["panel"][0]["id"], "handoff-001")
            with self.assertRaisesRegex(ValueError, "panel"):
                probes.compare(first, second)
            with self.assertRaisesRegex(ValueError, "unknown case"):
                probes.export(folder, root / "missing", case_id="missing")
            self.assertFalse((root / "missing").exists())

    def test_replay_matches_independent_probes_and_offline_self_comparison(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(judge, "_read_split", side_effect=AssertionError),
        ):
            root = Path(tmp)
            folder, panel, report = root / "run", root / "panel.json", root / "report.json"
            panel.write_text(json.dumps([CASE]))
            run = runner.run(folder, "dev", 5, True, "compare conditional predictions")
            export = command("probe-set", folder, report, "--panel", panel)
            self.assertEqual(export["candidate_id"], run["candidate_id"])
            self.assertEqual(export["families"]["location"]["n"], 1)
            self.assertNotIn("rows", export)
            expected = []
            for prefix in ("anchor", "change", "control"):
                out = cases.probe(folder, CASE[prefix], CASE["choices"], [])
                expected.append([out["bits"]["box."], out["bits"]["bag."]])
            # A saved report must suffice even after the original inputs disappear.
            folder.rename(root / "gone")
            panel.unlink()
            result = command("compare-probes", report, report, "--case", "key-1")
            family = result["families"]["location"]
            self.assertEqual((family["fixed"], family["broken"]), (0, 0))
            self.assertEqual(family["base"], family["candidate"])
            self.assertEqual(result["example"]["case"], CASE)
            self.assertEqual(result["example"]["candidate_bits"], expected)
            self.assertIn("candidate_cumulative_bits", result["example"])
            first = result["example"]["candidate_cumulative_bits"][0]
            self.assertEqual([c[-1] for c in first], expected[0])
            self.assertEqual([len(c) for c in first], [4, 4])


class Contrast(unittest.TestCase):
    def test_anchor_and_change_alone_cannot_detect_an_overreaction(self):
        # The correct options for CASE are bag / box / bag.
        stable = [[4, 1], [5, 2], [3, 1]]
        tracking = [[4, 1], [2, 6], [3, 1]]
        reactive = [[4, 1], [2, 6], [1, 3]]
        opposite = [[1, 4], [6, 2], [1, 3]]
        for losses, want in [
            (stable, (0, 0, 0, 0, 0, 1)),
            (tracking, (1, 1, 0, 1, 7, 1)),
            (reactive, (1, 1, 1, 0, 7, 5)),
            (opposite, (1, 0, 0, 0, -7, 1)),
            ([[1, 1]] * 3, (0, 0, 0, 0, 0, 0)),
        ]:
            with self.subTest(losses=losses):
                group = {"key-1": probes.margins(losses, 1)}
                result = probes.describe(group)
                self.assertEqual(
                    tuple(result.get(k) for k in (
                        "flips", "pair_correct", "control_flips", "all_correct",
                        "mean_shift_bits", "mean_abs_control_bits",
                    )),
                    want,
                )
                self.assertEqual(result["ties"], 3 if losses[0] == [1, 1] else 0)

    def test_continuous_evidence_cancels_fixed_spelling_bias_before_a_flip(self):
        # A persistent 20-bit preference for the second choice defeats the top-1 change.
        plain = [[4, 1], [2, 6], [3, 1]]
        biased = [[24, 1], [22, 6], [23, 1]]
        report = probes.describe({"key-1": probes.margins(plain, 1), "key-2": probes.margins(biased, 1)})
        self.assertEqual(report.get("mean_shift_bits"), 7)
        self.assertEqual(report["all_correct"], 1)
        self.assertEqual(report["weakest_case"], "key-2")
        self.assertEqual(report["correct"], {"anchor": 2, "change": 1, "control": 2})

    def test_equal_totals_can_hide_a_fix_and_a_regression(self):
        a = {"x": (2, -1, 2), "y": (4, 3, 2)}
        b = {"x": (1, 1, 1), "y": (2, 2, 0)}
        result = probes.transitions(a, b)
        self.assertEqual(result, {"fixed": 1, "broken": 1, "example_fixed": "x", "example_broken": "y"})

    def test_find_the_apparent_success_that_fails_the_control(self):
        # Equal and opposite shifts can look like no response in the mean.
        result = probes.describe({"wrong": (-9, -1, 1), "fragile": (4, 6, -1)})
        self.assertEqual(result["mean_shift_bits"], 0)
        self.assertEqual(result.get("mean_abs_shift_bits"), 10)
        self.assertEqual(result["weakest_case"], "wrong")
        self.assertEqual(result.get("example_failed_control"), "fragile")
        self.assertEqual(result["pair_correct"] - result["all_correct"], 1)


class StoryPanel(unittest.TestCase):
    def test_shared_prefix_must_keep_its_label_even_when_choices_are_reordered(self):
        swapped = dict(CASE, id="key-2", choices=["bag.", "box."], answer=0)
        probes.validate_panel([CASE, swapped])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            probes.validate_panel([CASE, dict(swapped, answer=1)])

    def test_families_are_balanced_and_preserve_the_right_fact(self):
        panel = probes.story_panel()
        self.assertEqual(panel, probes.story_panel())
        self.assertEqual(len(panel), 224)
        self.assertEqual(len({c["id"] for c in panel}), 224)
        for family, count in (("mention", 32), ("owner", 64), ("handoff", 128)):
            group = [c for c in panel if c["family"] == family]
            self.assertEqual(len(group), count)
            self.assertEqual(sum(c["answer"] for c in group), count // 2)
            for case in group:
                for field in ("anchor", "change", "control"):
                    prompt = case[field]
                    if field != "change" or family != "mention":
                        self.assertCountEqual(prompt.split(), case["anchor"].split())
                    # Reconstruct the holder independently from each sentence.
                    facts, question = prompt.rsplit("Now ", 1)
                    state = {}
                    for statement in facts.strip(". ").split(". "):
                        terms = statement.split()
                        if terms[1] == "had":
                            state[terms[0]] = terms[3]
                        if terms[1] == "gave":
                            state[terms[-1]] = state.pop(terms[0])
                    who = question.split()[0]
                    self.assertEqual(question, who + " was holding the ")
                    target = case["answer"] if field != "change" else 1 - case["answer"]
                    self.assertEqual(case["choices"][target], state[who] + " ball.")

    def test_handoff_case_reproduces_the_prior_edit(self):
        example = next(c for c in probes.story_panel() if c["id"] == "handoff-000")
        start = "Tom had a red ball. Ben had a blue ball. "
        end = "Now Sam was holding the "
        for key, events in (
            ("anchor", "Tom gave the ball to Sam. Ben gave the ball to Jack. "),
            ("change", "Tom gave the ball to Jack. Ben gave the ball to Sam. "),
            ("control", "Ben gave the ball to Jack. Tom gave the ball to Sam. "),
        ):
            self.assertEqual(example[key], start + events + end)
        self.assertEqual(example["choices"], ["red ball.", "blue ball."])
        self.assertEqual(example["answer"], 0)


class Integrity(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        root = Path(workspace.name)
        self.folder, self.panel, self.report = root / "run", root / "panel", root / "out"
        self.panel.write_text(json.dumps([CASE]))
        runner.run(self.folder, "cal", 42, True, "check synthetic edits")

    def test_regrouping_cannot_relabel_or_invent_a_prompt_or_choice(self):
        probes.export(self.folder, self.report, self.panel)
        for edit in (dict(answer=0), dict(anchor="Another question"), dict(choices=["box.", "hat."])):
            with self.subTest(edit=edit):
                self.panel.write_text(json.dumps([dict(CASE, **edit)]))
                with self.assertRaises(ValueError):
                    probes.compare(self.report, self.report, panel=self.panel)

    def test_regrouping_rejects_conflicting_repeated_scores(self):
        other = self.report.with_name("other")
        reverse = dict(CASE, id="reverse", choices=["bag.", "box."], answer=0)
        self.panel.write_text(json.dumps([CASE, reverse]))
        probes.export(self.folder, self.report, self.panel)
        self.panel.write_text(json.dumps([CASE]))
        probes.compare(self.report, self.report, panel=self.panel)
        changed = runner.read(self.report)
        changed["rows"][1][0][1][-1] += 1
        self.resign(other, changed)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            probes.compare(self.report, other, panel=self.panel)

    def test_regrouping_checks_rows_outside_the_requested_subset(self):
        other = self.report.with_name("other")
        self.panel.write_text(json.dumps([CASE, dict(CASE, id="more", anchor="In a bag. ")]))
        probes.export(self.folder, self.report, self.panel)
        damaged = runner.read(self.report)
        damaged["rows"][1][0][0].pop()
        self.resign(other, damaged)
        self.panel.write_text(json.dumps([CASE]))
        with self.assertRaisesRegex(ValueError, "length"):
            probes.compare(self.report, other, panel=self.panel)

    def test_invalid_panel_leaves_no_report(self):
        for bad in [
            [], {}, [CASE, CASE], [dict(CASE, id=" ")], [dict(CASE, answer=True)],
            [dict(CASE, answer=2)], [dict(CASE, anchor=CASE["control"])],
            [dict(CASE, change="")], [dict(CASE, choices=["a", "able"])],
            [dict(CASE, choices=["yes", ""])], [dict(CASE, choices="AB")],
            [dict(CASE, choices=["a", "b", "c"])], [dict(CASE, typo="missing")],
        ]:
            with self.subTest(bad=bad):
                self.panel.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    probes.export(self.folder, self.report, self.panel)
                self.assertFalse(self.report.exists())

    def test_a_model_file_replaced_during_scoring_cannot_be_published(self):
        # Replace real files after the first complete observation. No fake score or load.
        observe = probes.observe

        def replace_after_read(model, case):
            scores = observe(model, case)
            (self.folder / "model.bin").rename(self.folder / "saved")
            (self.folder / "model.bin").write_bytes(b"other run")
            return scores

        with patch.object(probes, "observe", replace_after_read):
            with self.assertRaisesRegex(ValueError, "changed"):
                probes.export(self.folder, self.report, self.panel)
        self.assertFalse(self.report.exists())

    def test_comparison_rejects_stale_and_mismatched_evidence(self):
        probes.export(self.folder, self.report, self.panel)
        with self.assertRaisesRegex(ValueError, "unknown case"):
            probes.compare(self.report, self.report, "absent")
        other = self.report.with_name("other")
        original = runner.read(self.report)
        original["rows"][0][0][0] = [0, 1, 2, 3]
        runner.write(other, original)
        with self.assertRaisesRegex(ValueError, "checksum"):
            probes.compare(self.report, other)
        for key in ("fit_sha256", "eval_sha256", "observer_sha256", "environment", "stage"):
            with self.subTest(key=key):
                altered = runner.read(self.report)
                altered["meta"][key] = "dev" if key == "stage" else "1" * 64
                self.resign(other, altered)
                with self.assertRaisesRegex(ValueError, key):
                    probes.compare(self.report, other)
        other.unlink()
        self.panel.write_text(json.dumps([dict(CASE, answer=0)]))
        probes.export(self.folder, other, self.panel)
        with self.assertRaisesRegex(ValueError, "panel"):
            probes.compare(self.report, other)

    def resign(self, path, report):
        del report["sha256"]
        report["sha256"] = runner.digest(report)
        path.write_text(json.dumps(report))

    def test_incomplete_or_invalid_losses_and_changed_artifacts_fail(self):
        probes.export(self.folder, self.report, self.panel)
        saved = self.report.read_bytes()
        with self.assertRaises(FileExistsError):
            probes.export(self.folder, self.report, self.panel)
        self.assertEqual(self.report.read_bytes(), saved)
        other = self.report.with_name("other")
        valid = [1, 1, 2, 3]
        for losses in (
            [], [[valid, valid]] * 2, [[valid]] * 3, [[valid, [1]]] * 3,
            [[valid, [False, 1, 2, 3]]] * 3, [[valid, [-1, 0, 1, 2]]] * 3,
            [[valid, [1, 2, 1, 2]]] * 3,
        ):
            with self.subTest(losses=losses):
                broken = runner.read(self.report)
                broken["rows"] = [losses]
                self.resign(other, broken)
                with self.assertRaises(ValueError):
                    probes.compare(self.report, other)
        other.unlink()
        (self.folder / "model.bin").rename(self.folder / "other.bin")
        (self.folder / "model.bin").write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "artifact"):
            probes.export(self.folder, other, self.panel)
        self.assertFalse(other.exists())


class ByteInterface(unittest.TestCase):
    def test_full_utf8_suffix_and_order_sensitive_reset(self):
        class ByteModel:
            def __init__(self):
                self.leak = False
                self.i = 0

            def reset(self):
                if not self.leak:
                    self.i = 0

            def predict(self):
                # Valid probabilities, slowly changing with every byte seen.
                p = 0.25 + self.i / 10000
                return [p] + [(1 - p) / 255] * 255

            def update(self, b):
                self.i += 1

        model = ByteModel()
        case = dict(CASE, choices=["箱。", "袋子。"])
        a = probes.observe(model, case)
        self.assertEqual(len(a), 3)
        self.assertEqual([len(c) for c in a[0]], [6, 9])
        self.assertGreater(a[0][1][-1], a[0][0][-1])
        model.leak = True
        with self.assertRaisesRegex(ValueError, "key-1.*order"):
            probes.observe(model, case)

    def test_suffix_bits_include_punctuation_and_never_consume_a_label(self):
        class Uniform:
            def reset(self):
                self.prefix = bytearray()

            def predict(self):
                prefixes.append(bytes(self.prefix))
                return [1 / 256] * 256

            def update(self, b):
                self.prefix.append(b)

        prefixes = []
        case = dict(CASE, anchor="A", change="B", control="C", choices=["é.", "e."])
        self.assertEqual(probes.observe(Uniform(), case), [[[8, 16, 24], [8, 16]]] * 3)
        self.assertEqual(prefixes[:7], [b"", b"A", b"A\xc3", b"A\xc3\xa9", b"", b"A", b"Ae"])
        self.assertEqual(prefixes.count(b""), 12)
        before = list(prefixes)
        prefixes.clear()
        probes.observe(Uniform(), dict(case, answer=0))
        self.assertEqual(prefixes, before)
