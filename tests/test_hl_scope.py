import unittest

from hl.scope import classify


class ScopeTests(unittest.TestCase):
    def test_record_and_environment_are_separate(self):
        m = {"hl_lm/model.py": "M", "records/009_new.json": "A", "README.md": "M"}
        self.assertEqual(classify(m), "model")
        e = {"hl/splits.py": "M", "tests/test_hl.py": "A", "AGENTS.md": "M"}
        self.assertEqual(classify(e), "environment")
        for bad in (
            dict(m, **e),
            {**e, "records/009_bad.json": "A"},
            {**m, "scripts/tool.py": "A"},
            {**m, ".github/workflows/verify.yml": "M"},
            {**e, "scripts/generate.py": "M"},
        ):
            with self.assertRaises(ValueError):
                classify(bad)

    def test_records_are_append_only(self):
        for status in ("M", "D"):
            with self.assertRaises(ValueError):
                classify({"records/007_story_recurrence.json": status})
        with self.assertRaises(ValueError):
            classify({"records/note.txt": "A"})

    def test_immutable_paths(self):
        for path in (
            "scripts/prepare_data.py",
            "scripts/eval.py",
            "hl_lm/interface.py",
            "tests/test_rules.py",
            "tests/test_evaluator.py",
        ):
            with self.assertRaises(ValueError):
                classify({path: "D"})

    def test_docs(self):
        self.assertEqual(classify({"README.md": "M"}), "maintenance")

    def test_leaderboard(self):
        from hl.scope import check_readme

        before = "intro\n| **7** | entry\n"
        after = before + "| **9** | entry\n"
        check_readme("model", before, after)
        check_readme("environment", before, "new " + before)
        with self.assertRaises(ValueError):
            check_readme("environment", before, after)
        with self.assertRaises(ValueError):
            check_readme("model", before, "new " + after)
