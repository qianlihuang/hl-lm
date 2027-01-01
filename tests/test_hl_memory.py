"""Check the arithmetic of saved evidence offline. These tests do not retrain a model."""

import ast
import re
import unittest

from hl import runner

MEMORY = runner.ROOT / "hl/memory"


class Memory(unittest.TestCase):
    def test_checkable_entries(self):
        parts = (MEMORY / "README.md").read_text(encoding="utf-8").split("\n### ")[1:]
        self.assertTrue(parts)
        for part in parts:
            with self.subTest(lesson=part.splitlines()[0]):
                for label in ("Scope", "Counterexample", "Retry"):
                    self.assertRegex(part, rf"\*\*{label}\*\* \S")
                self.assertRegex(part, r"/commit/[0-9a-f]{40}\)")
                checks = re.findall(r"\x60(test_hl_\w+)\.(\w+)\.(test_\w+)\x60", part)
                self.assertTrue(checks)
                for module, case, method in checks:
                    path = runner.ROOT / "tests" / (module + ".py")
                    tree = ast.parse(path.read_text(encoding="utf-8"))
                    self.assertTrue(
                        any(
                            isinstance(c, ast.ClassDef)
                            and c.name == case
                            and any(isinstance(f, ast.FunctionDef) and f.name == method for f in c.body)
                            for c in tree.body
                        ),
                        f"missing check {module}.{case}.{method}",
                    )

    def test_closed_pr_controls(self):
        data = runner.read(MEMORY / "pr8.json")
        dev = data["dev"]
        additive = dev["r7"] - dev["pr8"] + sum(dev["pr8"] - dev[key] for key in data["branches"])
        observed = dev["r7"] - dev["joint"]
        self.assertGreater(additive, 0.005)
        self.assertLess(observed, 0.005)
        self.assertEqual(round((additive - observed) * data["dev_bytes"]), 377)
        self.assertGreater(data["original"]["r7"] - data["original"]["pr8"], 0)
        self.assertLess(data["renamed"]["r7"] - data["renamed"]["pr8"], 0)
        for key in ("original", "renamed"):
            self.assertLess(data[key]["morph"], data[key]["pr8"])

    def test_spectral_interaction(self):
        data = runner.read(MEMORY / "record9.json")
        arms = data["bits"]
        saved = arms["neither"] - arms["both"]
        singles = sum(arms["neither"] - arms[key] for key in ("svd", "em"))
        self.assertEqual(round(saved - singles), -1958)
        self.assertAlmostEqual(saved / data["bytes"], 0.006655422625)
        self.assertAlmostEqual(
            data["separator_bits"]
            + sum(data[k]["first_bits"] + data[k]["rest_bits"] for k in ("repeat", "new")),
            saved,
        )
        for key in ("repeat", "new"):
            c = data[key]["channel"]
            self.assertAlmostEqual(c["group_bits"] + c["within_bits"], c["word_bits"])
            self.assertEqual(c["common"] + c["base_absent"] + c["base_inactive"], data[key]["words"])
        self.assertLess(data["repeat"]["channel"]["group_bits"], 0)
        self.assertGreater(data["repeat"]["channel"]["within_bits"], 0)
        self.assertGreater(data["new"]["first_bits"], 0)
        self.assertLess(data["repeat"]["first_bits"], 0)
