"""Exercise the research guide against the installed champion, offline."""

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
from hl import runner
from scripts import eval as judge


class Guide(unittest.TestCase):
    def test_offline_replay_recipe(self):
        guide = (runner.ROOT / "hl/README.md").read_text(encoding="utf-8")
        example = guide.split("<!-- smoke -->")[1]
        commands = [shlex.split(s)[3:] for s in example.splitlines() if s.startswith("python3 -m hl ")]
        self.assertEqual([args[0] for args in commands], ["run", "trace", "contrast"])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(judge, "_read_split", side_effect=AssertionError),
        ):
            for args in commands:
                args = [a.replace("artifacts/", tmp + "/") for a in args]
                output = io.StringIO()
                with patch.object(sys, "argv", ["hl", *args]), contextlib.redirect_stdout(output):
                    cli.main()
                out = json.loads(output.getvalue())
        self.assertEqual(out["gain_bpb"], 0.0)
        self.assertEqual(out["ties"], out["stories"])

    def test_name_boundary_example(self):
        guide = (runner.ROOT / "hl/README.md").read_text(encoding="utf-8")
        line = next(line for line in guide.splitlines() if line.startswith("python3 -m hl probe "))
        _, _, _, command, _, *args = shlex.split(line)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(judge, "_read_split", side_effect=AssertionError),
        ):
            folder = Path(tmp) / "dev"
            runner.run(folder, "dev", 7, True, "check a name boundary")
            # Private fields are a version-specific extension to the public byte probe.
            model = runner.model_class().load(folder / "model.bin")
            supported = hasattr(model, "last_lower") and hasattr(model, "prefix")
            if not supported:
                args = args[: args.index("--state")]
            output = io.StringIO()
            with (
                patch.object(sys, "argv", ["hl", command, str(folder), *args]),
                contextlib.redirect_stdout(output),
            ):
                cli.main()
            out = json.loads(output.getvalue())
            self.assertEqual(set(out["bits"]), {". She", ". He"})
            expected = {"last_lower": "named", "prefix": "Lily"} if supported else {}
            self.assertEqual(out["state"], expected)
