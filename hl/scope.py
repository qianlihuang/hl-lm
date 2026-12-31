"""Classify a proposed diff for CI, including delete/add pairs from renames."""

import re
import subprocess
import sys

IMMUTABLE = {
    "scripts/prepare_data.py",
    "scripts/eval.py",
    "hl_lm/interface.py",
    "tests/test_rules.py",
    "tests/test_evaluator.py",
}


def classify(changes):
    immutable = IMMUTABLE.intersection(changes)
    if immutable:
        raise ValueError(f"immutable benchmark files: {sorted(immutable)}")
    records = [p for p in changes if p.startswith("records/")]
    if len(records) > 1 or any(
        changes[p] != "A" or not re.fullmatch(r"records/[0-9]{3}_[^/]+\.json", p) for p in records
    ):
        raise ValueError("only one new records/NNN_name.json may be added")
    if records or any(p.startswith("hl_lm/") for p in changes):
        mixed = [p for p in changes if p != "README.md" and not p.startswith(("hl_lm/", "records/"))]
        if mixed:
            raise ValueError(f"keep these changes separate from model PRs: {mixed}")
        return "model"
    if any(p.startswith(("hl/", "tests/test_hl")) for p in changes):
        if any(p.startswith("scripts/") for p in changes):
            raise ValueError("environment PRs cannot change benchmark scripts")
        return "environment"
    return "maintenance"


def check_readme(kind, old, new):
    def rows(text):
        return [line for line in text.splitlines() if re.match(r"^\| \*\*[0-9]+\*\* \|", line)]

    if kind == "environment" and rows(old) != rows(new):
        raise ValueError("environment PRs must keep the record rows unchanged")
    if kind == "model":
        added = [r for r in rows(new) if r not in rows(old)]
        if len(added) != 1 or [r for r in new.splitlines() if r != added[0]] != old.splitlines():
            raise ValueError("model PRs may only add a leaderboard row to README.md")


def diff_scope(base):
    def git(*args):
        return subprocess.check_output(["git", *args]).decode()

    # Compare the base with the merge commit, not the branch tip.
    parts = git("diff", "--name-status", "--no-renames", "-z", base, "HEAD").split("\0")
    changes = {path: status for status, path in zip(parts[::2], parts[1::2])}
    kind = classify(changes)
    if "README.md" in changes:
        check_readme(kind, git("show", f"{base}:README.md"), git("show", "HEAD:README.md"))
    return kind


if __name__ == "__main__":
    try:
        print(f"PR type: {diff_scope(sys.argv[1])}")
    except ValueError as e:
        raise SystemExit(str(e)) from e
