"""Exact suffix scores for a fact edit and a control, with offline comparison."""

import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from scripts import eval as judge

from . import cases, runner
from .eval import digest, fields, label, number, read, require
from .stories import story_panel

CONTEXTS = ("anchor", "change", "control")
FORMAT = "hl-probe-set-v1"
RUN = ("stage", "fit_sha256", "eval_sha256", "environment", "candidate_id")
SHARED = ("stage", "fit_sha256", "eval_sha256", "environment", "observer_sha256", "panel_sha256")


def questions(case):
    """Identify an exact prompt and answer pair regardless of the order of the choices."""
    choices, answer = case["choices"], case["answer"]
    for key in CONTEXTS:
        target = 1 - answer if key == "change" else answer
        yield (case[key], frozenset(choices)), choices[target]


def validate_panel(panel):
    require(isinstance(panel, list) and panel, "expected a nonempty panel")
    ids = set()
    labels = {}
    for case in panel:
        fields(case, ("id", "family", "choices", "answer", *CONTEXTS))
        key = case["id"]
        require(label(key) and key not in ids, "invalid or duplicate case ID")
        require(label(case["family"]), f"{key}: missing family")
        ids.add(key)
        texts = [case[k] for k in CONTEXTS]
        require(all(map(label, texts)) and len(set(texts)) == 3, f"{key}: need three distinct prefixes")
        choices = case["choices"]
        require(
            isinstance(choices, list) and len(choices) == 2 and all(map(label, choices)),
            f"{key}: need two nonempty continuations",
        )
        x, y = choices
        require(not x.startswith(y) and not y.startswith(x), f"{key}: overlapping continuations")
        answer = case["answer"]
        require(type(answer) is int and answer in (0, 1), f"{key}: invalid anchor answer")
        for pair, expected in questions(case):
            require(labels.setdefault(pair, expected) == expected, f"{key}: conflicting labels")


def observe(model, case):
    """Repeat the six predictions in reverse order to detect state leaking across resets."""

    def score(key, choices):
        result = cases.inspect_prefix(model, case[key], choices, [], cumulative=True)
        return [result["cumulative_bits"][c] for c in case["choices"]]

    choices = case["choices"]
    rows = [score(k, choices) for k in CONTEXTS]
    again = [score(k, choices[::-1]) for k in reversed(CONTEXTS)]
    require(rows == again[::-1], f"{case['id']}: losses depend on replay order")
    return rows


def totals(case, paths):
    """One running loss per UTF-8 byte. The last entry scores the complete suffix."""
    require(isinstance(paths, list) and len(paths) == len(CONTEXTS), "missing or extra context")
    for row in paths:
        require(isinstance(row, list) and len(row) == 2, "expected two suffixes per context")
        for text, path in zip(case["choices"], row):
            require(isinstance(path, list) and len(path) == len(text.encode()), "suffix length mismatch")
            previous = 0
            for bits in path:
                require(number(bits) and bits >= previous, "invalid cumulative loss")
                previous = bits
    return [[path[-1] for path in row] for row in paths]


def margins(bits, answer):
    """Positive margin means lower loss for the expected completion."""
    return tuple(
        row[1 - target] - row[target]
        for row, target in zip(bits, (answer, 1 - answer, answer), strict=True)
    )


def by_family(data):
    groups = defaultdict(dict)
    require(isinstance(data["rows"], list), "expected case rows")
    for case, paths in zip(data["panel"], data["rows"], strict=True):
        groups[case["family"]][case["id"]] = margins(totals(case, paths), case["answer"])
    return groups


def describe(group):
    rows = group.values()
    return {
        "n": len(rows),
        "correct": {k: sum(m[i] > 0 for m in rows) for i, k in enumerate(CONTEXTS)},
        "ties": sum(v == 0 for m in rows for v in m),
        # The correct answer reverses on the change, so equal strict signs imply a flip.
        "flips": sum((a > 0 and b > 0) or (a < 0 and b < 0) for a, b, _ in rows),
        "control_flips": sum((a > 0 > c) or (a < 0 < c) for a, _, c in rows),
        "pair_correct": sum(a > 0 and b > 0 for a, b, _ in rows),
        "all_correct": sum(min(m) > 0 for m in rows),
        "mean_shift_bits": fmean(a + b for a, b, _ in rows),
        "mean_abs_shift_bits": fmean(abs(a + b) for a, b, _ in rows),
        "mean_abs_control_bits": fmean(abs(a - c) for a, _, c in rows),
        "weakest_case": min(group, key=lambda k: (min(group[k]), k)),
        "example_failed_control": min(
            (k for k, (a, b, c) in group.items() if min(a, b) > 0 >= c), default=None
        ),
    }


def transitions(left, right):
    """Count per-case changes in strict three-context success."""
    fixed = sorted(k for k in left if min(left[k]) <= 0 < min(right[k]))
    broken = sorted(k for k in left if min(right[k]) <= 0 < min(left[k]))
    return {
        "fixed": len(fixed),
        "broken": len(broken),
        "example_fixed": fixed[0] if fixed else None,
        "example_broken": broken[0] if broken else None,
    }


def observer():
    return digest([runner.fingerprint(Path(p)) for p in (__file__, cases.__file__)])


def export(folder, out, panel=None, case_id=None):
    panel = story_panel() if panel is None else read(panel)
    validate_panel(panel)
    if case_id is not None:
        panel = [c for c in panel if c["id"] == case_id]
        require(panel, "unknown case ID")
    if out.exists():
        raise FileExistsError(out)
    run, _ = runner.checked(folder)
    artifact = folder / "model.bin"
    stamp = observer()
    with judge.block_network():
        model = runner.model_class().load(artifact)
        rows = [observe(model, case) for case in panel]
        runner.check_modules()
    if (
        stamp != observer()
        or runner.fingerprint(artifact) != run["artifact_sha256"]
        or runner.recipe() != run["recipe"]
        or runner.environment() != run["environment"]
    ):
        raise ValueError("observer, artifact, recipe or scorer changed during probes")
    meta = {k: run[k] for k in RUN}
    meta.update(format=FORMAT, observer_sha256=stamp, panel_sha256=digest(panel))
    data = {"meta": meta, "panel": panel, "rows": rows}
    families = {k: describe(v) for k, v in by_family(data).items()}
    runner.write(out, {**data, "sha256": digest(data)})
    return {**meta, "families": families}


def load(path):
    data = read(path)
    fields(data, ("meta", "panel", "rows", "sha256"))
    checksum = data.pop("sha256")
    require(digest(data) == checksum, "probe report checksum mismatch")
    meta = data["meta"]
    fields(meta, ("format", "candidate_id", *SHARED))
    require(
        meta["format"] == FORMAT and meta["stage"] in ("cal", "dev"), "invalid probe format or stage"
    )
    for k in (*SHARED[1:], "candidate_id"):
        require(label(meta[k]) and re.fullmatch("[a-f0-9]{64}", meta[k]), f"invalid {k}")
    validate_panel(data["panel"])
    require(meta["panel_sha256"] == digest(data["panel"]), "panel changed")
    return data


def regroup(data, panel):
    """Reuse exact cumulative losses when the same questions are paired differently."""
    index = {}
    require(isinstance(data["rows"], list), "expected case rows")
    for case, paths in zip(data["panel"], data["rows"], strict=True):
        totals(case, paths)  # Check all paths, including those the new panel omits.
        for (pair, expected), row in zip(questions(case), paths, strict=True):
            entry = expected, dict(zip(case["choices"], row, strict=True))
            require(index.setdefault(pair, entry) == entry, "conflicting scores for repeated prompt")
    rows = []
    for case in panel:
        paths = []
        for pair, expected in questions(case):
            require(pair in index, f"{case['id']}: prompt and choices not scored together")
            label, saved = index[pair]
            require(expected == label, f"{case['id']}: conflicting labels")
            paths.append([saved[c] for c in case["choices"]])
        rows.append(paths)
    return {"meta": data["meta"], "panel": panel, "rows": rows}


def compare(base, candidate, case_id=None, panel=None):
    a, b = load(base), load(candidate)
    for key in SHARED:
        require(a["meta"][key] == b["meta"][key], f"mismatched {key}")
    if panel is not None:
        panel = read(panel)
        validate_panel(panel)
        a, b = regroup(a, panel), regroup(b, panel)
    left, right = by_family(a), by_family(b)
    families = {}
    for name, group in left.items():
        families[name] = {
            "base": describe(group),
            "candidate": describe(right[name]),
            **transitions(group, right[name]),
        }
    result = {
        "base_id": a["meta"]["candidate_id"],
        "candidate_id": b["meta"]["candidate_id"],
        "panel_sha256": a["meta"]["panel_sha256"],
        "families": families,
    }
    if panel is not None:
        result["source_panel_sha256"] = a["meta"]["panel_sha256"]
        result["panel_sha256"] = digest(panel)
    if case_id is not None:
        for c, x, y in zip(a["panel"], a["rows"], b["rows"], strict=True):
            if c["id"] == case_id:
                result["example"] = {
                    "case": c,
                    "base_bits": totals(c, x),
                    "candidate_bits": totals(c, y),
                    "base_cumulative_bits": x,
                    "candidate_cumulative_bits": y,
                    "base_margins": left[c["family"]][case_id],
                    "candidate_margins": right[c["family"]][case_id],
                }
                break
        else:
            raise ValueError("unknown case ID")
    return result
