"""Compare training-fold size, time and byte loss without changing candidate selection."""

import math
import platform
import time

from scripts import eval as judge

from . import feedback, runner

PROTOCOL = "hl-warm-v1"


def _positive(n, integer=False):
    if type(n) is int:
        return 0 < n <= 2**63 - 1
    return not integer and type(n) is float and n > 0 and math.isfinite(n)


def _sample(run, start, count, repeats):
    if (
        type(start) is not int
        or start < 0
        or not _positive(count, True)
        or start + count > len(run["rows"])
        or not _positive(repeats, True)
    ):
        raise ValueError("invalid measured sample or repeat count")
    return run["rows"][start : start + count]


def measure(folder, out, start=0, stories=None, repeats=3):
    """Reload only in the matching checkout. Verify every measured loss."""
    if out.exists():
        raise FileExistsError(out)
    run, data = runner.checked(folder)
    count = min(32, len(run["rows"]) - start) if stories is None else stories
    rows = _sample(run, start, count, repeats)
    sample = data[run["stage"]][start : start + count]
    artifact = folder / "model.bin"
    if judge.dir_or_file_size(artifact) != run["artifact_bytes"]:
        raise ValueError("incorrect artifact size")
    seconds = []
    with judge.block_network():
        model_type = runner.model_class()
        before = time.perf_counter()
        model = model_type.load(artifact)
        load = time.perf_counter() - before
        for i in range(repeats + 1):
            batch = sample if i else sample[:1]
            before = time.perf_counter()
            results = [judge.evaluate_stories(model, [story]) for story in batch]
            elapsed = time.perf_counter() - before
            for (bits, size), row in zip(results, rows):
                if size != row["bytes"] or not math.isclose(bits, row["bits"], rel_tol=0, abs_tol=1e-7):
                    raise ValueError("measured replay disagrees with stored losses")
            if i:
                seconds.append(elapsed)
        runner.check_modules()
    if runner.recipe() != run["recipe"] or runner.fingerprint(artifact) != run["artifact_sha256"]:
        raise ValueError("model or artifact changed during measurement")
    result = {
        "protocol": PROTOCOL,
        "run_sha256": runner.digest(run),
        "system": platform.system(),
        "machine": platform.machine(),
        "code_bytes": judge.code_size_bytes(runner.ROOT / "hl_lm"),
        "start": start,
        "stories": count,
        "bytes": sum(r["bytes"] for r in rows),
        "load_seconds": load,
        "seconds": seconds,
    }
    runner.write(out, result)
    return result


def delivery(n, gain, interval, extra):
    """Positive savings favour the candidate. Break-even includes one fixed delivery."""
    cross = None
    if gain * extra > 0:
        cross = 8 * extra / gain
        region = "above" if gain > 0 else "below"
    elif gain == extra == 0:
        region = "tie"
    else:
        region = "always" if gain > 0 or extra < 0 else "never"
    return {
        "extra_bytes": extra,
        "net_saved_bytes": n * gain / 8 - extra,
        "net_saved_ci95": [n * x / 8 - extra for x in interval],
        "break_even_bytes": cross,
        "candidate_saves": region,
    }


def _summary(run, timing):
    size, fit, cold = (run[k] for k in ("artifact_bytes", "fit_save_seconds", "load_score_seconds"))
    if not (_positive(size, True) and _positive(fit) and _positive(cold)):
        raise ValueError("invalid stored size or duration")
    result = {
        "candidate_id": run["candidate_id"],
        "bpb": run["bpb"],
        "artifact_bytes": size,
        "fit_save_seconds": fit,
        "load_score_seconds": cold,
    }
    if timing is None:
        return result
    if (
        not isinstance(timing, dict)
        or timing["protocol"] != PROTOCOL
        or timing["run_sha256"] != runner.digest(run)
    ):
        raise ValueError("measurement does not match run")
    seconds = timing["seconds"]
    if not isinstance(seconds, list):
        raise TypeError("expected repeated timing values")
    rows = _sample(run, timing["start"], timing["stories"], len(seconds))
    size = sum(r["bytes"] for r in rows)
    if (
        not _positive(timing["bytes"], True)
        or timing["bytes"] != size
        or not _positive(timing["code_bytes"], True)
        or not _positive(timing["load_seconds"])
        or not all(map(_positive, seconds))
    ):
        raise ValueError("invalid measured values")
    result["code_bytes"] = timing["code_bytes"]
    result["load_seconds"] = timing["load_seconds"]
    result["warm"] = {
        "bytes_per_sec": size * len(seconds) / sum(seconds),
        "bytes_per_repeat": size,
        "seconds": seconds,
    }
    return result


def compare(base, candidate, volume=None, measurements=None):
    """Use stored evidence only. Charge storage once and keep time separate."""
    a, b = runner.read_result(base), runner.read_result(candidate)
    n = a["bytes"] if volume is None else volume
    if not _positive(n, True):
        raise ValueError("text size must be a positive integer")
    delta = feedback.compare(a, b)
    gain, ci = delta["gain_bpb"], delta["story_ci95"]
    left, right = map(runner.read, measurements) if measurements else (None, None)
    x, y = _summary(a, left), _summary(b, right)
    extra = y["artifact_bytes"] - x["artifact_bytes"]
    report = {
        "stage": a["stage"],
        "smoke": a["smoke"],
        "eval_bytes": a["bytes"],
        "text_bytes": n,
        "gain_bpb": gain,
        "story_ci95": ci,
        "base": x,
        "candidate": y,
        "text_only_saved_bytes": n * gain / 8,
        "artifact": delivery(n, gain, ci, extra),
    }
    if measurements:
        keys = ("start", "stories", "bytes", "system", "machine")
        if any(left[k] != right[k] for k in keys) or len(left["seconds"]) != len(right["seconds"]):
            raise ValueError("different measurement sample, platform or repeat count")
        if a["recipe"]["model"] == b["recipe"]["model"] and x["code_bytes"] != y["code_bytes"]:
            raise ValueError("same source tree has different sizes")
        report["sample"] = {k: left[k] for k in keys}
        report["artifact_plus_source"] = delivery(n, gain, ci, extra + y["code_bytes"] - x["code_bytes"])
        report["warm_extra_seconds"] = n / y["warm"]["bytes_per_sec"] - n / x["warm"]["bytes_per_sec"]
        report["timing_note"] = "Check that hardware and load match before comparing speeds."
    return report
