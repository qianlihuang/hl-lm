"""Per-story losses, byte budgets and paired comparisons. Positive gain means fewer bits."""

import math
import random

from scripts import eval as judge

from .splits import sha

SLICES = ("word_start", "word_inside", "gap_start", "gap_inside")


def score(model, stories):
    rows = []
    counts = [0] * 4
    costs = [0.0] * 4
    for story in stories:
        model.reset()
        prev = None
        bits = 0.0
        for byte in story:
            loss = judge.validate_probs_and_nll(model.predict(), byte)
            model.update(byte)
            # Labels are for post-hoc accounting only, never model inputs.
            letter = 65 <= byte <= 90 or 97 <= byte <= 122
            group = (0 if letter else 2) + (letter == prev)
            counts[group] += 1
            costs[group] += loss
            bits += loss
            prev = letter
        rows.append({"id": sha(story), "bytes": len(story), "bits": bits})
    total = sum(r["bits"] for r in rows)
    return {
        "rows": rows,
        "bytes": sum(counts),
        "bits": total,
        "bpb": total / sum(counts),
        "slices": {k: {"bytes": n, "bits": b} for k, n, b in zip(SLICES, counts, costs)},
    }


def validate(result):
    rows = result["rows"]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("missing or duplicate story")
    for items in (rows, [result["slices"][k] for k in SLICES]):
        if any(
            type(r["bytes"]) is not int
            or r["bytes"] < 0
            or type(r["bits"]) not in (int, float)
            or not math.isfinite(r["bits"])
            or r["bits"] < 0
            for r in items
        ):
            raise ValueError("invalid loss")
        if sum(x["bytes"] for x in items) != result["bytes"] or not math.isclose(
            sum(x["bits"] for x in items), result["bits"], abs_tol=1e-8
        ):
            raise ValueError("inconsistent totals")
    if any(r["bytes"] <= 0 for r in rows) or not math.isclose(
        result["bits"] / result["bytes"], result["bpb"]
    ):
        raise ValueError("invalid byte count or bpb")


def interval(values):
    values.sort()

    def quantile(p):
        x = p * (len(values) - 1)
        i = int(x)
        return values[i] + (x - i) * (values[min(i + 1, len(values) - 1)] - values[i])

    return [quantile(0.025), quantile(0.975)]


def compare(base, candidate, draws=2000, seed=42):
    """Resample whole story pairs and recompute the byte denominator on each draw."""
    if draws < 1:
        raise ValueError("need at least one draw")
    for r in (base, candidate):
        validate(r)
    for key in ("stage", "fit_sha256", "eval_sha256", "environment"):
        if base.get(key) != candidate.get(key):
            raise ValueError(f"mismatched {key}")
    a, b = base["rows"], candidate["rows"]
    if [(r["id"], r["bytes"]) for r in a] != [(r["id"], r["bytes"]) for r in b]:
        raise ValueError("story IDs or lengths are not aligned")
    slices = {}
    for key in SLICES:
        x, y = base["slices"][key], candidate["slices"][key]
        if x["bytes"] != y["bytes"]:
            raise ValueError("inconsistent slice sizes")
        slices[key] = {"bytes": x["bytes"], "base_bits": x["bits"], "saved_bits": x["bits"] - y["bits"]}
    delta = [x["bits"] - y["bits"] for x, y in zip(a, b)]
    lengths = [x["bytes"] for x in a]
    rng = random.Random(seed)
    stats = []
    for _ in range(draws):
        ids = rng.choices(range(len(a)), k=len(a))
        stats.append(sum(delta[i] for i in ids) / sum(lengths[i] for i in ids))

    def examples(wins):
        ids = sorted(range(len(a)), key=delta.__getitem__, reverse=wins)
        return [
            {"story": i, "saved_bits": delta[i]}
            for i in ids[:5]
            if (delta[i] > 0 if wins else delta[i] < 0)
        ]

    return {
        "base_bpb": base["bpb"],
        "candidate_bpb": candidate["bpb"],
        "gain_bpb": sum(delta) / sum(lengths),
        "saved_bits": sum(delta),
        "wins": sum(d > 0 for d in delta),
        "losses": sum(d < 0 for d in delta),
        "ties": delta.count(0),
        "story_ci95": interval(stats),
        "draws": draws,
        "seed": seed,
        "slices": slices,
        "best": examples(True),
        "worst": examples(False),
    }
