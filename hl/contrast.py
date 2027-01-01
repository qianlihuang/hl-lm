"""Compare decision traces without loading either model or reading the corpus."""

import hashlib
import json
import math
import re
from contextlib import ExitStack

from .eval import number, unique
from .trace import DISABLE, FORMAT

DIGEST = re.compile("[0-9a-f]{64}")


def decode(line):
    item = json.loads(line, object_pairs_hook=unique)
    if not isinstance(item, dict):
        raise ValueError("expected a JSON object per line")
    return item


def read(stream):
    """Verify the complete stream before the caller publishes the comparison."""
    digest = hashlib.sha256()
    line = stream.readline()
    meta = decode(line)
    story = meta["story"]
    if (
        meta["format"] != FORMAT
        or meta["stage"] not in ("cal", "dev")
        or type(meta["count"]) is not int
        or meta["count"] < 1
        or type(meta["words"]) is not bool
        or meta["disable"] not in (None, *DISABLE)
        or (story is not None and (type(story) is not int or story < 0 or meta["count"] != 1))
        or not all(
            isinstance(meta[k], str) and DIGEST.fullmatch(meta[k])
            for k in ("candidate_id", "fit_sha256", "eval_sha256", "environment", "observer_sha256")
        )
    ):
        raise ValueError("invalid trace header")
    digest.update(line)
    yield meta
    for _ in range(meta["count"]):
        line = stream.readline()
        digest.update(line)
        row = decode(line)
        if any(("channel" in e) != meta["words"] for e in row["words"]):
            raise ValueError("word channel mode changed")
        yield row
    if decode(stream.readline()) != {"sha256": digest.hexdigest()} or stream.read(1):
        raise ValueError("trace changed or contains trailing rows")


def check(row):
    if (
        not isinstance(row["id"], str)
        or not DIGEST.fullmatch(row["id"])
        or not isinstance(row["words"], list)
        or type(row["bytes"]) is not int
    ):
        raise ValueError("invalid story")
    end = -1
    bits = 0.0
    for e in row["words"]:
        if (
            not all(type(e[k]) is int for k in ("offset", "length", "top"))
            or e["offset"] <= end
            or e["length"] < 1
            or type(e["repeat"]) is not bool
            or not 0 <= e["top"] < 256
            or type(e["hit"]) is not bool
            or not all(number(v) and v >= 0 for v in (e["first_bits"], e["rest_bits"]))
        ):
            raise ValueError("invalid word event")
        end = e["offset"] + e["length"]
        bits += e["first_bits"] + e["rest_bits"]
        c = e.get("channel")
        if c is not None:
            rank = c["rank"]
            if not (
                number(c["prob"])
                and number(c["group"])
                and 0 <= c["prob"] <= c["group"] <= 1
                and (
                    (c["prob"] == 0 and rank is None) or (c["prob"] > 0 and type(rank) is int and rank > 0)
                )
            ):
                raise ValueError("invalid word probability or rank")
    if (
        row["bytes"] <= 0
        or end > row["bytes"]
        or not number(row["bits"])
        or row["bits"] < 0
        or bits > row["bits"] + 1e-7
    ):
        raise ValueError("invalid story totals")


def group():
    return {"words": 0, "first_bits": 0.0, "rest_bits": 0.0}


def channel_counts():
    return {
        "base_inactive": 0,
        "candidate_inactive": 0,
        "base_absent": 0,
        "candidate_absent": 0,
        "common": 0,
        "lost": 0,
        "gained": 0,
        "rank_better": 0,
        "rank_worse": 0,
        "word_bits": 0.0,
        "group_bits": 0.0,
        "within_bits": 0.0,
    }


def attribute(out, a, b):
    """Log ratios exist only on common support. Keep missing mass visible."""
    for key, item in (("base", a), ("candidate", b)):
        if item is None:
            out[key + "_inactive"] += 1
        elif not item["prob"]:
            out[key + "_absent"] += 1
    pa = a["prob"] if a else 0
    pb = b["prob"] if b else 0
    if not pa or not pb:
        out["lost"] += pa > pb
        out["gained"] += pa < pb
        return None
    out["common"] += 1
    out["rank_better"] += b["rank"] < a["rank"]
    out["rank_worse"] += b["rank"] > a["rank"]
    word = math.log2(pb) - math.log2(pa)
    mass = math.log2(b["group"]) - math.log2(a["group"])
    out["word_bits"] += word
    out["group_bits"] += mass
    out["within_bits"] += word - mass
    return mass, word - mass


def example(index, a, b):
    return {"story": index, "offset": a["offset"], "base": a, "candidate": b}


def nearby_win(regression, base, cand):
    """Match on story and repeat status, then minimize byte distance."""
    choices = (
        (a, b)
        for a, b in zip(base["words"], cand["words"], strict=True)
        if a["repeat"] == regression["base"]["repeat"] and a["first_bits"] > b["first_bits"]
    )
    return min(choices, key=lambda pair: abs(pair[0]["offset"] - regression["offset"]), default=None)


def summarize(aligned, start=0):
    """All gains use base minus candidate loss. Only final bytes count toward bpb."""
    groups = {"new": group(), "repeat": group()}
    examples = {}
    scores = {}
    seen = set()
    size = count = wins = losses = 0
    totals = None

    def keep(kind, strength, index, a, b):
        if strength > scores.get(kind, 0):
            scores[kind] = strength
            examples[kind] = example(index, a, b)

    for index, rows in enumerate(aligned, start):
        if totals is None:
            totals = [0.0] * len(rows)
        base, cand = rows[:2]
        for j, row in enumerate(rows):
            check(row)
            if (row["id"], row["bytes"]) != (base["id"], base["bytes"]):
                raise ValueError("story ID or length mismatch")
            totals[j] += row["bits"]
        if base["id"] in seen:
            raise ValueError("duplicate story")
        seen.add(base["id"])
        size += base["bytes"]
        count += 1
        wins += base["bits"] > cand["bits"]
        losses += base["bits"] < cand["bits"]
        for events in zip(*(r["words"] for r in rows), strict=True):
            a, b = events[:2]
            if any(e[k] != a[k] for e in events[1:] for k in ("offset", "length", "repeat")):
                raise ValueError("word alignment mismatch")
            targets = {e["top"] for e in events if e["hit"]}
            if len(targets) > 1 or any(not e["hit"] and e["top"] in targets for e in events):
                raise ValueError("conflicting top-byte hits")
            group_name = "repeat" if a["repeat"] else "new"
            g = groups[group_name]
            g["words"] += 1
            delta = a["first_bits"] - b["first_bits"]
            g["first_bits"] += delta
            g["rest_bits"] += a["rest_bits"] - b["rest_bits"]

            keep("first_improved", delta, index, a, b)
            keep("first_regressed", -delta, index, a, b)
            if a["top"] != b["top"]:
                keep("disagreement", abs(delta), index, a, b)
            elif not a["hit"] and not b["hit"]:
                keep("common_miss", min(a["first_bits"], b["first_bits"]), index, a, b)
            if "channel" in a:
                if "channel" not in g:
                    g["channel"] = channel_counts()
                effect = attribute(g["channel"], a["channel"], b["channel"])
                if effect and effect[0] * effect[1] < 0:
                    keep("opposed", min(map(abs, effect)), index, a, b)
        worst = examples.get("first_regressed")
        if worst and worst["story"] == index:
            examples.pop("nearby_win", None)
            match = nearby_win(worst, base, cand)
            if match:
                examples["nearby_win"] = example(index, *match)
    if not size:
        raise ValueError("empty trace")
    saved = totals[0] - totals[1]
    word_bytes = sum(g["first_bits"] + g["rest_bits"] for g in groups.values())
    result = {
        "stories": count,
        "bytes": size,
        "wins": wins,
        "losses": losses,
        "ties": count - wins - losses,
        "base_bpb": totals[0] / size,
        "candidate_bpb": totals[1] / size,
        "saved_bits": saved,
        "gain_bpb": saved / size,
        "separator_bits": saved - word_bytes,
        **groups,
        "examples": examples,
    }
    if len(totals) == 4:
        result["single_bits"] = [totals[0] - cost for cost in totals[2:]]
        result["interaction_bits"] = saved - sum(result["single_bits"])
    return result


def compare(base, candidate, singles=()):
    with ExitStack() as stack:
        streams = [read(stack.enter_context(p.open("rb"))) for p in (base, candidate, *singles)]
        headers = [next(s) for s in streams]
        ref = headers[0]
        shared = (
            "stage",
            "fit_sha256",
            "eval_sha256",
            "environment",
            "observer_sha256",
            "words",
            "story",
            "count",
        )
        for key in shared:
            if any(h[key] != ref[key] for h in headers[1:]):
                raise ValueError(f"trace mismatch: {key}")
        sources = [(h["candidate_id"], h["disable"]) for h in headers]
        if singles:
            if len(sources) != 4 or len(set(sources)) != 4:
                raise ValueError("a factorial comparison requires four distinct conditions")
            ids, flags = zip(*sources, strict=True)
            if any(flags) and (
                len(set(ids)) != 1 or flags[:2] != ("both", None) or set(flags[2:]) != {"svd", "em"}
            ):
                raise ValueError("factorial ablations require one run, neither, both and two singles")
        result = summarize(zip(*streams, strict=True), ref["story"] or 0)
        return {**result, **{k: ref[k] for k in shared}, "sources": sources}
