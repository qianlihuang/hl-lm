"""Export word decisions from one trusted cal/dev run in its own checkout.

Only predict() and update() drive the model. Target words and repeat labels
are post-hoc annotations. The optional run adapter observes a cached prediction.
"""

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts import eval as judge

from . import runner, splits

FORMAT = "hl-word-trace-v1"
DISABLE = ("svd", "em", "both")
RUNS = re.compile(rb"[A-Za-z]+|[^A-Za-z]+")


def has_word_channel(model):
    return all(hasattr(model, k) for k in ("following", "models", "ids", "groups"))


def word_forms(model):
    """Map each case-folded word to its entries in the static word table."""
    if not has_word_channel(model):
        raise ValueError("no cached word channel in this model, omit --words")
    first = model.models[0][0]
    forms = defaultdict(list)
    for word, index in model.ids.items():
        if index >= first:
            forms[word.lower()].append(index - first)
    return dict(forms)


def channel(model, token, seen, forms):
    """Read the Record 8/9 word distribution before byte interpolation."""
    if model.following is None:
        return None  # The byte prediction did not use a word boundary.
    starts, weights, _, factors, recent, *_ = model.following
    first = model.models[0][0]
    groups = model.groups[first:]
    masses = [w * factors[g] for w, g in zip(weights, groups, strict=True)]
    # Name and OOV caches may add mass to existing spellings or introduce new ones.
    extra = Counter()
    for word, mass in recent:
        if word in model.ids:
            masses[model.ids[word] - first] += mass
        else:
            extra[word] += mass
    total = sum(masses) + sum(extra.values())
    if (
        not math.isfinite(total)
        or total <= 0
        or min(masses, default=0) < 0
        or min(extra.values(), default=0) < 0
        or not math.isclose(total, sum(starts))
    ):
        raise ValueError("invalid word channel mass")
    old = math.fsum(masses[j] for key in seen for j in forms.get(key, ()))
    old += math.fsum(v for w, v in extra.items() if w.lower() in seen)
    target = masses[model.ids[token] - first] if token in model.ids else extra[token]
    group = old if token.lower() in seen else total - old
    rank = None
    if target:
        rank = 1 + sum(m > target for m in masses) + sum(m > target for m in extra.values())
    return {"rank": rank, "prob": target / total, "group": min(1.0, max(group, target) / total)}


def observe(model, story, words=False, forms=None):
    """Keep byte losses and offsets, without exporting text, names or prefixes."""
    model.reset()
    if words and forms is None:
        forms = word_forms(model)
    seen = set()
    events = []
    bits = 0.0
    for match in RUNS.finditer(story):
        token = match[0]
        word = token.isalpha()
        for i, byte in enumerate(token):
            probs = model.predict()
            cost = judge.validate_probs_and_nll(probs, byte)
            bits += cost
            if word and i == 0:
                top = max(range(256), key=probs.__getitem__)
                event = {
                    "offset": match.start(),
                    "length": len(token),
                    "repeat": token.lower() in seen,
                    "first_bits": cost,
                    "rest_bits": 0.0,
                    "top": top,
                    "hit": top == byte,
                }
                if words:
                    event["channel"] = channel(model, token, seen, forms)
                events.append(event)
            elif word:
                event["rest_bits"] += cost
            model.update(byte)
        if word:
            seen.add(token.lower())
    return {"id": splits.sha(story), "bytes": len(story), "bits": bits, "words": events}


def disable_components(model, disable):
    """Inference-only intervention on a fresh reload. Never save this object."""
    if disable not in DISABLE or not (getattr(model, "doc_R", 0) and getattr(model, "em_K", 0)):
        raise ValueError("disabling SVD or EM requires a fitted Record 9 spectral model")
    if disable in ("svd", "both"):
        model.doc_R = 0
    if disable in ("em", "both"):
        model.em_K = 0


def export(folder, out, story=None, words=False, disable=None):
    """Stream aligned rows to a new JSONL file. Bind the header and the rows."""
    run, data = runner.checked(folder)
    stories = data[run["stage"]]
    if story is not None and not 0 <= story < len(stories):
        raise ValueError("story index out of range")
    indices = range(len(stories)) if story is None else [story]
    meta = {k: run[k] for k in ("stage", "fit_sha256", "eval_sha256", "environment", "candidate_id")}
    meta["observer_sha256"] = runner.fingerprint(Path(__file__))
    meta.update(format=FORMAT, story=story, count=len(indices), words=words, disable=disable)
    digest = hashlib.sha256()
    bits = size = 0

    with judge.block_network():
        model = runner.model_class().load(folder / "model.bin")
        if disable:
            disable_components(model, disable)
        forms = word_forms(model) if words else None
        stream = out.open("xb")
        try:
            with stream:

                def emit(row):
                    line = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
                    digest.update(line)
                    stream.write(line)

                emit(meta)
                for idx in indices:
                    row = observe(model, stories[idx], words, forms)
                    if not disable and abs(row["bits"] - run["rows"][idx]["bits"]) > 1e-7:
                        raise ValueError(f"replay drift at story {idx}")
                    emit(row)
                    bits += row["bits"]
                    size += row["bytes"]
                runner.check_modules()
                emit({"sha256": digest.hexdigest()})
        except BaseException:
            out.unlink(missing_ok=True)
            raise
    return {**meta, "stories": len(indices), "bytes": size, "bits": bits, "bpb": bits / size}
