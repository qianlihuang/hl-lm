"""Reconstruct training folds from a pinned source. Nothing reads the official holdout."""

import hashlib
import random

from scripts import eval as judge

DEFAULT_SEED = 8122026
# A small offline path for testing the entire protocol from a clean checkout.
TOY = [
    f"{name} found a {thing}. The {thing} was shiny. {name} smiled!".encode()
    for name in ("Ada", "Pip", "Lin", "Ari", "Dot", "Jem")
    for thing in ("coin", "bead", "key", "stone", "button", "shell", "ring", "pin")
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(stories):
    return sha(judge.RECORD_SEP.encode().join(stories))


def identity(story):
    return sha(story.replace(b"\r\n", b"\n").strip())


def check_disjoint(fit, evaluation):
    overlap = set(map(identity, fit)).intersection(map(identity, evaluation))
    if overlap:
        raise ValueError(f"fit/evaluation overlap on {len(overlap)} stories")


def partition(stories, seed):
    n = len(stories)
    if n < 20 or any(not s.strip() for s in stories):
        raise ValueError("need at least 20 nonempty stories")
    if len(set(map(identity, stories))) != n:
        raise ValueError("duplicate story in source")
    order = list(range(n))
    random.Random(seed).shuffle(order)
    # Reproduce the Record 8 assignment, including training order within each fold.
    k = n // 20
    fit = [stories[i] for i in sorted(order[2 * k :])]
    return {
        "inner": fit[: -2 * k],
        "cal": fit[-2 * k :],
        "fit": fit,
        "dev": [stories[i] for i in sorted(order[k : 2 * k])],
        "confirm": [stories[i] for i in sorted(order[:k])],
    }


def load(seed, smoke):
    if smoke:
        return partition(TOY, seed)
    stories, digest = judge._read_split(judge.ROOT / "data/train.txt")
    if (len(stories), digest) != judge.CANONICAL_SPLITS["train"]:
        raise ValueError("expected the canonical training file from prepare_data.py")
    return partition(stories, seed)
