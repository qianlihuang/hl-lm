"""Small synthetic diagnostics. No training text or model internals."""

from collections import Counter
from itertools import product

NAMES = (("Tom", "Ben"), ("Sam", "Jack"), ("Lily", "Lucy"), ("Anna", "Emma"))
COLORS = (("red", "blue"), ("green", "yellow"), ("pink", "purple"), ("black", "white"))


def story_panel():
    """Change one fact, then separately reorder independent sentences."""
    panel = []
    counts = Counter()

    def add(family, who, answer, anchor, change, control):
        question = f"Now {who} was holding the "
        panel.append(
            {
                "id": f"{family}-{counts[family]:03d}",
                "family": family,
                "choices": [color + " ball." for color in colors],
                "answer": answer,
                "anchor": anchor + question,
                "change": change + question,
                "control": control + question,
            }
        )
        counts[family] += 1

    for i, colors, reverse in product(range(len(NAMES)), COLORS, (0, 1)):
        x, y = reversed(NAMES[i]) if reverse else NAMES[i]
        first, second = colors
        left = f"{x} had a {first} ball. "
        right = f"{y} had a {second} ball. "
        alternate = f"{x} had a {second} ball. "
        seen, other = (alternate, left) if reverse else (left, alternate)
        extra = f"{y} smiled. "
        add("mention", x, reverse, seen + extra, other + extra, extra + seen)

        direct = left + right
        swapped = alternate + f"{y} had a {first} ball. "
        for answer, who in enumerate((x, y)):
            add("owner", who, answer, direct, swapped, right + left)

        u, v = NAMES[(i + 1) % len(NAMES)]
        give_x = f"{x} gave the ball to {u}. "
        give_y = f"{y} gave the ball to {v}. "
        crossed = f"{x} gave the ball to {v}. {y} gave the ball to {u}. "
        for start, answers in ((direct, (0, 1)), (swapped, (1, 0))):
            for who, answer in zip((u, v), answers):
                add(
                    "handoff", who, answer,
                    start + give_x + give_y, start + crossed, start + give_y + give_x,
                )
    return panel
