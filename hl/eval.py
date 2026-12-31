"""Offline paired evaluation of research environments. Python 3.10+, no dependencies.

freeze accepts a preregistered plan and a complete trusted run ledger without test scores.
score accepts the frozen ledger and the independent evaluator's test results, once.
Hashes bind inputs for reproducibility. The runner must isolate tasks, meter costs, and
store frozen outputs outside agents' reach. This module does not provide a sandbox.
"""

import argparse
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

from .feedback import interval
from .runner import digest

COSTS = {"wall_s", "core_s", "tokens", "usd", "dev_calls"}
STATUSES = {"submitted", "noop", "timeout", "invalid", "failed"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def fields(obj, names):
    require(
        isinstance(obj, dict) and set(obj) == set(names),
        f"expected exactly {sorted(names)}",
    )


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def label(x):
    return isinstance(x, str) and bool(x.strip())


def costs(obj):
    fields(obj, COSTS)
    for k, v in obj.items():
        require(number(v) and v >= 0, f"invalid {k}")
        if k in {"tokens", "dev_calls"}:
            require(type(v) == int, f"{k} must be an integer")


def schedule(plan):
    fields(plan, ["agent", "brief", "judge", "prior", "env", "limit", "tasks"])
    fields(plan["env"], "AB")
    require(plan["env"]["A"] != plan["env"]["B"], "same environment twice")
    require(
        all(label(plan[k]) for k in ["agent", "brief", "judge", "prior"])
        and all(label(v) for v in plan["env"].values()),
        "missing version",
    )
    costs(plan["limit"])
    require(isinstance(plan["tasks"], list) and plan["tasks"], "no tasks")
    ids = set()
    keys = set()
    for t in plan["tasks"]:
        fields(t, ["id", "base", "split", "seeds"])
        require(
            all(label(t[k]) for k in ["id", "base", "split"]) and t["id"] not in ids,
            "bad or duplicate task",
        )
        ids.add(t["id"])
        require(
            isinstance(t["seeds"], list)
            and t["seeds"]
            and all(type(s) == int for s in t["seeds"])
            and len(t["seeds"]) == len(set(t["seeds"])),
            "invalid or repeated seeds",
        )
        keys.update((t["id"], s, arm) for s in t["seeds"] for arm in "AB")
    return keys


def freeze(plan, ledger):
    pending = schedule(plan)
    fields(ledger, ["plan", "trials"])
    require(ledger["plan"] == digest(plan), "plan mismatch")
    require(isinstance(ledger["trials"], list), "need a list of trials")
    locked = []
    for row in ledger["trials"]:
        fields(row, ["task", "seed", "arm", "status", "candidate", "dev_gain", "used"])
        key = row["task"], row["seed"], row["arm"]
        require(
            label(key[0]) and type(key[1]) == int and label(key[2]) and key in pending,
            "duplicate or unplanned trial",
        )
        pending.remove(key)
        require(label(row["status"]) and row["status"] in STATUSES, "unknown status")
        costs(row["used"])
        if row["status"] == "submitted":
            require(
                label(row["candidate"]) and number(row["dev_gain"]),
                "submission needs a frozen candidate and dev score",
            )
        else:
            require(
                row["candidate"] is None and row["dev_gain"] is None,
                "no candidate on fallback",
            )
        over = sorted(k for k in COSTS if row["used"][k] > plan["limit"][k])
        locked.append(dict(row, over=over, eligible=row["status"] == "submitted" and not over))
    require(not pending, "missing trials, use explicit failure rows")
    locked.sort(key=lambda x: (x["task"], x["seed"], x["arm"]))
    return {"plan": plan, "trials": locked}


def summarize(by_task, arm):
    rows = [r for pair in by_task.values() for r in pair[arm]]

    def macro(transform):
        return statistics.mean(statistics.mean(transform(r) for r in p[arm]) for p in by_task.values())

    observed = [r for r in rows if r["eligible"]]
    return {
        "mean_gain": macro(lambda r: r["gain"]),
        "rate_ge_005": macro(lambda r: float(r["gain"] >= 0.005 - 1e-12)),
        "regressions": sum(r["gain"] < -1e-12 for r in rows),
        "status_counts": dict(Counter("over_budget" if r["over"] else r["status"] for r in rows)),
        "submitted_dev_optimism": (
            statistics.mean(r["dev_gain"] - r["gain"] for r in observed) if observed else None
        ),
        "total_cost": {k: sum(r["used"][k] for r in rows) for k in sorted(COSTS)},
    }


def score(lock, hidden, draws=10000, seed=804):
    fields(lock, ["plan", "trials"])
    require(
        isinstance(lock["trials"], list) and all(isinstance(r, dict) for r in lock["trials"]),
        "invalid frozen ledger",
    )
    require(type(draws) == int and draws > 0, "invalid bootstrap count")
    # Also validate the derived budget flags before consuming any results.
    ledger = {
        "plan": digest(lock["plan"]),
        "trials": [
            {k: v for k, v in r.items() if k not in ("eligible", "over")} for r in lock["trials"]
        ],
    }
    require(digest(freeze(lock["plan"], ledger)) == digest(lock), "invalid frozen ledger")
    fields(hidden, ["lock", "tasks"])
    require(hidden["lock"] == digest(lock), "scores refer to a different freeze")
    tasks = sorted(t["id"] for t in lock["plan"]["tasks"])
    fields(hidden["tasks"], tasks)
    groups, effects = {}, {}
    for task in tasks:
        test = hidden["tasks"][task]
        fields(test, ["base_bpb", "submissions"])
        base = test["base_bpb"]
        require(number(base) and base >= 0, "invalid baseline")
        rows = [r for r in lock["trials"] if r["task"] == task]
        fields(test["submissions"], {r["candidate"] for r in rows if r["eligible"]})
        groups[task] = {"A": [], "B": []}
        for r in rows:
            result = test["submissions"][r["candidate"]] if r["eligible"] else base
            require(number(result) and result >= 0, "bad hidden bpb")
            groups[task][r["arm"]].append(dict(r, gain=base - result))
        # Sorted by (task, seed, arm) and every arm is present exactly once.
        effects[task] = [b["gain"] - a["gain"] for a, b in zip(groups[task]["A"], groups[task]["B"])]
    means = {k: statistics.mean(v) for k, v in effects.items()}
    rng = random.Random(seed)
    sims = []
    for _ in range(draws):
        trial = []
        for _ in tasks:
            d = effects[rng.choice(tasks)]
            trial.append(sum(rng.choice(d) for _ in d) / len(d))
        sims.append(sum(trial) / len(tasks))
    return {
        "uplift": statistics.mean(means.values()),
        "pairs": sum(map(len, effects.values())),
        "task_uplift": means,
        "paired_uplift": effects,
        "ci95_tasks_then_pairs": interval(sims),
        "draws": draws,
        "bootstrap_seed": seed,
        "A": summarize(groups, "A"),
        "B": summarize(groups, "B"),
        "note": "B minus A, higher is better. Intervals are descriptive for small or dependent task panels. "
        "Failure or excess budget keeps the baseline. Negative gains from valid submissions count.",
    }


def unique(pairs):
    out = dict(pairs)
    require(len(out) == len(pairs), "duplicate JSON key")
    return out


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd, names in [
        ("plan", ["plan"]),
        ("freeze", ["plan", "ledger", "output"]),
        ("score", ["lock", "hidden"]),
    ]:
        q = sub.add_parser(cmd)
        for name in names:
            q.add_argument(name)
    args = p.parse_args()
    if args.cmd == "plan":
        plan = read(args.plan)
        print(json.dumps({"plan": digest(plan), "trials": len(schedule(plan))}))
    elif args.cmd == "freeze":
        lock = freeze(read(args.plan), read(args.ledger))
        with Path(args.output).open("x", encoding="utf-8") as f:
            json.dump(lock, f, indent=2, sort_keys=True)
        print(
            json.dumps(
                {
                    "lock": digest(lock),
                    "eligible": sum(r["eligible"] for r in lock["trials"]),
                }
            )
        )
    else:
        print(json.dumps(score(read(args.lock), read(args.hidden)), indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as e:
        raise SystemExit(str(e)) from e
