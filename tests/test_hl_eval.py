import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from hl import eval as ee


class EpisodeTest(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "agent": "frozen-v1",
            "brief": "prompt-1",
            "judge": "judge-1",
            "prior": "cold",
            "env": {"A": "control", "B": "test"},
            "limit": {
                "wall_s": 5,
                "core_s": 20,
                "tokens": 100,
                "usd": 3,
                "dev_calls": 2,
            },
            "tasks": [
                {"id": "one", "base": "r7", "split": "secret-x", "seeds": [1, 2]},
                {"id": "two", "base": "r6", "split": "secret-y", "seeds": [1]},
            ],
        }
        self.rows = []
        self.outcomes = {}
        for task in self.plan["tasks"]:
            for seed in task["seeds"]:
                for arm in "AB":
                    key = task["id"] + str(seed) + arm
                    self.rows.append(
                        {
                            "task": task["id"],
                            "seed": seed,
                            "arm": arm,
                            "status": "submitted",
                            "candidate": key,
                            "dev_gain": 0.02,
                            "used": copy.deepcopy(self.plan["limit"]),
                        }
                    )
                    self.outcomes[key] = 0.8
        self.result = lambda locked: {
            "lock": ee.digest(locked),
            "tasks": {
                t["id"]: {
                    "base_bpb": 0.8,
                    "submissions": {
                        r["candidate"]: self.outcomes[r["candidate"]]
                        for r in locked["trials"]
                        if r["task"] == t["id"] and r["eligible"]
                    },
                }
                for t in self.plan["tasks"]
            },
        }

    def lock(self):
        return ee.freeze(self.plan, {"plan": ee.digest(self.plan), "trials": self.rows})

    def evaluate(self):
        lock = self.lock()
        return ee.score(lock, self.result(lock), draws=200)

    def test_equal_task_weights_not_pooled(self):
        self.outcomes["two1B"] = 0.78
        d = self.evaluate()
        self.assertAlmostEqual(d["uplift"], 0.01)
        self.assertAlmostEqual(d["B"]["mean_gain"], 0.01)
        self.assertAlmostEqual(d["B"]["rate_ge_005"], 0.5)
        self.assertEqual(d["pairs"], 3)
        self.assertEqual(self.evaluate(), d)

    def test_fallbacks_and_negative_scores(self):
        self.outcomes["one1A"] = 0.81
        self.rows[1].update(status="timeout", candidate=None, dev_gain=None)
        self.rows[-1]["used"]["tokens"] = 101
        self.outcomes["two1B"] = 0.2
        d = self.evaluate()
        self.assertAlmostEqual(d["uplift"], 0.0025)
        self.assertEqual(d["B"]["status_counts"], {"timeout": 1, "submitted": 1, "over_budget": 1})
        self.assertEqual(d["B"]["mean_gain"], 0.0)
        self.assertEqual(d["A"]["regressions"], 1)

    def test_duplicates_and_missing_rows_rejected(self):
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.lock()
        self.rows.append(self.rows[1])
        with self.assertRaises(ValueError):
            self.lock()

    def test_no_oracle_best_of_k(self):
        lock = self.lock()
        hidden = self.result(lock)
        hidden["tasks"]["one"]["submissions"]["cherry-picked"] = 0.19
        with self.assertRaises(ValueError):
            ee.score(lock, hidden)
        hidden = self.result(lock)
        lock["trials"][0]["candidate"] = "changed"
        with self.assertRaises(ValueError):
            ee.score(lock, hidden)

    def test_budget_nans_and_unplanned_seeds(self):
        self.rows[1]["used"]["core_s"] = float("nan")
        with self.assertRaises(ValueError):
            self.lock()
        self.rows[1]["used"]["core_s"] = 1
        self.rows[1]["seed"] = 4
        with self.assertRaises(ValueError):
            self.lock()

    def test_missing_costs(self):
        del self.rows[2]["used"]["tokens"]
        with self.assertRaises(ValueError):
            self.lock()

    def test_invalid_hidden_scores(self):
        for bad in [None, -1, float("nan"), True, float("inf")]:
            self.outcomes["two1A"] = bad
            with self.assertRaises(ValueError):
                self.evaluate()

    def test_plan_fingerprint(self):
        with self.assertRaises(ValueError):
            ee.freeze(self.plan, {"plan": "old", "trials": self.rows})

    def test_repeated_candidate_is_evaluated_once(self):
        self.rows[1]["candidate"] = self.rows[0]["candidate"]
        self.outcomes["one1A"] = 0.75
        self.assertAlmostEqual(self.evaluate()["uplift"], 0.0)

    def test_frozen_results_do_not_admit_extra_measurements(self):
        self.rows[0]["hidden_bpb"] = 0.123
        with self.assertRaises(ValueError):
            self.lock()

    def test_status_fallbacks(self):
        for r in self.rows:
            r.update(status="noop", candidate=None, dev_gain=None)
        d = self.evaluate()
        self.assertEqual(d["uplift"], 0.0)
        self.assertEqual(d["A"]["submitted_dev_optimism"], None)
        self.assertEqual(d["ci95_tasks_then_pairs"], [0.0, 0.0])

    def test_order_independence(self):
        frozen = self.lock()
        self.rows.reverse()
        self.assertEqual(ee.digest(frozen), ee.digest(self.lock()))

    def test_duplicate_json_key(self):
        with self.assertRaises(ValueError):
            ee.unique([("A", 1), ("A", 2)])

    def test_reject_budget_flag_edits(self):
        self.rows[1]["used"]["core_s"] = 21
        lock = self.lock()
        lock["trials"][1]["eligible"] = True
        with self.assertRaises(ValueError):
            ee.score(lock, self.result(lock))

    def trajectories(self):
        self.plan.update(env={"A": "same", "B": "same"}, rounds=2, memory={"A": "reset", "B": "keep"})
        for row in self.rows:
            output = row["candidate"] + "-notes"
            next_input = output if row["arm"] == "B" else "cold"
            cost = dict(wall_s=1, core_s=2, usd=1, tokens=50, dev_calls=1)
            row.pop("used")
            row["steps"] = [
                dict(
                    memory_in="cold",
                    memory_out=output,
                    evidence="dev-1",
                    decision="ablate",
                    used=cost.copy(),
                ),
                dict(
                    memory_in=next_input,
                    memory_out="end",
                    evidence="dev-2",
                    decision="freeze",
                    used=cost.copy(),
                ),
            ]

    def test_compare_complete_trajectories_and_sum_costs(self):
        self.trajectories()
        self.rows[1]["steps"][0]["used"]["tokens"] = 51
        self.outcomes["two1B"] = 0.78
        report = self.evaluate()
        self.assertEqual(report["pairs"], 3)
        self.assertAlmostEqual(report["uplift"], 0.01)
        self.assertEqual(report["B"]["total_cost"]["tokens"], 301)
        self.assertEqual(report["B"]["status_counts"]["over_budget"], 1)
        locked = self.lock()
        locked["trials"][1]["used"]["tokens"] = 1
        with self.assertRaisesRegex(ValueError, "invalid frozen ledger"):
            ee.score(locked, self.result(locked))

    def test_require_declared_memory_policy_in_every_arm(self):
        self.trajectories()
        for i, wrong in [(0, "one1A-notes"), (1, "cold"), (1, "one1A-notes")]:
            step = self.rows[i]["steps"][1]
            original = step["memory_in"]
            step["memory_in"] = wrong
            with self.assertRaisesRegex(ValueError, "memory"):
                self.lock()
            step["memory_in"] = original
        self.plan["env"]["B"] = "different"
        with self.assertRaisesRegex(ValueError, "one factor"):
            self.lock()

    def test_no_early_winner_or_unreported_round(self):
        self.trajectories()
        self.rows[0]["steps"].pop()
        with self.assertRaisesRegex(ValueError, "round"):
            self.lock()
        self.rows[0].update(status="failed", candidate=None, dev_gain=None)
        self.assertEqual(self.evaluate()["A"]["status_counts"]["failed"], 1)
        self.rows[0]["steps"][0]["hidden_bpb"] = 0.7
        with self.assertRaises(ValueError):
            self.lock()

    def test_multiround_tool_comparison_holds_memory_fixed(self):
        self.trajectories()
        self.plan["env"]["A"] = "old"
        self.plan["memory"]["B"] = "reset"
        for row in self.rows:
            row["steps"][1]["memory_in"] = "cold"
        self.assertEqual(self.evaluate()["uplift"], 0)
        for rounds in [True, 1, 3, None]:
            self.plan["rounds"] = rounds
            with self.assertRaises(ValueError):
                self.lock()

    def test_signed_scores_and_metric_direction(self):
        self.plan["metric"] = {"name": "MCC", "direction": "max", "target_gain": 0.02}
        self.outcomes.update(two1A=-0.5, two1B=-0.25)
        self.rows[1].update(status="noop", candidate=None, dev_gain=None)

        def score():
            lock = self.lock()
            results = self.result(lock)
            for t in results["tasks"].values():
                t["base_score"] = t.pop("base_bpb")
            results["tasks"]["two"]["base_score"] = -0.4
            return ee.score(lock, results, draws=1)

        report = score()
        self.assertEqual(report["metric"], self.plan["metric"])
        self.assertAlmostEqual(report["uplift"], 0.125)
        self.assertEqual(report["B"]["rate_at_target"], 0.5)
        self.assertNotIn("rate_ge_005", report["B"])
        self.assertEqual(report["A"]["regressions"], 1)
        self.plan["metric"].update(name="loss", direction="min")
        self.assertAlmostEqual(score()["uplift"], -0.125)
        with self.assertRaises(ValueError):
            self.evaluate()  # old base_bpb key would mix score conventions
        self.outcomes["one1A"] = float("inf")
        with self.assertRaises(ValueError):
            score()

    def test_explicit_metric_is_frozen_and_checked(self):
        self.plan["metric"] = {"name": "accuracy", "direction": "max", "target_gain": 0.01}
        ledger = {"plan": ee.digest(self.plan), "trials": self.rows}
        self.plan["metric"]["direction"] = "min"
        with self.assertRaisesRegex(ValueError, "plan mismatch"):
            ee.freeze(self.plan, ledger)
        for key, value in [
            ("direction", "higher"),
            ("name", ""),
            ("target_gain", 0),
            ("target_gain", True),
            ("target_gain", float("inf")),
        ]:
            plan = copy.deepcopy(self.plan)
            plan["metric"][key] = value
            with self.assertRaises(ValueError):
                ee.schedule(plan)

    def test_scorer_runs_without_language_model_checkout(self):
        self.trajectories()
        self.plan["metric"] = {"name": "accuracy", "direction": "max", "target_gain": 0.01}
        self.outcomes["two1B"] = 0.84
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "eval.py").write_bytes(Path(ee.__file__).read_bytes())

            def cli(*args):
                return json.loads(
                    subprocess.check_output([sys.executable, "-I", "-S", "eval.py", *args], cwd=folder)
                )

            def write(name, data):
                (folder / name).write_text(json.dumps(data), encoding="utf-8")

            write("plan", self.plan)
            plan = cli("plan", "plan")
            write("ledger", {"plan": plan["plan"], "trials": self.rows})
            frozen = cli("freeze", "plan", "ledger", "lock")
            hidden = self.result(self.lock())
            self.assertEqual(frozen["lock"], hidden["lock"])
            for task in hidden["tasks"].values():
                task["base_score"] = task.pop("base_bpb")
            write("hidden", hidden)
            self.assertAlmostEqual(cli("score", "lock", "hidden")["uplift"], 0.02)
