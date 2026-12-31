import copy
import unittest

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
