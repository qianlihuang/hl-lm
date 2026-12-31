"""Run a single candidate in a fresh process on a fixed training fold."""

import json
import os
import platform
import time
from pathlib import Path

from scripts import eval as judge

from . import feedback, splits

ROOT = Path(__file__).resolve().parents[1]
TRAIN = {"cal": "inner", "dev": "fit"}


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False, sort_keys=True)
        f.write("\n")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(obj):
    return splits.sha(json.dumps(obj, sort_keys=True, allow_nan=False).encode())


def fingerprint(path):
    if path.is_file():
        return splits.sha(path.read_bytes())
    return digest(
        {
            p.relative_to(path).as_posix(): splits.sha(p.read_bytes())
            for p in path.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"
        }
    )


def recipe():
    flags = {
        k: os.environ[k]
        for k in sorted(os.environ)
        if k.startswith("HL_LM_") or k == "PYTHONHASHSEED"
    }
    return {
        "model": fingerprint(ROOT / "hl_lm"),
        "python": platform.python_version(),
        "flags": flags,
    }


def environment():
    return digest(
        {
            p.name: fingerprint(p)
            for p in (
                Path(__file__),
                Path(splits.__file__),
                Path(feedback.__file__),
                Path(judge.__file__),
            )
        }
    )


def model_class():
    bad = judge.audit_source_tree(ROOT / "hl_lm")
    if bad:
        raise ValueError(f"forbidden imports: {bad}")
    from hl_lm.model import HLLM

    check_modules()
    return HLLM


def check_modules():
    bad = judge.audit_loaded_modules()
    if bad:
        raise ValueError(f"forbidden modules: {bad}")


def candidate_id(record):
    return digest({k: record[k] for k in ("recipe", "artifact_sha256", "fit_sha256")})


def run(out, stage, seed, smoke, prediction, parent=None):
    if stage not in TRAIN or not prediction.strip():
        raise ValueError("choose cal or dev and state a prediction")
    data = splits.load(seed, smoke)
    fit, test = data[TRAIN[stage]], data[stage]
    splits.check_disjoint(fit, test)
    plan = {
        "stage": stage,
        "seed": seed,
        "smoke": smoke,
        "prediction": prediction,
        "parent_cal": parent,
        "recipe": recipe(),
        "environment": environment(),
        "fit_sha256": splits.fingerprint(fit),
        "eval_sha256": splits.fingerprint(test),
        "fit_stories": len(fit),
        "eval_stories": len(test),
    }
    out.mkdir(parents=True, exist_ok=False)
    write(out / "plan.json", plan)
    artifact = out / "model.bin"
    start = time.monotonic()
    with judge.block_network():
        cls = model_class()
        model = cls()
        model.train(fit)
        model.save(artifact)
        fitted = time.monotonic()
        if not judge.dir_or_file_size(artifact):
            raise ValueError("empty artifact")
        stamp = fingerprint(artifact)
        judge.verify_order_invariance(cls.load(artifact), test, reference_model=model)
        del model
        scoring = time.monotonic()
        metrics = feedback.score(cls.load(artifact), test)
        check_modules()
    if (
        recipe() != plan["recipe"]
        or environment() != plan["environment"]
        or fingerprint(artifact) != stamp
    ):
        raise ValueError("recipe, scorer or artifact changed during run")
    result = {
        **plan,
        **metrics,
        "artifact_sha256": stamp,
        "artifact_bytes": judge.dir_or_file_size(artifact),
        "fit_save_seconds": fitted - start,
        "load_score_seconds": time.monotonic() - scoring,
    }
    result["candidate_id"] = candidate_id(result)
    feedback.validate(result)
    write(out / "result.json", result)
    return result


def read_result(folder):
    """Check experiment metadata without loading another candidate's model."""
    plan = read(folder / "plan.json")
    result = read(folder / "result.json")
    if any(result[k] != v for k, v in plan.items()) or plan["stage"] not in TRAIN:
        raise ValueError("run does not match plan")
    feedback.validate(result)
    if result["eval_stories"] != len(result["rows"]) or result["candidate_id"] != candidate_id(result):
        raise ValueError("candidate or story count changed")
    return result


def checked(folder):
    """Check trusted local artifacts before reload and rebuild their assignments."""
    result = read_result(folder)
    plan = result
    if plan["recipe"] != recipe() or plan["environment"] != environment():
        raise ValueError("recipe changed: restore the model, flags, interpreter and scorer")
    if fingerprint(folder / "model.bin") != result["artifact_sha256"]:
        raise ValueError("artifact changed")
    data = splits.load(plan["seed"], plan["smoke"])
    fit, test = data[TRAIN[plan["stage"]]], data[plan["stage"]]
    splits.check_disjoint(fit, test)
    if (
        splits.fingerprint(fit) != plan["fit_sha256"]
        or splits.fingerprint(test) != plan["eval_sha256"]
        or [(r["id"], r["bytes"]) for r in result["rows"]] != [(splits.sha(s), len(s)) for s in test]
    ):
        raise ValueError("story assignment changed")
    return result, data


def refit(cal, out):
    result, _ = checked(cal)
    if result["stage"] != "cal":
        raise ValueError("refit requires a calibration run")
    return run(out, "dev", result["seed"], result["smoke"], result["prediction"], digest(result))


def freeze(folder):
    result, _ = checked(folder)
    if result["stage"] != "dev":
        raise ValueError("only a dev run can be frozen")
    lock = {"dev_sha256": digest(result)}
    write(folder / "freeze.json", lock)
    return lock


def confirm(folder):
    lock = read(folder / "freeze.json")
    result, data = checked(folder)
    if result["stage"] != "dev" or lock != {"dev_sha256": digest(result)}:
        raise ValueError("invalid dev freeze")
    splits.check_disjoint(data["fit"] + data["dev"], data["confirm"])
    # Reserve before evaluation. A failed attempt also needs operator review.
    write(folder / "attempt.json", lock)
    with judge.block_network():
        model = model_class().load(folder / "model.bin")
        bits, n = judge.evaluate_stories(model, data["confirm"])
        check_modules()
    report = {**lock, "stage": "confirm", "bpb": bits / n, "bytes": n, "stories": len(data["confirm"])}
    write(folder / "confirm.json", report)
    return report


def replay(folder, story=None):
    result, data = checked(folder)
    test = data[result["stage"]]
    if story is not None and not 0 <= story < len(test):
        raise ValueError("story index out of range")
    with judge.block_network():
        model = model_class().load(folder / "model.bin")
        if story is not None:
            details = inspect_story(model, test[story])
            expected = result["rows"][story]["bits"]
            difference = abs(details["bits"] - expected)
        else:
            again = feedback.score(model, test)
            difference = max(abs(a["bits"] - b["bits"]) for a, b in zip(again["rows"], result["rows"]))
            details = {"bpb": again["bpb"], "stories": len(test)}
        check_modules()
    if difference > 1e-7:
        raise ValueError(f"replay drifted by {difference} bits")
    return {**details, "max_abs_bits": difference}


def inspect_story(model, story):
    """Show the highest-loss bytes of a development story with causal context."""
    model.reset()
    events = []
    for i, byte in enumerate(story):
        p = model.predict()
        bits = judge.validate_probs_and_nll(p, byte)
        events.append((bits, i, max(range(256), key=p.__getitem__)))
        model.update(byte)
    return {
        "bits": sum(e[0] for e in events),
        "misses": [
            {
                "offset": i,
                "prefix": story[max(0, i - 60) : i].decode(errors="replace"),
                "target": story[i],
                "top": top,
                "bits": bits,
            }
            for bits, i, top in sorted(events, reverse=True)[:8]
        ],
    }
