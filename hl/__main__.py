"""Run from a source checkout with python -m hl. All scores are development-only."""

import argparse
import json
from pathlib import Path

from . import cases, contrast, costs, feedback, probes, runner, splits, trace


def summary(result):
    return {k: v for k, v in result.items() if k != "rows"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", help="fit, roundtrip, and score a fresh run")
    run.add_argument("out", type=Path)
    run.add_argument("--stage", choices=("cal", "dev"), required=True)
    run.add_argument(
        "--prediction", required=True, help="hypothesis and expected effect, written before scoring"
    )
    run.add_argument("--seed", type=int, default=splits.DEFAULT_SEED)
    run.add_argument(
        "--smoke", action="store_true", help="exercise the protocol on a tiny synthetic corpus"
    )

    refit = commands.add_parser(
        "refit", help="retrain the selected calibration recipe on fit and score dev"
    )
    refit.add_argument("cal", type=Path)
    refit.add_argument("out", type=Path)
    compare = commands.add_parser("compare", help="compare two aligned runs, positive gain is better")
    compare.add_argument("base", type=Path)
    compare.add_argument("candidate", type=Path)
    compare.add_argument(
        "--expect-equal", action="store_true", help="require byte-for-byte identical loss rows"
    )
    measure = commands.add_parser("measure", help="time verified warm predictions in a matching checkout")
    measure.add_argument("run", type=Path)
    measure.add_argument("out", type=Path, help="fresh timing report")
    measure.add_argument("--start", type=int, default=0, help="first story index")
    measure.add_argument("--stories", type=int, help="sample size (default up to 32)")
    measure.add_argument("--repeats", type=int, default=3)
    cost = commands.add_parser("costs", help="compare aligned losses and one-time delivery costs")
    cost.add_argument("base", type=Path)
    cost.add_argument("candidate", type=Path)
    cost.add_argument("--bytes", type=int, help="raw text volume (default scored bytes)")
    cost.add_argument("--measurements", nargs=2, type=Path, metavar=("BASE_JSON", "CANDIDATE_JSON"))
    replay = commands.add_parser("replay", help="restore and verify development losses")
    replay.add_argument("run", type=Path)
    replay.add_argument("--story", type=int, help="zero-based row from compare, also show difficult bytes")
    capture = commands.add_parser("trace", help="export prefix decisions from a trusted cal/dev run")
    capture.add_argument("run", type=Path)
    capture.add_argument("out", type=Path, help="new JSONL file")
    capture.add_argument("--story", type=int, help="limit to one zero-based story")
    capture.add_argument("--words", action="store_true", help="inspect the Record 8/9 word channel")
    capture.add_argument("--disable", choices=trace.DISABLE, help="Record 9 inference ablation")
    pair = commands.add_parser("contrast", help="align word decisions in two or four JSONL traces")
    pair.add_argument("base", type=Path)
    pair.add_argument("candidate", type=Path)
    pair.add_argument(
        "--singles",
        type=Path,
        nargs=2,
        metavar=("A", "B"),
        default=(),
        help="with neither and both as positional inputs, supply A alone and B alone",
    )
    for command, help_text in [
        ("freeze", "lock a dev result for independent review"),
        ("confirm", "operator only, consume the frozen run's confirmation attempt"),
    ]:
        commands.add_parser(command, help=help_text).add_argument("run", type=Path)
    select = commands.add_parser("select", help="choose by independent calibration bpb")
    select.add_argument("runs", type=Path, nargs="+")
    probe = commands.add_parser("probe", help="compare exact continuations after a prefix")
    probe.add_argument("run", type=Path)
    probe.add_argument("prefix")
    probe.add_argument("continuations", nargs="+")
    probe.add_argument(
        "--state", action="append", default=[], help="inspect a scalar field after the prefix"
    )
    batch = commands.add_parser("probe-set", help="score a fact edit and its matched control")
    batch.add_argument("run", type=Path)
    batch.add_argument("out", type=Path, help="new JSON file of exact suffix losses")
    batch.add_argument("--panel", type=Path, help="use custom JSON cases instead of the story panel")
    batch.add_argument("--case", help="score just this case ID for a targeted retry")
    diff = commands.add_parser("compare-probes", help="compare two probe sets offline")
    diff.add_argument("base", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--panel", type=Path, help="regroup already scored prompts using a JSON panel")
    diff.add_argument("--case", help="show the prompts and exact losses for one case ID")
    args = parser.parse_args()
    try:
        if args.action == "run":
            result = runner.run(args.out, args.stage, args.seed, args.smoke, args.prediction)
        elif args.action == "refit":
            result = runner.refit(args.cal, args.out)
        elif args.action == "measure":
            result = costs.measure(args.run, args.out, args.start, args.stories, args.repeats)
        elif args.action == "costs":
            result = costs.compare(args.base, args.candidate, args.bytes, args.measurements)
        elif args.action == "compare":
            a, b = [runner.read_result(p) for p in (args.base, args.candidate)]
            result = feedback.compare(a, b)
            if args.expect_equal and (a["rows"] != b["rows"] or a["slices"] != b["slices"]):
                raise ValueError("ablation did not recover the reference losses")
        elif args.action == "replay":
            result = runner.replay(args.run, args.story)
        elif args.action == "trace":
            result = trace.export(args.run, args.out, args.story, args.words, args.disable)
        elif args.action == "contrast":
            result = contrast.compare(args.base, args.candidate, args.singles)
        elif args.action == "select":
            result = cases.select(args.runs)
        elif args.action == "probe":
            result = cases.probe(args.run, args.prefix, args.continuations, args.state)
        elif args.action == "probe-set":
            result = probes.export(args.run, args.out, args.panel, args.case)
        elif args.action == "compare-probes":
            result = probes.compare(args.base, args.candidate, args.case, args.panel)
        elif args.action == "freeze":
            result = runner.freeze(args.run)
        else:
            result = runner.confirm(args.run)
    except (ValueError, TypeError, OSError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary(result), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
