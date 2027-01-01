"""Inspect a causal prefix and replay candidate-selection decisions."""

from scripts import eval as judge

from . import runner


def winner(scores):
    """Minimum bpb, with a stable tie-break on the predeclared order."""
    return min(scores, key=scores.__getitem__)


def select(folders):
    scores = {}
    seen = set()
    reference = None
    for folder in folders:
        result = runner.read_result(folder)
        if result["stage"] != "cal":
            raise ValueError("select only accepts cal runs")
        if result["candidate_id"] in seen:
            raise ValueError("duplicate candidate")
        seen.add(result["candidate_id"])
        key = (result["fit_sha256"], result["eval_sha256"], result["environment"])
        if reference is not None and key != reference:
            raise ValueError("different folds or scorers")
        reference = key
        scores[str(folder)] = result["bpb"]
    selected = winner(scores)
    return {"cal_bpb": scores, "selected": selected}


def inspect_prefix(model, prefix, continuations, fields, *, cumulative=False):
    """Compare exact UTF-8 continuations from independent resets of the same prefix."""
    if not continuations:
        raise ValueError("need at least one continuation")
    if len(set(continuations)) != len(continuations):
        raise ValueError("duplicate continuation")
    costs = {}
    paths = {}
    baseline = None
    for text in continuations:
        model.reset()
        for b in prefix.encode():
            model.predict()
            model.update(b)
        state = {}
        for name in fields:
            try:
                value = getattr(model, name)
            except AttributeError as exc:
                raise ValueError(f"missing state field: {name}") from exc
            if isinstance(value, bytes):
                value = value.decode(errors="replace")
            if not isinstance(value, (str, int, float, bool, type(None))):
                raise TypeError(f"{name} is not a scalar field")
            state[name] = value
        if baseline is None:
            baseline = state
        elif state != baseline:
            raise RuntimeError("model state drifted across resets")
        bits = 0.0
        path = []
        for b in text.encode():
            bits += judge.validate_probs_and_nll(model.predict(), b)
            if cumulative:
                path.append(bits)
            model.update(b)
        costs[text] = bits
        if cumulative:
            paths[text] = path
    result = {"bits": costs, "state": baseline}
    if cumulative:
        result["cumulative_bits"] = paths
    return result


def probe(folder, prefix, continuations, fields):
    runner.checked(folder)
    with judge.block_network():
        model = runner.model_class().load(folder / "model.bin")
        result = inspect_prefix(model, prefix, continuations, fields)
        runner.check_modules()
    return result
