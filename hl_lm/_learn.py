"""Pairwise logistic calibration of run and byte distributions.

For a base prediction q and a feature vector x, the calibrated model is
proportional to q(w) * exp(beta · x(w)). Pairing a real target with a sample
from q cancels the base probabilities in the conditional odds of which one
is real. Equal pairs have zero gradient and can be skipped.
"""
from array import array
from math import exp, log1p, sqrt


WORD_DIM, GAP_DIM, BYTE_DIM = 96, 48, 64


def fit(contrasts, n):
    """L2-regularized paired logistic regression with a fixed curvature bound.

    Each row is x(observed) - x(proposal). The sigmoid derivative is at most
    1/4, so one Cholesky factorization of the Hessian bound suffices.
    """
    if not contrasts:
        return array('d', [0.0]) * n
    if any(len(row) != n for row in contrasts):
        raise ValueError("Unexpected number of mixer features")
    ridge = 40.0
    lower = [[0.0] * n for _ in range(n)]
    for row in contrasts:
        for i, x in enumerate(row):
            if x:
                target = lower[i]
                for j in range(i + 1):
                    target[j] += 0.25 * x * row[j]
    # Factor ridge * I + X.T @ X / 4 in place.
    for i, row in enumerate(lower):
        row[i] += ridge
        for j in range(i + 1):
            v = row[j] - sum(row[k] * lower[j][k] for k in range(j))
            row[j] = sqrt(v) if i == j else v / lower[j][j]
    coef = array('d', [0.0]) * n
    for _ in range(16):
        g = [-ridge * w for w in coef]
        for row in contrasts:
            score = sum(w * x for w, x in zip(coef, row))
            err = 1 / (1 + exp(min(score, 50.0)))
            for i, x in enumerate(row):
                g[i] += err * x
        # Solve for the step by forward and backward substitution.
        for i, row in enumerate(lower):
            g[i] = (g[i] - sum(row[j] * g[j] for j in range(i))) / row[i]
        for i in reversed(range(n)):
            g[i] = (g[i] - sum(lower[j][i] * g[j] for j in range(i + 1, n))) / lower[i][i]
            coef[i] += g[i]
        if max(map(abs, g)) < 1e-5:
            break
    return coef


def prior_features(rate, uni, burst, reg, title, variant):
    """Static features for the introduction prior, before adding position decay."""
    return (rate, uni, burst, burst * burst, rate * burst, (rate - uni) * burst,
            reg * reg, title, title * reg, variant)


def collect_word(model, pair, history, speech, position, lift, pooled, strength, share, orders,
                 hints, layout):
    """Extend the sampled context rows in the order used by HLLM._install.

    Only the pilot needs to materialize these features. The decoder groups
    terms shared by a word class, prefix, or story-position bin.
    """
    phase, depth, tail, rem, length = layout
    selected, rows = pair
    for w, row in zip(selected, rows):
        group = model.groups[w]
        rate = model.log_freq[w]
        burst = model.burst[w]
        reg = model.register[speech][w]
        lift_w, pool = lift[group], pooled[group]
        order, evidence, hit = orders[w], strength[w], share[w]
        # Prior, class and lexical backoff.
        row.extend(model.prior_features[speech][w])
        row.extend((phase * burst, phase * rate))
        row.extend((lift_w, lift_w * lift_w, lift_w * speech, lift_w * depth[group],
                    pool, pool > tail))
        row.extend((order, order * evidence, evidence * evidence, evidence * rem,
                    evidence * tail, evidence * reg, hit * lift_w, hit * length,
                    hit * rate, hit * tail, evidence * pool, hit * pool, hit * reg, order * rate))
        # Within-story recurrences and local phrases.
        n = model.count.get(w, 0)
        rep = n > 0
        age = log1p(model.position - model.seen[w]) if rep else 0.0
        pair_count = log1p(model.bigram.get(history[-1], {}).get(w, 0))
        triple = log1p(model.trigram.get(history[-2:], {}).get(w, 0))
        row.extend((rep, rep * model.specificity[w], rep * lift_w, rep * speech, rep * order,
                    rep * pool, rep * burst * burst, age, age * rate, age * speech,
                    pair_count * evidence, pair_count * hit, pair_count * pool, pair_count * rate,
                    pair_count * burst, triple, triple * evidence, triple * rate, log1p(n) * speech,
                    log1p(model.count.get(model.other_case[w], 0))))
        # Skip evidence and the pooled name bucket.
        cues = [next((v for t, v in hint if t == w), 0.0) for hint in hints]
        total = sum(cues)
        row.extend((total, sum(v * v for v in cues), total * rate, total * speech,
                    cues[-1], cues[-1] * rate, total * rep))
        name = w == model.tag
        row.extend((name, name * log1p(len(model.mentions)), name * bool(model.mentions),
                    name * speech, name * position))
    model.contrasts.append([u - v for u, v in zip(*rows)])
