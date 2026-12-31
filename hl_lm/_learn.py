"""Pairwise logistic calibration of word, separator, and byte distributions.

For a base prediction q and a feature vector x, the calibrated model is
proportional to q(w) * exp(beta · x(w)). Pairing a real target with a sample
from q cancels the base probabilities in the conditional odds of which one
is real. Equal pairs have zero gradient and are skipped.
"""
from array import array
from math import exp, log, log1p, sqrt

WORD_DIM, GAP_DIM, BYTE_DIM = 111, 60, 64


def fit_logistic(contrasts, n, ridge=60.0):
    """Exact L2-regularized paired logistic regression via Newton-Raphson (IRLS).

    Delegates to Cython when available; pure-Python fallback produces the same
    solution on small datasets or uncompiled checkouts.
    """
    if not contrasts:
        return array('d', [0.0]) * n
    if any(len(row) != n for row in contrasts):
        raise ValueError("Unexpected number of mixer features")
    from ._runs import solve_logistic

    return solve_logistic(contrasts, n, ridge)


def prior_features(rate, uni, burst, reg, title, variant):
    """Static features for the introduction prior, before adding position decay."""
    return (rate, uni, burst, burst * burst, rate * burst, (rate - uni) * burst,
            reg * reg, title, title * reg, variant)


def collect_word(model, pair, history, speech, position, lift, pooled, strength, share, orders,
                 hints, layout, matched, spectral_pair):
    """Extend sampled context rows in the exact order used by HLLM._install and _runs.

    Only the temporary pilot materializes these rows during training.
    """
    phase, depth, tail, rem, length = layout
    selected, rows = pair
    first = model.models[0][0]
    exact_bi = model.bigram.get(history[-1], {})
    lbi_row = model.lower_bigram.get(model.last_lower, {})
    sk2_row = model.skip2.get(history[-2], {})
    tot_g = model.masc_ev + model.fem_ev
    g_lo_m = log(((model.masc_ev + 1.2) / (tot_g + 2.4)) / 0.5) if tot_g > 0.3 else 0.0
    g_lo_f = log(((model.fem_ev + 1.2) / (tot_g + 2.4)) / 0.5) if tot_g > 0.3 else 0.0
    plur_lo = (
        log(((model.plur_ev + 0.8) / (model.plur_ev + tot_g + 2.4)) / 0.3333333333333333)
        if (model.plur_ev + tot_g) > 0.3
        else 0.0
    )

    for idx_sel, (w, row) in enumerate(zip(selected, rows)):
        group = model.groups[w]
        rate = model.log_freq[w]
        burst = model.burst[w]
        reg = model.register[speech][w]
        lift_w, pool = lift[group], pooled[group]
        order, evidence, hit = orders[w], strength[w], share[w]
        # 32..43: Prior & position decay
        row.extend(model.prior_features[speech][w])
        row.extend((phase * burst, phase * rate))
        # 44..49: Class mix
        row.extend((lift_w, lift_w * lift_w, lift_w * speech, lift_w * depth[group],
                    pool, pool > tail))
        # 50..64: Lexical backoff + longest-match count
        mc = log1p(matched.get(w, 0)) if evidence > 0.0 else 0.0
        row.extend((order, order * evidence, evidence * evidence, evidence * rem,
                    evidence * tail, evidence * reg, hit * lift_w, hit * length,
                    hit * rate, hit * tail, evidence * pool, hit * pool, hit * reg,
                    order * rate, mc))
        # 65..88: Within-story recurrences, phrase copy, case bigram, causal pronouns
        n = model.count.get(w, 0)
        rep = n > 0
        age = log1p(model.position - model.seen[w]) if rep else 0.0
        pair_count = log1p(exact_bi.get(w, 0))
        triple = log1p(model.trigram.get(history[-2:], {}).get(w, 0))
        sk2_u = log1p(sk2_row.get(w, 0)) * (1.0 - hit)
        if w not in exact_bi and w not in model.names and w >= first:
            case_lbi = log1p(lbi_row.get(model.id_to_lower[w], 0))
        else:
            case_lbi = 0.0
        if w in model.masc_pro:
            g_lo = g_lo_m
        elif w in model.fem_pro:
            g_lo = g_lo_f
        else:
            g_lo = 0.0
        p_lo = plur_lo if w in model.plur_pro else 0.0
        row.extend((rep, rep * model.specificity[w], rep * lift_w, rep * speech, rep * order,
                    rep * pool, rep * burst * burst, age, age * rate, age * speech,
                    pair_count * evidence, pair_count * hit, pair_count * pool, pair_count * rate,
                    pair_count * burst, triple, triple * evidence, triple * rate, log1p(n) * speech,
                    log1p(model.count.get(model.other_case[w], 0)),
                    sk2_u, case_lbi, g_lo, p_lo))
        # 89..95: Skip evidence
        cues = [next((v for t, v in hint if t == w), 0.0) for hint in hints]
        total = sum(cues)
        row.extend((total, sum(v * v for v in cues), total * rate, total * speech,
                    cues[-1], cues[-1] * rate, total * rep))
        # 96..100: Pooled name bucket
        name = w == model.tag
        row.extend((name, name * log1p(len(model.mentions)), name * bool(model.mentions),
                    name * speech, name * position))
        # 101..110: Spectral Doc SVD (global + local scene + v0) + EM K=16
        dg, dl, v0, em_l = spectral_pair[idx_sel]
        row.extend((dg, dg * rep, dg * hit, dg * position,
                    dl, dl * rep, v0, v0 * rep, em_l, em_l * rep))
    model.contrasts.append([u - v for u, v in zip(*rows)])
