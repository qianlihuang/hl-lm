"""Pairwise logistic calibration of word, separator, and byte distributions.

For a base prediction q and a feature vector x, the calibrated model is
proportional to q(w) * exp(beta · x(w)). Pairing a real target with a sample
from q cancels the base probabilities in the conditional odds of which one
is real. Equal pairs have zero gradient and are skipped.
"""
from array import array
from math import log, log1p

from ._layout import COPY_FEATURE_DIM, ENTITY_DIM, N_ANCHORS, NAME_DIM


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


def odds_features(model, w, speech, sentb):
    """Four contextual token-odds features for candidate word w."""
    if not model.aodds_V or w == model.tag:
        return 0.0, 0.0, 0.0, 0.0
    j = w - model.models[0][0]
    ri = 1 if model.seen[w] >= 0 else 0
    rep = 1.0 if ri else 0.0
    si = 1 if speech else 0
    s = 1.0 if si else 0.0
    c0, c1 = model.aodds_cuts[si]
    pos = model.position
    bin_ = 0 if pos < c0 else (2 if pos > c1 else 1)
    r = ((ri * 3 + bin_) * 2 + si) * 3 + sentb
    ao = model.aodds_log[r * model.aodds_V + j]
    return ao, ao * rep, ao * s, ao * rep * s


def anchor_features(model, w, avals):
    """Class log-lift at the current value of each anchor."""
    slot = model.class_slot[model.groups[w]]
    return [model.anchor_lifts[(off + value) * model.K + slot]
            for off, value in zip(model.anchor_offsets, avals)]


def collect_word(model, pair, history, speech, position, lift, pooled, strength, share, orders,
                 hints, layout, matched, spectral_pair, slot, avals, sentb):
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
        # 111..122: slot anchor class log-odds tables for this candidate's class.
        cls_idx = model.groups[w] - first
        nc = model.slot_classes
        lifts = model.slot_lift_flat
        offs = model.slot_offsets
        row.extend(lifts[offs[a] + slot[a] * nc + cls_idx] for a in range(N_ANCHORS))
        # 123..135: entity / repeat status interactions with the discourse slot.
        rep_n = model.count.get(w, 0)
        if rep_n > 0:
            once = 1.0 if rep_n == 1 else 0.0
            multi = 1.0 if rep_n >= 2 else 0.0
            sent_w = model.s_word_sent.get(w, -9)
            next_sent = slot.sentence
            recent_sent = 1.0 if sent_w >= next_sent - 1 else 0.0
            same_sent = 1.0 if sent_w == next_sent else 0.0
            await_v = float(slot.awaiting)
            quoted_v = float(slot.quoted)
            age_raw = slot.age
            age_slot = (8 if age_raw > 8 else age_raw) / 8.0
            eff_followed = slot.follower
            followed_hit = 1.0 if w == eff_followed else 0.0
            followed_cls_hit = 1.0 if eff_followed and slot.follower_class == cls_idx else 0.0
            row.extend((once, multi, recent_sent, same_sent,
                        once * await_v, multi * await_v,
                        recent_sent * await_v,
                        once * quoted_v, multi * quoted_v, recent_sent * quoted_v,
                        age_slot, followed_hit, followed_cls_hit))
        else:
            row.extend((0.0,) * ENTITY_DIM)
        # 136..140: name-mass discourse interactions (tag candidate only).
        if model.tag >= first and w == model.tag:
            await_v = float(slot.awaiting)
            quoted_v = float(slot.quoted)
            age_raw = slot.age
            n_rec = slot.recent_count
            sip = slot.sentences_in_paragraph
            row.extend((await_v, await_v * quoted_v,
                        (10 if age_raw > 10 else age_raw) / 10.0,
                        (4 if n_rec > 4 else n_rec) / 4.0,
                        (3 if sip > 3 else sip) / 3.0))
        else:
            row.extend((0.0,) * NAME_DIM)
        # 141..162: Longest-suffix phrase copy candidates.
        copy_vals = model.copy_feat.get(w)
        if copy_vals is None:
            row.extend((0.0,) * COPY_FEATURE_DIM)
        else:
            row.extend(copy_vals)
        # 163..166: contextual token odds; 167..187: induced class anchors
        row.extend(odds_features(model, w, speech, sentb))
        row.extend(anchor_features(model, w, avals))
    model.contrasts.append([u - v for u, v in zip(*rows)])
