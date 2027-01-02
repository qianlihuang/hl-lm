"""Adaptive context-mixing run model with spectral semantics and discourse cadence.

Combines pilot-calibrated word, separator, and byte log-linear mixers with:
  - multi-band directed word associations (distances 4..10 and 11..40) + document cues,
  - centered low-rank Document SVD (LSA/PCA, R=64 int8) and K=16 EM topic mixture,
  - story-level paragraph/quote cadence & separator burstiness,
  - within-story phrase copy, case-folded bigrams, causal pronoun binding, and OOV cache,
  - causal entity status, discourse slot anchors, and longest-suffix copy mixtures,
  - distributional neighbour continuations and output smoothing,
  - repeat odds and probability calibration for non-name words.

The pilot fits the feature weights on held-out training stories.
Prediction combines a single set of count tables with fixed corrections.
Only the current story changes the caches between calls to reset().
The reference and license for the adaptations are in _continuations.py.
"""
import lzma
import pickle
import re
from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
from math import exp, log, log1p, sqrt
from random import Random

from ._continuations import (
    AN_DIM,
    AN_LAM,
    NB_K,
    _fit_analogy,
    _fit_copy_table,
    _neighbors,
    install_neighbours,
)
from ._discourse import (
    AODDS_ROWS,
    FEM_CUES,
    FEM_PRO,
    MASC_CUES,
    MASC_PRO,
    PLUR_CUES,
    PLUR_PRO,
    _class_slots,
    _token_tables,
    fit_discourse,
    slot_classes_for_tokens,
)
from ._layout import (
    BYTE_DIM,
    COPY_START,
    ENTITY_START,
    GAP_DIM,
    INDUCED_START,
    NAME_CONTEXTS,
    NAME_START,
    NAME_STATUSES,
    ODDS_START,
    SLOT_START,
    WORD_DIM,
    Slot,
)
from ._learn import collect_word, fit_logistic, prior_features
from ._runs import (
    BOS,
    COPY_TABLE_DIM,
    SPACE,
    UNK,
    add_topic,
    byte_buffers,
    columns,
    copy_push,
    cue_rows,
    filter_pool,
    fit_doc_svd,
    fit_em_topics,
    index_rows,
    load_levels,
    mix_bytes,
    next_run,
    run_mass,
    solve_logistic,
    start_pool,
    update_spectral,
)
from ._tables import PackedCueBundle, pack_cue_bundle, pack_levels
from .interface import BaseHLLM

RUNS = re.compile(rb'[A-Za-z]+|[^A-Za-z]+')
START = (BOS,) * 6
SKIP_PARAMS = ((4, 0.15, 100), (4, 0.17, 100), (3, 0.075, 8), (3, 0.075, 8))
FORMAT = b"HL-LM-mix-4\0"
# Per-table KL pruning thresholds (nats/unit): ((word lex, word cls), (gap lex, gap cls)) and bytes.
GRAM_LAM = ((0.10, 0.25), (0.04, 0.06))
CHAR_LAM = 0.40
BAND_S, BAND_LB, BAND_B = 6, 8, 16
BAND_N = BAND_S * BAND_LB * BAND_B
GATE_DIM = 27
BYTE_SAMPLE = 1536
BAND_SAMPLE = 2000
MIXER_DIMS = (WORD_DIM, GAP_DIM, 2 * BYTE_DIM, COPY_TABLE_DIM, AN_DIM, GATE_DIM)


def _fit_band_table(obs, exp):
    """Estimate log calibration by probability, then repeat status, then burstiness."""
    # Pseudo-counts for probability, status and burstiness, in that order.
    prior, m1, m0 = 7.0, 20.0, 8.0
    global_obs = [0.0] * BAND_B
    global_exp = [0.0] * BAND_B
    for idx in range(BAND_N):
        b = idx % BAND_B
        global_obs[b] += obs[idx]
        global_exp[b] += exp[idx]
    global_ratio = [(global_obs[b] + prior) / (global_exp[b] + prior)
                    for b in range(BAND_B)]
    out = bytearray(BAND_N)
    for status in range(BAND_S):
        sb_obs = [0.0] * BAND_B
        sb_exp = [0.0] * BAND_B
        for level in range(BAND_LB):
            base = (status * BAND_LB + level) * BAND_B
            for b in range(BAND_B):
                sb_obs[b] += obs[base + b]
                sb_exp[b] += exp[base + b]
        sb_ratio = [(sb_obs[b] + m1 * global_ratio[b]) / (sb_exp[b] + m1)
                    for b in range(BAND_B)]
        for level in range(BAND_LB):
            base = (status * BAND_LB + level) * BAND_B
            for b in range(BAND_B):
                ratio = (obs[base + b] + m0 * sb_ratio[b]) / (exp[base + b] + m0)
                t = log(ratio) if ratio > 0 else 0.0
                q = 32.0 * t
                q = int(q + 0.5) if q >= 0 else -int(-q + 0.5)
                if q > 127:
                    q = 127
                elif q < -127:
                    q = -127
                out[base + b] = q & 255
    return bytes(out)


def _classes(sequences, first, size):
    """Cluster the square-root counts of frequent left and right neighbors."""
    width = 170
    rows = [Counter() for _ in range(size)]
    features = [min(i, 23) if i < first else i - first + 24 for i in range(size)]
    for seq in sequences:
        seq = [w for w in seq if w != SPACE]
        for a, b in zip(seq, seq[1:]):
            if a >= first and features[b] < width:
                rows[a][features[b]] += 1
            if b >= first and features[a] < width:
                rows[b][width + features[a]] += 1
    vectors = [[(j, sqrt(c)) for j, c in sorted(row.items())] for row in rows]
    ids = range(first, size)
    k = min(128, len(ids))
    top = k // 3
    step = max(1, (min(len(ids), 2000) - top) // max(k - top, 1))
    seeds = list(ids[:top]) + list(ids[top::step])[:k - top]
    centers = [[0.0] * (2 * width) for _ in seeds]
    for center, w in zip(centers, seeds):
        for j, v in vectors[w]:
            center[j] = v
    labels = list(range(size))
    for _ in range(6):
        for row in centers:
            norm = sqrt(sum(x * x for x in row)) or 1
            row[:] = [x / norm for x in row]
        sums = [[0.0] * (2 * width) for _ in centers]
        for w in ids:
            best = -1.0
            for i, center in enumerate(centers):
                dot = 0.0
                for j, v in vectors[w]:
                    dot += v * center[j]
                if dot > best:
                    best, label = dot, i
            labels[w] = first + label
            for j, v in vectors[w]:
                sums[label][j] += v
        centers = sums
    return labels


def _grams(seqs, first, code, gap, lam):
    """Build full Kneser-Ney tree and prune whole rows bottom-up with residual count transfer."""
    counts = Counter()
    for seq in seqs:
        h = START
        for w in seq:
            if (BOS < w < first) == gap:
                counts[h + (code[w],)] += 1
            if w != SPACE:
                h = h[1:] + (code[w],)
    levels = [None] * (len(START) + 1)
    for n in range(len(START), 0, -1):
        rows = defaultdict(dict)
        back = Counter()
        for key, c in counts.items():
            rows[key[:-1]][key[-1]] = c
            back[key[1:]] += 1
        levels[n] = dict(rows)
        counts = back
    total = sum(counts.values())
    prior = {w: c / total for (w,), c in counts.items()}

    stats = [None] * len(START)
    for n in range(1, len(START)):
        st = {}
        for h, row in levels[n].items():
            tot = 0
            resv = 0.0
            for c in row.values():
                tot += c
                resv += 0.78 if c == 1 else (1.15 if c == 2 else 1.4)
            inv_t = 1.0 / tot
            st[h] = (inv_t, resv * inv_t)
        stats[n] = st

    tables = {}
    res_add = {}
    for n in range(len(START), 0, -1):
        next_add = defaultdict(dict) if n > 1 else None
        for h, src_row in levels[n].items():
            add_row = res_add.get(h)
            res_row = ({w: c + add_row.get(w, 0) for w, c in src_row.items()}
                       if add_row else src_row)
            n_res = 0
            r_res = 0.0
            for r in res_row.values():
                n_res += r
                r_res += 0.78 if r == 1 else (1.15 if r == 2 else 1.4)
            inv_n = 1.0 / n_res
            esc_h = r_res * inv_n
            chain = []
            for k in range(1, n):
                anc = h[n - k:]
                arow = levels[k].get(anc)
                if arow is not None:
                    inv_t, esc = stats[k][anc]
                    chain.append((arow, inv_t, esc))
            kl_sum = 0.0
            l_seen = 0.0
            for w, r in res_row.items():
                d = 0.78 if r == 1 else (1.15 if r == 2 else 1.4)
                p = prior.get(w, 1e-12)
                for arow, inv_t, esc in chain:
                    ca = arow.get(w, 0)
                    if ca:
                        da = 0.78 if ca == 1 else (1.15 if ca == 2 else 1.4)
                        p = p * esc + (ca - da) * inv_t
                    else:
                        p = p * esc
                if p < 1e-12:
                    p = 1e-12
                q_w = (r - d) * inv_n + esc_h * p
                kl_sum += q_w * log(q_w / p)
                l_seen += p
            if l_seen < 1.0 and esc_h > 0.0:
                kl_sum += esc_h * (1.0 - l_seen) * log(esc_h)
            if n_res * kl_sum >= lam * (2.0 + len(res_row)):
                tables[h] = dict(sorted(res_row.items()))
            elif next_add is not None:
                parent = h[1:]
                for w, r in res_row.items():
                    if r > 1:
                        pd = next_add[parent]
                        pd[w] = pd.get(w, 0) + (r - 1)
        levels[n] = None
        res_add = next_add or {}
    return tables, prior


def _prune_cues(rows, totals, rates, limit):
    """Rank by absolute smoothed log lift, with a preference for well-supported pairs."""
    kept = {}
    for u, row in rows:
        total = totals[u] if totals is not None else sum(row.values())
        scores = []
        for w, n in row.items():
            if n >= 2:
                lift = log((n + 0.2) / (total * rates[w] + 0.2))
                if abs(lift) > 0.1:
                    scores.append((-abs(lift) * n**0.25, w))
        if scores:
            selected = sorted(w for _, w in sorted(scores)[:limit])
            kept[u, total] = {w: row[w] for w in selected}
    return kept


def _topics(seqs, first):
    """Estimate document lift from distinct stories, irrespective of repetitions."""
    pairs, df = defaultdict(Counter), Counter()
    for seq in seqs:
        words = sorted({w for w in seq if w >= first})
        df.update(words)
        for w in words:
            pairs[w].update(words)
    for w, row in pairs.items():
        del row[w]
    rates = {w: n / len(seqs) for w, n in sorted(df.items())}
    return rates, _prune_cues(sorted(pairs.items()), df, rates, 128)


def _recurrence(counts, documents, n_stories, first, size):
    """Smoothed excess repeats per story containing a word, relative to its rate."""
    burst = [0.0] * size
    for w in range(first, size):
        docs = documents[w]
        if not docs:
            continue
        rate = counts[w] / n_stories
        repeats = (counts[w] - docs + 2 + 4 * rate) / (docs + 10)
        burst[w] = log(repeats / (rate + 0.1))
    return burst


def _associations(seqs, alias, first, raw, near, far):
    """Count directed associations with words at distances near through far."""
    rows = [{} for _ in alias]
    for seq in seqs:
        h = [BOS] * far
        for token in seq:
            if token == SPACE:
                continue
            w = alias[token]
            if w >= first:
                for u in h[:far - near + 1]:
                    row = rows[u]
                    row[w] = row.get(w, 0) + 1
            h.append(w)
            del h[0]
    return _prune_cues(enumerate(rows), None, raw, 384)


def _fit_gap_aux(seqs, tokens, first):
    """Fit story-level separator burstiness and sentence/paragraph cadence lifts."""
    eos_ids = {i for i in range(SPACE, first) if tokens[i] and any(c in tokens[i] for c in b".!?")}
    nl_ids = {i for i in range(SPACE, first) if tokens[i] and b"\n" in tokens[i]}
    nnl_ids = {i for i in range(SPACE, first) if tokens[i] and b"\n\n" in tokens[i]}
    excl_ids = {i for i in range(SPACE, first) if tokens[i] and b"!" in tokens[i]}
    quest_ids = {i for i in range(SPACE, first) if tokens[i] and b"?" in tokens[i]}
    quote_ids = {i for i in range(SPACE, first) if tokens[i] and b'"' in tokens[i]}

    gap_counts = Counter()
    gap_docs = Counter()
    len_eos = [0] * 32
    len_tot = [0] * 32
    sent_nl = [0] * 16
    sent_eos = [0] * 16
    tot_eos = tot_nl = tot_nnl = tot_excl = tot_quest = tot_quote = tot_gaps = 0

    for seq in seqs:
        seen_gaps = set()
        w_since_eos = 0
        s_since_nl = 0
        for w in seq:
            if w >= first or w == UNK:
                w_since_eos += 1
            elif w >= SPACE:
                tot_gaps += 1
                if w > SPACE:
                    gap_counts[w] += 1
                    seen_gaps.add(w)
                b = min(31, w_since_eos)
                len_tot[b] += 1
                if w in quote_ids:
                    tot_quote += 1
                if w in excl_ids:
                    tot_excl += 1
                if w in quest_ids:
                    tot_quest += 1
                if w in eos_ids:
                    tot_eos += 1
                    len_eos[b] += 1
                    sb = min(15, s_since_nl)
                    sent_eos[sb] += 1
                    if w in nl_ids:
                        tot_nl += 1
                        sent_nl[sb] += 1
                        if w in nnl_ids:
                            tot_nnl += 1
                        s_since_nl = 0
                    else:
                        s_since_nl += 1
                    w_since_eos = 0
                elif w in nl_ids:
                    tot_nl += 1
                    if w in nnl_ids:
                        tot_nnl += 1
                    s_since_nl = 0
        gap_docs.update(seen_gaps)

    n_stories = max(len(seqs), 1)
    gap_burst = [0.0] * first
    for gid in range(SPACE + 1, first):
        d = gap_docs[gid]
        if d > 0:
            rate = gap_counts[gid] / n_stories
            rep = (gap_counts[gid] - d + 2 + 4 * rate) / (d + 10)
            gap_burst[gid] = log(rep / (rate + 0.1))

    base_eos = max(tot_eos / max(tot_gaps, 1), 1e-4)
    eos_len_lift = [
        log(((len_eos[b] + 20 * base_eos) / (len_tot[b] + 20)) / base_eos)
        for b in range(32)
    ]
    base_nl = max(tot_nl / max(tot_eos, 1), 1e-4)
    nl_sent_lift = [
        log(((sent_nl[b] + 15 * base_nl) / (sent_eos[b] + 15)) / base_nl)
        for b in range(16)
    ]
    bases = (
        base_nl,
        max(tot_nnl / max(tot_eos, 1), 1e-4),
        max(tot_excl / max(tot_eos, 1), 1e-4),
        max(tot_quest / max(tot_eos, 1), 1e-4),
        max(tot_quote / max(tot_eos, 1), 1e-4),
    )
    return gap_burst, eos_len_lift, nl_sent_lift, bases


def _fit_spectral(seqs, first, size, names):
    """Fit compact int8-quantized Centered Document SVD (R=64) and EM K=16 topics."""
    n_docs = len(seqs)
    V = size - first
    R = 64
    K = 16
    # The centrality vector occupies one column in addition to the R semantic axes.
    if n_docs <= R or V < 96:
        return None
    df = Counter()
    doc_cnts = []
    for seq in seqs:
        cnt = Counter()
        for w in seq:
            if w >= first and w not in names:
                cnt[w - first] += 1
        doc_cnts.append(cnt)
        df.update(cnt.keys())

    idf = [log((n_docs + 1.0) / (df[w] + 1.0)) for w in range(V)]
    # Quantize idf to uint16 (1e-3 resolution) so train & load match bit-for-bit
    idf_q = array('H', (min(65535, int(round(x * 1000.0))) for x in idf))
    idf_d = [q * 0.001 for q in idf_q]

    # Build L2-normalized TF-IDF CSR for SVD and sublinear-TF CSR for EM
    svd_ptr = array('i', [0])
    svd_w = array('i')
    svd_c = array('d')
    em_c = array('d')
    for cnt in doc_cnts:
        sq = sum((log1p(c) * idf_d[w]) ** 2 for w, c in cnt.items()) or 1.0
        inv = 1.0 / sqrt(sq)
        for wi, c in cnt.items():
            lc = log1p(c)
            svd_w.append(wi)
            svd_c.append(lc * idf_d[wi] * inv)
            em_c.append(lc)
        svd_ptr.append(len(svd_w))

    v0_q, v0_scale, v_q, v_scales = fit_doc_svd(n_docs, V, R, 9, svd_ptr, svd_w, svd_c)
    log_pi, em_lr_q = fit_em_topics(n_docs, V, K, 28, 150.0, svd_ptr, svd_w, em_c)
    return (R, K, bytes(idf_q), v0_q, v0_scale, v_q, v_scales, log_pi, em_lr_q)


def _fit(stories):
    runs = [RUNS.findall(story) for story in stories]
    freq = Counter(w for s in runs for w in s)
    # Quote parity belongs to the raw separator, even if its ID backs off to SPACE.
    toggles = bytearray(w.count(b'"') % 2 for story in runs for w in story)
    vocab = [w for w, n in freq.most_common() if n >= 2]
    tokens = [None, b'', b' '] + [w for w in vocab if not w.isalpha() and w != b' ']
    first = len(tokens)
    tokens += [w for w in vocab if w.isalpha()]
    ids = {w: i for i, w in enumerate(tokens)}
    seqs = [[ids.get(w, UNK if w.isalpha() else SPACE) for w in s] for s in runs]
    del runs
    groups = _classes(seqs, first, len(tokens))
    alias = list(range(len(tokens)))
    mid = Counter(w for s in seqs for p, w in zip(s, s[1:]) if p == SPACE)
    names = {i: freq[w] for i, w in enumerate(tokens) if i >= first and w.istitle() and w != b'I'
             and mid[i] >= 3 and 4 * mid[ids.get(w.lower(), -1)] <= mid[i]}
    if names:
        label = max(groups) + 1
        tag = min(names)
        for i in names:
            alias[i], groups[i] = tag, label

    slot_pack, name_pack, aodds_info, anchor_info = fit_discourse(
        seqs, tokens, first, groups, names, toggles
    )

    doc_rates, topics = _topics(seqs, first)
    counts, speech, documents = Counter(), Counter(), Counter()
    quote_changes = iter(toggles)
    skips = [defaultdict(Counter) for _ in SKIP_PARAMS]
    for seq in seqs:
        h, quoted = START, False
        counts.update(seq)
        documents.update({alias[w] for w in seq if w >= first})
        for w in seq:
            if quoted:
                speech[w] += 1
            quoted ^= bool(next(quote_changes))
            if w >= first:
                skips[0][h[-2]][w] += 1
                skips[1][h[-3]][w] += 1
                skips[2][h[-3], h[-1]][w] += 1
                skips[3][groups[h[-3]], groups[h[-1]]][w] += 1
            if w != SPACE:
                h = h[1:] + (w,)
    for i, table in enumerate(skips):
        floor = SKIP_PARAMS[i][0]
        skips[i] = {h: {w: n for w, n in sorted(r.items()) if n >= floor}
                    for h, r in sorted(table.items()) if max(r.values()) >= floor}
    share = sum(speech.values()) / max(sum(counts.values()), 1)
    if names:
        counts[tag] = sum(names.values())
        speech[tag] = sum(speech[i] for i in names)
    burst = _recurrence(counts, documents, len(seqs), first, len(tokens))
    q = min(0.999, max(0.001, share))
    register = [[log(((speech[w] if inside else counts[w] - speech[w]) + 5 * p) / ((counts[w] + 5) * p))
                 for w in range(len(tokens))] for inside, p in enumerate((1 - q, q))]
    models = []
    for gap, active in enumerate((range(first, len(tokens)), range(SPACE, first))):
        lam_lex, lam_cls = GRAM_LAM[gap]
        lex, uni = _grams(seqs, first, alias, gap, lam_lex)
        cls, prior = _grams(seqs, first, groups, gap, lam_cls)
        marg = Counter()
        for w in active:
            marg[groups[w]] += uni.get(w, 0)
        ratios = [(c, prior[c], p) for c, p in marg.items() if p]
        norm = sum(counts[w] for w in active if alias[w] == w) or 1
        raw = {w: counts[w] / norm for w in active}
        power, style = (0.83, 0.92) if gap else (0.73, 0.34)
        bases = [[uni.get(w, 0.0)**power * exp(style * reg[w]) for w in active]
                 for reg in register]
        if gap:
            bases[1] = [v * raw[w]**0.10 for w, v in zip(active, bases[1])]
        models.append((active.start, lex, cls, uni, ratios, raw, bases))

    raw = models[0][5]
    bands = [_associations(seqs, alias, first, raw, near, far) for near, far in ((4, 10), (11, 40))]
    gap_aux = _fit_gap_aux(seqs, tokens, first)
    spectral = _fit_spectral(seqs, first, len(tokens), names)
    nbr = _neighbors(seqs, alias, first, len(tokens), NB_K)

    chars = defaultdict(dict)
    for s in stories:
        h = b''
        for b in s:
            for j in range(len(h), -1, -1):
                row = chars[h[-j:] if j else b'']
                row[b] = row.get(b, 0) + 1
                if row[b] > 1:
                    break
            h = (h + bytes([b]))[-8:]
    levels = [{} for _ in range(9)]
    for h, row in chars.items():
        levels[len(h)][h] = row
    del chars
    d_char = 1.5
    cstats = [None] * 8
    for n in range(8):
        st = {}
        for h, row in levels[n].items():
            tot = sum(row.values())
            w = len(row)
            inv_d = 1.0 / (tot + d_char * w)
            st[h] = (inv_d, d_char * w * inv_d)
        cstats[n] = st
    row0 = levels[0].get(b'', {})
    if row0:
        inv0, esc0 = cstats[0][b'']
        p0 = [row0.get(b, 0) * inv0 + esc0 * (1.0 / 256.0) for b in range(256)]
    else:
        p0 = [1.0 / 256.0] * 256
    byte_table = {}
    res_add = {}
    for n in range(8, 0, -1):
        next_add = defaultdict(dict)
        for h, src_row in levels[n].items():
            add_row = res_add.get(h)
            res_row = ({b: c + add_row.get(b, 0) for b, c in src_row.items()}
                       if add_row else src_row)
            n_res = sum(res_row.values())
            w_res = len(res_row)
            inv_d = 1.0 / (n_res + d_char * w_res)
            esc_h = d_char * w_res * inv_d
            chain = []
            for k in range(1, n):
                anc = h[n - k:]
                arow = levels[k].get(anc)
                if arow is not None:
                    inv_dk, esck = cstats[k][anc]
                    chain.append((arow, inv_dk, esck))
            kl_sum = 0.0
            l_seen = 0.0
            for b, r in res_row.items():
                p = p0[b]
                for arow, inv_dk, esck in chain:
                    ca = arow.get(b, 0)
                    p = p * esck + (ca * inv_dk if ca else 0.0)
                if p < 1e-11:
                    p = 1e-11
                q_b = r * inv_d + esc_h * p
                kl_sum += q_b * log(q_b / p)
                l_seen += p
            if l_seen < 1.0 and esc_h > 0.0:
                kl_sum += esc_h * (1.0 - l_seen) * log(esc_h)
            if n_res * kl_sum >= CHAR_LAM * (2.0 + w_res):
                byte_table[h] = dict(sorted(res_row.items()))
            else:
                parent = h[1:]
                for b, r in res_row.items():
                    if r > 1:
                        pd = next_add[parent]
                        pd[b] = pd.get(b, 0) + (r - 1)
        levels[n] = None
        res_add = next_add
    if row0:
        add0 = res_add.get(b'')
        byte_table[b''] = ({b: c + add0.get(b, 0) for b, c in sorted(row0.items())}
                           if add0 else dict(sorted(row0.items())))
    tables = [topics, *bands, *skips]
    return (tokens, groups, alias, names, register, burst, doc_rates, gap_aux, spectral,
            slot_pack, name_pack, nbr, aodds_info, anchor_info, tables, models, byte_table)


class HLLM(BaseHLLM):
    """Calibrate word, separator, and byte distributions from held-out training prefixes."""

    def train(self, stories):
        """Fit mixers on pilot holdouts. Rebuild the count tables on every training story."""
        order = list(stories)
        Random(71231).shuffle(order)
        split = len(order) * 4 // 5
        run_end = split + min(1400, len(order) // 10)
        byte_end = run_end + min(BYTE_SAMPLE, len(order) // 10)
        mixers = None
        if run_end > split and len(order) >= 64:
            pilot = HLLM()
            pilot._install(_fit(order[:split]))
            pilot.rng = Random(42)
            word, gap = pilot._fit_runs(order[split:run_end])
            pilot._install(pilot.state, (word, gap, pilot.byte_mixer, pilot.copy_table,
                                         pilot.analogy_w, pilot.gate, pilot.band_payload))
            byte_mixer, copy_table, events = pilot._fit_bytes(order[run_end:byte_end])
            analogy = _fit_analogy(events)
            mixers = pilot.word_mixer, pilot.gap_mixer, byte_mixer, copy_table, analogy
            # Fit repeat gate with analogy active (matching inference order),
            # then fit the probability band table on the remaining held-out slice.
            band = bytes(BAND_N)
            pilot._install(pilot.state, (*mixers, pilot.gate, band))
            gate_end = min(run_end + 768, len(order))
            gate = pilot._calibrate_words(order[run_end:gate_end], band=False)
            band_start = max(gate_end, byte_end)
            if band_start < len(order):
                pilot._install(pilot.state, (*mixers, gate, band))
                band = pilot._calibrate_words(order[band_start:band_start + BAND_SAMPLE], band=True)
            mixers = (*mixers, gate, band)
            del pilot
        self._saved_blobs = None
        self._install(_fit(stories), mixers)

    def _calibrate_words(self, stories, band):
        """Calibrate complete words held out of the pilot counts and word mixer.

        Score at the previous run boundary before matching the supervised
        word to a bin. Unknown words and pooled name spellings are excluded
        from both numerator and denominator.
        """
        self.learning_gate = not band
        self.learning_band = band
        rows = []
        offsets = array('d')
        observed = array('d', [0.0]) * BAND_N
        for story in stories:
            self.reset()
            for run in RUNS.findall(story):
                target = self.ids.get(run, UNK)
                if target >= self.first_word and target not in self.names:
                    self.gate_row = None
                    *_, prev, history, quote = self._next_run()
                    j = target - self.first_word
                    if band:
                        observed[self.band_indices[j]] += 1
                    elif self.gate_row is not None:
                        features, logit = self.gate_row
                        sign = 1.0 if self.seen_fold[j] else -1.0
                        rows.append([sign * x for x in features])
                        offsets.append(sign * logit)
                else:
                    prev, history, quote = self._boundary()
                self._commit(prev, history, quote)
                self.prefix = run
                self.following = None
        self.learning_gate = self.learning_band = False
        if band:
            return _fit_band_table(observed, self.band_expected)
        if not rows:
            return array('d', [0.0]) * GATE_DIM
        return solve_logistic(rows, GATE_DIM, 100.0, offsets)

    def _install_calibration(self, gate, band, tokens, first):
        self.gate = gate
        self.has_gate = any(gate)
        self.has_band = any(band)
        self.learning_gate = self.learning_band = False
        self.band_weights = array('d', (exp((v if v < 128 else v - 256) / 32.) for v in band))
        self.band_expected = array('d', [0.0]) * BAND_N
        self.band_indices = array('i', [0]) * (len(tokens) - first)
        self.is_name = bytearray(w in self.names for w in range(first, len(tokens)))
        bursts = sorted(b for j, b in enumerate(self.burst[first:]) if not self.is_name[j])
        cuts = [bursts[len(bursts) * k // BAND_LB] for k in range(1, BAND_LB)] if bursts else []
        self.burst_bin = bytearray(bisect_right(cuts, v) for v in self.burst[first:])

    def _fit_runs(self, stories):
        """Sample negatives for each known run before committing the run."""
        words, gaps = [], []
        for story in stories:
            self.reset()
            for run in RUNS.findall(story):
                gap = self.prefix.isalpha()
                target = self.alias[self.ids.get(run, UNK)]
                if target and gap != run.isalpha():
                    self.contrasts = gaps if gap else words
                    *_, w, h, q = self._next_run(target)
                else:
                    w, h, q = self._boundary()
                self._commit(w, h, q)
                self.prefix = run
                self.following = None
        return fit_logistic(words, WORD_DIM, ridge=80.0), fit_logistic(gaps, GAP_DIM, ridge=60.0)

    def _fit_bytes(self, stories):
        """Calibrate byte mixing, copy mixture, and analogy events on a disjoint slice."""
        self.byte_rows = ([], [])
        self.copy_fit = []
        self.an_events = []
        first_word = self.models[0][0]
        for story in stories:
            self.reset()
            for match in RUNS.finditer(story):
                token = match[0]
                word = token.isalpha()
                target = self.alias[self.ids.get(token, UNK)] if word else -1
                for i, byte in enumerate(token):
                    if word and i == 0:
                        self.an_target = target if target >= first_word else -1
                    self._predict(byte)
                    self.update(byte)
                    if word and i == 0:
                        self.an_target = -1
        events = self.an_events
        self.an_events = None
        self.an_target = -1
        gap_rows, word_rows = self.byte_rows
        byte_mixer = (fit_logistic(gap_rows, BYTE_DIM, ridge=60.0)
                      + fit_logistic(word_rows, BYTE_DIM, ridge=60.0))
        self.byte_rows = None
        copy_table = _fit_copy_table(self.copy_fit)
        self.copy_fit = None
        return byte_mixer, copy_table, events

    def _record_copy(self, token):
        """Store one calibration observation for the copy mixture at a completed word."""
        pending = self.copy_pending
        if pending is None or self.copy_fit is None:
            return
        bucket, cands, weights, factor, recent, total, first = pending
        mass = 0.0
        tid = self.ids.get(token)
        if tid is not None and tid >= first:
            mass += weights[tid - first] * factor[self.groups[tid]]
        for tok, v in recent:
            if tok == token:
                mass += v
        p = mass / total if total > 0 else 0.0
        q0 = q1 = 0.0
        for slot, share, raw in cands:
            if raw == token:
                if slot == 0:
                    q0 += share
                else:
                    q1 += share
        if p == 0.0 and q0 == 0.0 and q1 == 0.0:
            return
        self.copy_fit.append((bucket, p, q0, q1))

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        *meta, tables, models, chars = self.state
        saved = getattr(self, "_saved_blobs", None)
        if saved is not None:
            lex_blob, cls_blob, char_blob, cue_blob = saved
        else:
            cue_blob = (tables.blob if isinstance(tables, PackedCueBundle)
                        else pack_cue_bundle(tables))
            lex_blob = pack_levels((models[0][1], models[1][1]), len(START), 8, is_bytes=False)
            cls_blob = pack_levels((models[0][2], models[1][2]), len(START), 8, is_bytes=False)
            char_blob = pack_levels((chars,), 8, 16, is_bytes=True)
        model_meta = [(first, *rest) for first, _, _, *rest in models]
        mixers = (self.word_mixer, self.gap_mixer, self.byte_mixer,
                  self.copy_table, self.analogy_w, self.gate, self.band_payload)
        payload = pickle.dumps(
            (mixers, *meta, cue_blob, model_meta, lex_blob, cls_blob, char_blob),
            protocol=5,
        )
        path.write_bytes(FORMAT + lzma.compress(payload, preset=6))

    @classmethod
    def load(cls, path):
        """Only load trusted local artifacts. The payload uses pickle."""
        raw = path.read_bytes()
        if not raw.startswith(FORMAT):
            raise ValueError("Incompatible artifact. Run scripts/generate.py with --retrain.")
        model = cls()
        (mixers, *meta, cue_blob, model_meta,
         lex_blob, cls_blob, char_blob) = pickle.loads(lzma.decompress(raw[len(FORMAT):]))
        lex0, lex1 = load_levels(lex_blob)
        cls0, cls1 = load_levels(cls_blob)
        (chars,) = load_levels(char_blob)
        models = [
            (model_meta[0][0], lex0, cls0, *model_meta[0][1:]),
            (model_meta[1][0], lex1, cls1, *model_meta[1][1:]),
        ]
        model._saved_blobs = (lex_blob, cls_blob, char_blob, cue_blob)
        model._install((*meta, PackedCueBundle(cue_blob), models, chars), mixers)
        return model

    def _install(self, state, mixers=None):
        """Build identical in-memory indexes after training and after loading."""
        if mixers is None:
            mixers = [array('d', [0.0]) * n for n in MIXER_DIMS] + [bytes(BAND_N)]
        if tuple(map(len, mixers)) != (*MIXER_DIMS, BAND_N):
            raise ValueError("Incompatible mixer sizes. Retrain the model.")
        (self.word_mixer, self.gap_mixer, self.byte_mixer,
         self.copy_table, self.analogy_w, gate, band) = mixers
        self.band_payload = band
        # The current, unfinished run determines which byte mixer is available.
        self.byte_coefs = (self.byte_mixer[:BYTE_DIM], self.byte_mixer[BYTE_DIM:])
        self.copy_active = any(v != 0.0 for v in self.copy_table)
        self.copy_fit = None
        self.copy_pending = None
        lam = self.analogy_w
        self.an_j_on = (
            any(lam[a] > 0.0 for a in range(12)),
            any(lam[a] > 0.0 for a in range(12, AN_LAM)),
        )
        self.an_graft_on = self.an_j_on[0] or self.an_j_on[1]
        self.an_smooth_on = any(lam[a] > 0.0 for a in range(AN_LAM, AN_DIM))
        self.class_mix = self.word_mixer[44:50]
        self.lex_mix = self.word_mixer[50:65]
        self.repeat_mix = self.word_mixer[65:89]
        self.skip_mix = self.word_mixer[89:96]
        self.name_mix = self.word_mixer[96:101]
        self.spectral_mix = self.word_mixer[101:111]
        self.slot_mix = self.word_mixer[SLOT_START:ENTITY_START]
        self.entity_mix = self.word_mixer[ENTITY_START:NAME_START]
        self.name_slot_mix = self.word_mixer[NAME_START:COPY_START]
        self.copy_mix = self.word_mixer[COPY_START:ODDS_START]
        self.slot_active = bool(any(self.slot_mix))
        self.entity_active = bool(any(self.entity_mix))
        self.name_slot_active = bool(any(self.name_slot_mix))
        self.odds_mix = self.word_mixer[ODDS_START:INDUCED_START]
        self.anchor_mix = self.word_mixer[INDUCED_START:WORD_DIM]
        self.state = state
        (tokens, self.groups, self.alias, names, self.register, self.burst,
         doc_rates, gap_aux, spectral, slot_pack, name_pack, nbr, aodds_info, anchor_info, tables, models, self.chars) = state
        topics, near, far, *skips = tables.unpack() if isinstance(tables, PackedCueBundle) else tables
        self.ids = {w: i for i, w in enumerate(tokens)}
        total = sum(names.values())
        self.class_count = max(self.groups) + 1
        self.names = {w: c / total for w, c in names.items()}
        self.tag = min(names, default=UNK)
        self.models = []

        # Separator symbol flags: (stop, comma, line, quote, question, shout, apos, dbl_line)
        self.symbols = [None, None]
        for token in tokens[SPACE:models[0][0]]:
            self.symbols.append((
                any(b in token for b in b'.!?'), b',' in token, b'\n' in token,
                b'"' in token, b'?' in token, b'!' in token, b"'" in token,
                b'\n\n' in token,
            ))
        self.separator_flags = bytearray(2)
        for symbols in self.symbols[2:]:
            self.separator_flags.append(sum(v << i for i, v in enumerate(symbols)))
        self.gap_burst, self.eos_len_lift, self.nl_sent_lift, g_bases = gap_aux
        self.base_nl, self.base_nnl, self.base_excl, self.base_quest, self.base_quote = g_bases

        self.other_case = [self.ids.get(w.lower() if w.istitle() else w.title(), UNK)
                           if w else UNK for w in tokens]
        first_word = models[0][0]
        self.first_word = first_word
        self.name_list = [(w - first_word, p) for w, p in self.names.items()]
        self.name_id_by_bytes = {tokens[w]: w for w in self.names}

        # Decode slot anchor class log-odds tables and name-status parameters.
        slot_classes, anchor_rows, slot_bytes = slot_pack
        self.slot_classes = slot_classes
        lifts = array('d')
        offsets = array('i')
        off = 0
        for nv in anchor_rows:
            offsets.append(off)
            for i in range(nv * slot_classes):
                bv = slot_bytes[off + i]
                if bv >= 128:
                    bv -= 256
                lifts.append(bv * 0.025)
            off += nv * slot_classes
        self.slot_offsets = offsets
        self.slot_lift_flat = lifts
        theta_flat, delta = name_pack
        self.name_theta = [tuple(theta_flat[c * NAME_STATUSES:(c + 1) * NAME_STATUSES])
                           for c in range(NAME_CONTEXTS)]
        self.name_delta = list(delta)
        self.lower_to_ids = defaultdict(list)
        self.id_to_lower = [b''] * len(tokens)
        for i in range(first_word, len(tokens)):
            lw = tokens[i].lower()
            self.id_to_lower[i] = lw
            self.lower_to_ids[lw].append(i)
        self.lower_to_ids = dict(self.lower_to_ids)
        self._install_calibration(gate, self.band_payload, tokens, first_word)

        install_neighbours(self, tokens, first_word, nbr)
        if aodds_info is not None:
            c0, c1, raw = aodds_info
            self.aodds_cuts = (c0, c1)
            arr = array('b')
            arr.frombytes(raw)
            self.aodds_log = array('d', (q / 20.0 for q in arr))
            self.aodds_V = len(self.aodds_log) // AODDS_ROWS
            # Four fixed transforms of the same signed byte.
            self.odds_q = arr
            self.odds_scale = array('d')
            b0, b1, b2, b3 = self.odds_mix
            for rep in (0, 1):
                for speech in (0, 1):
                    for q in range(-128, 128):
                        a = q / 20.0
                        adj = b0 * a + b1 * (a * rep) + b2 * (a * speech) + b3 * (a * rep * speech)
                        self.odds_scale.append(exp(max(-6.0, min(6.0, adj))))
        else:
            self.aodds_cuts = ((0, 0), (0, 0))
            self.aodds_log = array('d')
            self.aodds_V = 0
        self._install_anchor_tables(anchor_info, tokens, first_word)

        self.masc_cue = {self.ids[w] for w in MASC_CUES if w in self.ids}
        self.fem_cue = {self.ids[w] for w in FEM_CUES if w in self.ids}
        self.plur_cue = {self.ids[w] for w in PLUR_CUES if w in self.ids}
        self.masc_pro = {self.ids[w] for w in MASC_PRO if w in self.ids}
        self.fem_pro = {self.ids[w] for w in FEM_PRO if w in self.ids}
        self.plur_pro = {self.ids[w] for w in PLUR_PRO if w in self.ids}

        # Unpack compact int8 spectral tables (Doc SVD R=64 + EM K=16)
        if spectral is not None:
            R, K, idf_bytes, v0_q, v0_scale, v_q, v_scales, log_pi, em_lr_q = spectral
            V = len(tokens) - first_word
            idf_q = array('H')
            idf_q.frombytes(idf_bytes)
            self.doc_R = R
            self.doc_idf = array('d', (q * 0.001 for q in idf_q))
            v0_arr = array('f', [0.0]) * V
            for j in range(V):
                bv = v0_q[j]
                if bv >= 128:
                    bv -= 256
                v0_arr[j] = bv * v0_scale
            self.doc_v0 = v0_arr
            V_proj = array('d', [0.0]) * (V * R)
            tiled = ((V + 15) // 16) * 16
            V_score = array('f', [0.0]) * (tiled * R)
            for r in range(R):
                sc = v_scales[r]
                roff = r * V
                for j in range(V):
                    bv = v_q[roff + j]
                    if bv >= 128:
                        bv -= 256
                    V_proj[j * R + r] = bv * sc
            tau2 = 0.02 * 0.02
            for j in range(V):
                off = j * R
                nrm2 = 0.0
                for r in range(R):
                    val = V_proj[off + r]
                    nrm2 += val * val
                inv = 1.0 / sqrt(nrm2 + tau2)
                for r in range(R):
                    V_score[(j // 16 * R + r) * 16 + j % 16] = V_proj[off + r] * inv
            self.doc_V_proj = V_proj
            self.doc_V_score = V_score
            self.doc_dots = array('d', [0.0]) * tiled
            self.em_mixes = array('d', [0.0]) * tiled

            self.em_K = K
            self.em_log_pi = list(log_pi)
            # Story updates read one word. Projection reads whole rows across words.
            em_lr = array('d', [0.0]) * (V * K)
            em_rat = array('f', [0.0]) * (tiled * K)
            inv_q = 6.0 / 127.0
            for k in range(K):
                koff = k * V
                for j in range(V):
                    bv = em_lr_q[koff + j]
                    if bv >= 128:
                        bv -= 256
                    val = bv * inv_q
                    em_lr[j * K + k] = val
                    em_rat[(j // 16 * K + k) * 16 + j % 16] = exp(val)
            self.em_log_ratio = em_lr
            self.em_ratios = em_rat
            self.doc_ug = array('d', [0.0]) * R
            self.doc_ul = array('d', [0.0]) * R
            self.em_ps = array('d', [0.0]) * K
            self.em_act_k = array('i', [0]) * K
            self.em_act_p = array('d', [0.0]) * K
        else:
            self.doc_R = 0
            self.em_K = 0
            self.doc_V_proj = array('d', [0.0])
            self.doc_vec = array('d', [0.0])
            self.loc_vec = array('d', [0.0])
            self.em_log_ratio = array('d', [0.0])
            self.em_logp = array('d', [0.0])

        for first, lex, cls, uni, ratios, raw, bases in models:
            index = defaultdict(list)
            pairs = []
            for j in range(len(bases[0])):
                token = tokens[first + j]
                pairs.append((token[0], self.groups[first + j]))
                index[token[0]].append((token, j, self.groups[first + j]))
            decay = self.burst.copy()
            if first != SPACE:
                self.specificity = [0.0] * len(tokens)
                bases = [row.copy() for row in bases]
                self.prior_features = [[None] * len(tokens) for _ in range(2)]
                beta = self.word_mixer[32:44]
                for w in uni:
                    if w < first:
                        continue
                    r, u = log(100 * raw[w]), log(100 * uni[w])
                    self.specificity[w] = r - u
                    b = self.burst[w]
                    variant = log((raw.get(self.other_case[w], 0) + 1e-6) / (raw[w] + 1e-6))
                    decay[w] = (0.2 - beta[10]) * b - beta[11] * r
                    for q, row in enumerate(bases):
                        reg = self.register[q][w]
                        values = prior_features(r, u, b, reg, tokens[w].istitle(), variant)
                        self.prior_features[q][w] = values
                        row[w - first] *= exp(sum(a * x for a, x in zip(beta, values)))
            bases, pairs, uni = columns(bases, pairs, uni, first, decay)
            self.models.append((first, lex, cls, uni, ratios, bases, pairs, dict(index),
                                index_rows(lex), index_rows(cls)))
        first, raw = models[0][0], models[0][5]
        self.log_freq = array('d', [0.0]) * first
        self.log_freq.extend(log(100 * raw[w]) for w in range(first, len(tokens)))
        self.specificity = array('d', self.specificity)
        self.topics = cue_rows(topics, doc_rates, len(tokens), document=True)
        self.near = cue_rows(near, raw, len(tokens))
        self.far = cue_rows(far, raw, len(tokens))
        self.skips = []
        for table, (_, power, prior) in zip(skips, SKIP_PARAMS):
            factors = {}
            for h, row in table.items():
                scale = sum(row.values()) + prior
                factors[h] = [(w, power * log(1 + n / (scale * raw[w])))
                              for w, n in row.items()]
            self.skips.append(factors)
        self.reset()

    def _install_anchor_tables(self, anchor_info, tokens, first_word):
        """Build compact class-slot maps, per-token cue arrays and decoded anchor lifts."""
        slots, mapping, K = _class_slots(self.groups, first_word, len(self.groups))
        self.K = K
        self.induced_classes = array('i', slots)
        self.class_slot = mapping
        if anchor_info is not None:
            nvals, tables = anchor_info
            self.anchor_nvals = tuple(nvals)
            offs = array('i')
            flat = array('d')
            row = 0
            for nv, tbl in zip(nvals, tables):
                offs.append(row)
                arr = array('b')
                arr.frombytes(tbl)
                flat.extend(q / 20.0 for q in arr)
                row += nv
            self.anchor_offsets = offs
            self.anchor_lifts = flat
        else:
            self.anchor_nvals = ()
            self.anchor_offsets = array('i')
            self.anchor_lifts = array('d')
        sym, pron, gender, say = _token_tables(tokens)
        self.token_cls = slot_classes_for_tokens(sym, first_word, self.groups, self.slot_classes)
        self.a_pron_tok = pron
        self.a_gender_tok = gender
        self.a_say_tok = say
        self.a_slots_tok = array('h', (mapping[self.groups[w]] if w >= first_word else K
                                       for w in range(len(tokens))))

    def reset(self):
        """Every story starts with an empty cache and the same prior over channels."""
        self.projected_at = -1
        self.history = START
        self.past = (BOS,) * 40
        self.quoted = False
        self.count = {}
        self.bigram = defaultdict(dict)
        self.trigram = defaultdict(dict)
        self.skip2 = defaultdict(dict)
        self.lower_bigram = defaultdict(dict)
        self.last_lower = b''
        self.masc_ev = self.fem_ev = self.plur_ev = 0.0
        self.oov_mentions = {}
        self.seen = array('i', [-1]) * len(self.groups)
        self.seen_fold = bytearray(len(self.tok_alias))
        self.word_status = bytearray(len(self.tok_alias))
        self.rep_rate = self.last_rep = 0.0
        self.mentions = {}
        self.topic = array('d', [0.0]) * len(self.groups)
        self.peaks = array('d', [0.0]) * len(self.groups)
        self.position = self.stop = self.pause = 0
        self.sents_since_nl = 0
        self.words_in_quote = 0
        self.nl_eos_seen = 0
        self.nnl_seen = 0
        self.last_eos = -1
        self.last_seen_eos = {}
        self.style = [0] * 8
        self.delimiters = [0] * len(self.symbols)
        self.separators = defaultdict(dict)
        if self.doc_R > 0:
            self.doc_vec = array('d', [0.0]) * self.doc_R
            self.loc_vec = array('d', [0.0]) * self.doc_R
        if self.em_K > 0:
            self.em_logp = array('d', self.em_log_pi)
        self.em_n = 0
        self.prefix = self.suffix = b''
        self.pool = []
        self.local = {}
        self.following = self.forecast = None
        self.escape = 0.2
        self.byte_buffers = byte_buffers()
        self.advantage = self.confidence = 0.0
        self.a_para_pos = 0
        self.a_comma_pos = -1
        self.a_say_pos = -1
        self.a_quote_pos = -1
        self.a_last_eos_kind = 0
        self.a_pron = 0
        self.a_lead = 0
        self.a_sent_first = self.K
        self.a_para_first = self.K
        self.a_after_comma = self.K
        self.a_before_comma = self.K
        self.a_after_say = self.K
        self.a_before_say = self.K
        self.a_prev_cls = self.K
        self.a_after_qopen = self.K
        self.a_after_qclose = self.K
        self.a_before_eos = self.K
        self.a_qpend = 0
        self.a_comma_pending = False
        self.a_say_pending = False
        self.a_para_quotes = 0
        # Entity status and discourse slot anchors (causal per-story state).
        self.name_recent = []
        self.hero = b''
        self.s_hist1 = 0
        self.s_cur = self.s_prev_opener = self.s_second = self.s_last_prev = 0
        self.s_after_comma = 0
        self.s_first_quote = 0
        self.s_para = 0
        self.s_awaiting = True
        self.s_comma_pending = self.s_quote_pending = self.s_second_pending = False
        self.s_para_pending = True
        self.s_age = self.s_sent_in_para = self.s_para_index = 0
        self.s_quote_was = False
        self.s_followed = {}
        self.s_eos = 0
        self.s_word_sent = {}

        self.copy_hist = []
        self.copy_prev = []
        self.copy_last = []
        self.copy_index = {}
        self.copy_raw = []
        self.copy_sep = []
        self.copy_last_sep = b''
        self.copy_ctx = None
        self.copy_feat = {}
        self.copy_pending = None
        self.an_target = -1

    def _slot_push(self, tid, word, quote_after):
        """Advance discourse slot state after committing one token (SPACE excluded)."""
        hist1 = self.s_hist1
        if hist1:
            self.s_followed[hist1] = tid
        if quote_after and not self.s_quote_was:
            self.s_quote_pending = True
        elif self.s_quote_pending and word:
            self.s_first_quote = tid
            self.s_quote_pending = False
        self.s_quote_was = quote_after
        if self.s_comma_pending:
            self.s_after_comma = tid
            self.s_comma_pending = False
        end = com = nl = False
        if not word and tid < self.first_word:
            sym = self.symbols[tid]
            if sym is not None:
                end, com, nl = sym[0], sym[1], sym[2]
        if com:
            self.s_comma_pending = True
        if self.s_second_pending and word:
            self.s_second = tid
            self.s_second_pending = False
        if self.s_awaiting and word:
            self.s_prev_opener = self.s_cur
            self.s_cur = tid
            self.s_awaiting = False
            self.s_age = 0
            self.s_second = 0
            self.s_second_pending = True
            self.s_after_comma = 0
            if self.s_sent_in_para < 3:
                self.s_sent_in_para += 1
            if self.s_para_pending:
                self.s_para = tid
                self.s_para_pending = False
        else:
            self.s_age += 1
        if end:
            self.s_awaiting = True
            self.s_last_prev = hist1
            self.s_eos += 1
        if nl:
            self.s_para_pending = True
            self.s_sent_in_para = 0
            if self.s_para_index < 3:
                self.s_para_index += 1
        self.s_hist1 = tid

    def _slot_query(self, prev, speech):
        """Effective slot features for the next word (pending non-space gap overlaid)."""
        pending = prev if SPACE < prev < self.first_word else 0
        hist1 = self.s_hist1
        awaiting = self.s_awaiting
        age = self.s_age
        cur = self.s_cur
        prev_op = self.s_prev_opener
        second = self.s_second
        last_prev = self.s_last_prev
        after_comma = self.s_after_comma
        first_quote = self.s_first_quote
        para = self.s_para
        sent_in_para = self.s_sent_in_para
        para_index = self.s_para_index
        comma_pending = self.s_comma_pending
        eos = self.s_eos
        quote = int(speech)
        if pending:
            # The pending gap has not yet gone through _slot_push.
            end, _, nl = self.symbols[pending][:3]
            if comma_pending:
                after_comma = pending
            age += 1
            if end:
                awaiting = True
                last_prev = hist1
                eos += 1
            if nl:
                sent_in_para = 0
                if para_index < 3:
                    para_index += 1
        age_raw = 0 if awaiting else age
        if pending:
            foll = pending if hist1 == pending else self.s_followed.get(pending, 0)
        else:
            foll = self.s_followed.get(hist1, 0)
        tc = self.token_cls
        none_c = self.slot_classes + 4
        aq = (2 if awaiting else 0) + quote
        age_b = age_raw // 2
        if age_b > 5:
            age_b = 5
        cur_c = tc[cur] if cur else none_c
        prev_c = tc[prev_op] if prev_op else none_c
        second_c = tc[second] if second else none_c
        last_c = tc[last_prev] if last_prev else none_c
        after_c = tc[after_comma] if after_comma else none_c
        fq_c = tc[first_quote] if first_quote else none_c
        para_c = tc[para] if para else none_c
        follow_c = tc[foll] if foll else none_c
        sp = sent_in_para if sent_in_para < 3 else 3
        pi = para_index if para_index < 3 else 3
        sent_para = (sp * 4 + pi) * 2 + (1 if awaiting else 0)
        n_recent = len(self.name_recent)
        n_names = n_recent if n_recent < 4 else 4
        return Slot(aq, age_b, cur_c, prev_c, second_c, last_c, after_c, fq_c, para_c, follow_c,
                    sent_para, n_names, age_raw, int(awaiting), quote, sent_in_para,
                    n_recent, foll, eos)

    def _boundary(self):
        gap = self.prefix.isalpha()
        prev = self.ids.get(self.prefix, UNK if gap else SPACE)
        if prev == UNK and self.prefix.istitle():
            prev = self.tag
        h = self.history if prev == SPACE else self.history[1:] + (prev,)
        return prev, h, self.quoted ^ bool(self.prefix.count(b'"') % 2)

    _next_run = next_run
    _collect = collect_word

    def predict(self):
        """Share next-byte mass between longer tokens and possible run endings."""
        if self.forecast is not None:
            return self.forecast[0][:]
        return self._predict(-1)

    def _predict(self, observed):
        run, end = run_mass(self.pool, len(self.prefix))
        if end:
            starts = self._next_run()[0]
            scale = end / (sum(starts) or 1.0)
            for b, v in enumerate(starts):
                if v:
                    run[b] = run.get(b, 0.0) + scale * v
        return mix_bytes(self, run, end, observed)

    def update(self, byte):
        if self.forecast is None:
            self.predict()
        _, share = self.forecast
        base, char, probs, _, _ = self.byte_buffers
        score = log(probs[byte])
        self.advantage = 0.92 * self.advantage + 0.08 * (log(base[byte]) - score)
        self.confidence = 0.97 * self.confidence + 0.03 * score
        self.escape = 0.999 * (share * char[byte] / probs[byte]) + 0.0001
        for n in range(2, len(self.suffix) + 1):
            row = self.local.setdefault(self.suffix[-n:], {})
            row[byte] = row.get(byte, 0) + 1
        piece = bytes([byte])
        self.suffix = (self.suffix + piece)[-9:]
        if not self.prefix or self.prefix.isalpha() != piece.isalpha():
            _, weights, index, factor, recent, w, h, q = self._next_run()
            self._commit(w, h, q)
            self.pool = start_pool(index.get(byte, []), weights, factor)
            self.pool.extend((tok, v) for tok, v in recent if tok[0] == byte)
            self.prefix = b''
        else:
            n = len(self.prefix)
            self.pool = filter_pool(self.pool, n, byte)
        self.prefix += piece
        self.forecast = self.following = None

    def _commit(self, w, h, q):
        if self.prefix.isalpha():
            if self.copy_fit is not None and self.copy_pending is not None:
                self._record_copy(self.prefix)
            self.copy_pending = None
            copy_push(self, self.prefix)
            # Lexical backoff can pool unknown names. Discourse uses literal IDs.
            literal = self.ids.get(self.prefix, UNK)
            # Topic rows are specific to spellings, even when names share a prior.
            if literal and self.seen[literal] < 0:
                add_topic(self, literal)
            if w in self.names:
                for t in self.mentions:
                    self.mentions[t] *= 0.9
                self.mentions[self.prefix] = self.mentions.get(self.prefix, 0.0) + 1
            elif w:
                self.count[w] = self.count.get(w, 0) + 1
                for row in (self.bigram[self.history[-1]], self.trigram[self.history[-2:]],
                            self.skip2[self.history[-2]]):
                    row[w] = row.get(w, 0) + 1
                if w >= self.first_word and (self.doc_R > 0 or self.em_K > 0):
                    j = w - self.first_word
                    c_now = self.count[w]
                    dw_c = log1p(c_now) - log1p(c_now - 1)
                    idf_j = self.doc_idf[j] if self.doc_R > 0 else 0.0
                    update_spectral(
                        self.doc_R, self.em_K, j, dw_c, idf_j,
                        self.doc_V_proj, self.doc_vec, self.loc_vec,
                        self.em_log_ratio, self.em_logp,
                    )
                    if self.em_K > 0:
                        self.em_n += 1
            elif len(self.prefix) >= 2:
                # Dynamic OOV repeat cache (helps unseen words and unfamiliar names)
                for tok_k in self.oov_mentions:
                    self.oov_mentions[tok_k] *= 0.95
                self.oov_mentions[self.prefix] = self.oov_mentions.get(self.prefix, 0.0) + 1.0

            lw = self.prefix.lower()
            if self.last_lower:
                lb = self.lower_bigram[self.last_lower]
                lb[lw] = lb.get(lw, 0) + 1
            self.last_lower = lw

            if literal in self.masc_cue:
                self.masc_ev = 0.92 * self.masc_ev + (1.5 if w in self.masc_pro else 1.0)
                self.fem_ev *= 0.92
            elif literal in self.fem_cue:
                self.fem_ev = 0.92 * self.fem_ev + (1.5 if w in self.fem_pro else 1.0)
                self.masc_ev *= 0.92
            if literal in self.plur_cue:
                self.plur_ev = 0.95 * self.plur_ev + 1.0

            if self.quoted:
                self.words_in_quote += 1
            self.last_rep = float(literal >= self.first_word and self.seen[literal] >= 0)
            self.rep_rate = 0.92 * self.rep_rate + 0.08 * self.last_rep
            if literal >= self.first_word and self.seen[literal] < 0:
                for v in self.lower_to_ids[self.id_to_lower[literal]]:
                    self.seen_fold[v - self.first_word] = 1
            self.seen[literal] = self.position
            self.position += 1
            slot = self.a_slots_tok[literal]
            old_prev = self.a_prev_cls
            if self.a_qpend:
                if self.a_qpend == 1:
                    self.a_after_qopen = slot
                else:
                    self.a_after_qclose = slot
                self.a_qpend = 0
            if self.a_sent_first == self.K:
                self.a_sent_first = slot
            if self.a_para_first == self.K:
                self.a_para_first = slot
            if self.a_comma_pending:
                self.a_after_comma = slot
                self.a_comma_pending = False
            if self.a_say_pending:
                self.a_after_say = slot
                self.a_say_pending = False
            if not self.quoted:
                code = self.a_pron_tok[literal]
                if code:
                    self.a_pron = code
                g = self.a_gender_tok[literal]
                if g == 1:
                    if self.a_lead < 4:
                        self.a_lead += 1
                elif g == 2:
                    if self.a_lead > -4:
                        self.a_lead -= 1
            if self.a_say_tok[literal]:
                self.a_before_say = old_prev
                self.a_say_pending = True
                self.a_say_pos = self.position
            self.a_prev_cls = slot
        elif w >= SPACE:
            self.copy_last_sep = self.prefix
            symbols = self.symbols[w]
            self.delimiters[w] += 1
            row = self.separators[self.history[-1]]
            row[w] = row.get(w, 0) + 1
            if w != SPACE:
                for i, value in enumerate(symbols):
                    self.style[i] += value
                if symbols[3] and not q:
                    self.words_in_quote = 0
                if symbols[0]:
                    self.stop = self.position
                    self.last_eos = w
                    self.last_seen_eos[w] = self.style[0]
                    if symbols[2]:
                        self.nl_eos_seen += 1
                        if symbols[7]:
                            self.nnl_seen += 1
                        self.sents_since_nl = 0
                    else:
                        self.sents_since_nl += 1
                elif symbols[2]:
                    self.nl_eos_seen += 1
                    if symbols[7]:
                        self.nnl_seen += 1
                    self.sents_since_nl = 0
                if symbols[0] or symbols[1]:
                    self.pause = self.position
                if symbols[3]:
                    self.a_quote_pos = self.position
                    if self.a_para_quotes < 3:
                        self.a_para_quotes += 1
                    if q != self.quoted:
                        if q:
                            self.a_after_qopen = self.K
                            self.a_qpend = 1
                        else:
                            self.a_after_qclose = self.K
                            self.a_qpend = 2
                if symbols[0]:
                    self.a_before_eos = self.a_prev_cls
                    if symbols[5]:
                        self.a_last_eos_kind = 2
                    elif symbols[4]:
                        self.a_last_eos_kind = 3
                    else:
                        self.a_last_eos_kind = 1
                    self.a_sent_first = self.K
                if symbols[1]:
                    self.a_comma_pos = self.position
                    self.a_before_comma = self.a_prev_cls
                    self.a_comma_pending = True
                if symbols[2]:
                    self.a_para_pos = self.position
                    self.a_para_first = self.K
                    self.a_para_quotes = 0
        if w != SPACE:
            self.past = self.past[1:] + (self.alias[w],)
        self.history, self.quoted = h, q
        if self.prefix.isalpha():
            if literal in self.names:
                key = self.prefix
                rec = self.name_recent
                if key in rec:
                    rec.remove(key)
                rec.insert(0, key)
                if len(rec) > 12:
                    rec.pop()
                if not self.hero:
                    self.hero = key
            if literal >= self.first_word:
                self.s_word_sent[literal] = self.s_eos
            self._slot_push(literal, True, q)
        elif w > SPACE:
            self._slot_push(w, False, q)
        else:
            self.s_quote_was = q
