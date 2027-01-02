r"""Predict word and separator runs, spectral semantics, and byte mixing. Optionally compile with Cython.

    mkdir -p build
    python3 -m cython -3 hl_lm/_runs.py -o build/_runs.c
    cc -O3 -ffp-contract=off -shared -fPIC $(python3-config --includes) \
        build/_runs.c -o "hl_lm/_runs$(python3-config --extension-suffix)" -lm

Keep the generated C outside the package. Both paths use the same saved tables.

The pilot fits log-linear corrections on training stories omitted from its
count tables using exact L2-regularized Newton-Raphson (IRLS). At inference
the coefficients are fixed and only causal within-story state changes.
"""
from __future__ import annotations

from array import array
from bisect import bisect_right
from collections import defaultdict

from ._layout import ANCHOR_NVALS, CLASS_ANCHORS

try:
    import cython
except ImportError:
    class cython:
        compiled = False
        cclass = staticmethod(lambda cls: cls)
        ccall = staticmethod(lambda fn: fn)

        @staticmethod
        def boundscheck(_flag):
            return lambda fn: fn

        @staticmethod
        def wraparound(_flag):
            return lambda fn: fn

        @staticmethod
        def cdivision(_flag):
            return lambda fn: fn

if cython.compiled:
    from cython import Py_ssize_t, double
    from cython.cimports.libc.math import cos, exp, fabs, ilogb, log, log1p, pow, sqrt
else:
    from math import cos, exp, fabs, frexp, log, log1p, pow, sqrt

UNK, BOS, SPACE = range(3)
COPY_K = 8
COPY_CAP = 32
COPY_SLOTS = 2
COPY_M_BINS = 4
COPY_SUPPORT_BINS = 4
COPY_LEX_BINS = 2
COPY_SEP_BINS = 2
COPY_CTX_BINS = 4  # (awaiting x quoted) prefix context from the discourse slot
COPY_BUCKETS = (COPY_M_BINS * COPY_SUPPORT_BINS * COPY_LEX_BINS
                * COPY_SEP_BINS * COPY_CTX_BINS)
COPY_PARENTS = COPY_M_BINS * 2 * COPY_SEP_BINS
COPY_TABLE_DIM = COPY_BUCKETS * COPY_SLOTS


def copy_bucket_of(m, support, lex_len, sep_match, ctx):
    """Index by suffix length, competing continuations, lexical depth and boundary."""
    b = (min(m, COPY_M_BINS) - 1) * COPY_SUPPORT_BINS + support
    b = b * COPY_LEX_BINS + int(lex_len >= 2)
    b = b * COPY_SEP_BINS + int(sep_match)
    return b * COPY_CTX_BINS + ctx


def copy_parent_of(bucket):
    b = bucket // COPY_CTX_BINS
    sep = b % COPY_SEP_BINS
    b //= COPY_SEP_BINS * COPY_LEX_BINS
    length, support = divmod(b, COPY_SUPPORT_BINS)
    return (length * 2 + int(support == 3)) * COPY_SEP_BINS + sep


def copy_mask_of(bucket):
    b = bucket // (COPY_CTX_BINS * COPY_SEP_BINS * COPY_LEX_BINS)
    return 3 if b % COPY_SUPPORT_BINS == 3 else 1


@cython.boundscheck(False)
@cython.wraparound(False)
def copy_mix(self, starts: list, weights: double[::1], factor: double[::1],
             recent: list, total: double, bucket: Py_ssize_t, cands: list):
    """Additive phrase-copy mixture p' = (1 - g) p + sum_c w[b][slot] share_c.

    Weights and factors are updated consistently with the first-byte marginals so
    the cached word-channel mass in model.following stays exactly aligned.
    """
    if cython.compiled:
        cython.declare(table=double[::1], g=double, keep=double, i=Py_ssize_t,
                       c=Py_ssize_t, slot=Py_ssize_t, share=double, raw=bytes,
                       mass=double, wid=Py_ssize_t, first=Py_ssize_t, base=double,
                       vocab=Py_ssize_t)
    if total <= 0.0:
        return recent
    table: double[::1] = self.copy_table
    g = 0.0
    for slot, share, raw in cands:
        if not raw:
            raise ValueError("empty copy candidate")
        g += table[bucket * COPY_SLOTS + slot] * share
    if g <= 1e-12:
        return recent
    correction: double = 1.0
    if g > 0.999:
        correction = 0.999 / g
        g = 0.999
    keep = 1.0 - g
    for c in range(len(factor)):
        factor[c] *= keep
    scaled = []
    for raw, mass in recent:
        scaled.append((raw, mass * keep))
    for i in range(256):
        starts[i] *= keep
    first = self.models[0][0]
    ids: dict = self.ids
    groups: list = self.groups
    vocab = first + len(weights)
    for slot, share, raw in cands:
        mass = table[bucket * COPY_SLOTS + slot] * share * total * correction
        if mass <= 0.0:
            continue
        wid_v = ids.get(raw)
        if wid_v is not None and first <= wid_v < vocab:
            wid = wid_v
            base = factor[groups[wid]]
            if base > 0.0:
                weights[wid - first] += mass / base
            else:
                scaled.append((raw, mass))
        else:
            scaled.append((raw, mass))
        starts[raw[0]] += mass
    return scaled


def _buffer(size, value=0.0):
    if cython.compiled:
        return array('d', [value]) * size
    else:
        return [value] * size


def byte_buffers():
    """Spelling, spelling plus copy, base prediction, match depth and count."""
    return [_buffer(256) for _ in range(5)]


# ---------------------------------------------------------------------------
# Entity status + discourse slot anchor counting and name-status fitting
# ---------------------------------------------------------------------------
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def collect_entity_slot(flat, offsets, first_word: Py_ssize_t, slot_classes: Py_ssize_t,
                        tok_cls, symbols, q_odd,
                        name_idx, n_names: Py_ssize_t, p_static,
                        anchor_offsets, n_anchors: Py_ssize_t,
                        counts_flat, class_counts, events):
    """Scan token sequences once: slot-anchor class counts and name-status events."""
    if cython.compiled:
        cython.declare(s=Py_ssize_t, pos=Py_ssize_t, end=Py_ssize_t, t=Py_ssize_t,
                       wc=Py_ssize_t, k=Py_ssize_t, a=Py_ssize_t, j=Py_ssize_t, idx=Py_ssize_t,
                       h1=Py_ssize_t, cur=Py_ssize_t, prev_op=Py_ssize_t, second=Py_ssize_t,
                       last_prev=Py_ssize_t, after_comma=Py_ssize_t,
                       first_quote=Py_ssize_t, para=Py_ssize_t,
                       awaiting=cython.int, comma_pending=cython.int, quote_pending=cython.int,
                       second_pending=cython.int, para_pending=cython.int, age=Py_ssize_t,
                       sent_in_para=Py_ssize_t, para_index=Py_ssize_t, quote_was=cython.int,
                       quote=cython.int, hero=Py_ssize_t, rank=Py_ssize_t, st=Py_ssize_t,
                       nrec=Py_ssize_t, foll=Py_ssize_t, word=cython.bint,
                       found=Py_ssize_t, touched_n=Py_ssize_t, recent_n=Py_ssize_t,
                       rank_v=Py_ssize_t,
                       S=double, mv=double, invS=double, sf=double, q_after=cython.int,
                       vals=cython.long[12], P=double[6], Rv=double[6])
    else:
        vals = [0] * 12
        P = [0.0] * 6
        Rv = [0.0] * 6
    flat_a: cython.int[::1] = flat
    off_a: cython.int[::1] = offsets
    tok_a: cython.int[::1] = tok_cls
    sym: cython.uchar[::1] = symbols
    qodd_a: cython.uchar[::1] = q_odd
    nidx_a: cython.int[::1] = name_idx
    pst_a: cython.double[::1] = p_static
    aoff_a: cython.int[::1] = anchor_offsets
    cnt_a: cython.longlong[::1] = counts_flat
    cc_a: cython.longlong[::1] = class_counts
    mval_a = array('d', [0.0]) * n_names
    mval: double[::1] = mval_a
    none_v: Py_ssize_t = slot_classes + 4
    for s in range(len(off_a) - 1):
        h1 = cur = prev_op = second = last_prev = 0
        after_comma = first_quote = para = 0
        awaiting = para_pending = 1
        comma_pending = quote_pending = second_pending = 0
        age = sent_in_para = para_index = quote_was = quote = 0
        hero = -1
        touched = []
        recent = []
        followed = {}
        pos = off_a[s]
        end = off_a[s + 1]
        while pos < end:
            t = flat_a[pos]
            pos += 1
            word = t >= first_word or t == 0
            if word:
                wc = tok_a[t] if t >= first_word else -1
                q_after = quote
                if wc >= 0:
                    aq: Py_ssize_t = (2 if awaiting else 0) + quote
                    ageraw: Py_ssize_t = 0 if awaiting else age
                    ageb: Py_ssize_t = ageraw // 2
                    if ageb > 5:
                        ageb = 5
                    vals[0] = aq
                    vals[1] = ageb
                    vals[2] = tok_a[cur] if cur else none_v
                    vals[3] = tok_a[prev_op] if prev_op else none_v
                    vals[4] = tok_a[second] if second else none_v
                    vals[5] = tok_a[last_prev] if last_prev else none_v
                    vals[6] = tok_a[after_comma] if after_comma else none_v
                    vals[7] = tok_a[first_quote] if first_quote else none_v
                    vals[8] = tok_a[para] if para else none_v
                    foll = followed.get(h1, 0) if h1 else 0
                    vals[9] = tok_a[foll] if foll else none_v
                    sp: Py_ssize_t = sent_in_para
                    if sp > 3:
                        sp = 3
                    pi: Py_ssize_t = para_index
                    if pi > 3:
                        pi = 3
                    vals[10] = (sp * 4 + pi) * 2 + (1 if awaiting else 0)
                    nrec = len(recent)
                    if nrec > 4:
                        nrec = 4
                    vals[11] = nrec
                    for a in range(n_anchors):
                        cnt_a[aoff_a[a] + vals[a] * slot_classes + wc] += 1
                    cc_a[wc] += 1
                k = nidx_a[t]
                ageraw = 0 if awaiting else age
                if k >= 0 and n_names > 0:
                    S = 0.0
                    touched_n = len(touched)
                    for j in range(touched_n):
                        S += mval[touched[j]]
                    for st in range(6):
                        P[st] = 0.0
                        Rv[st] = 0.0
                    recent_n = len(recent)
                    for j in range(touched_n):
                        idx = touched[j]
                        rank = 2
                        for rank_v in range(recent_n):
                            if recent[rank_v] == idx:
                                rank = rank_v if rank_v < 2 else 2
                                break
                        st = rank + (3 if idx == hero else 0)
                        Rv[st] += mval[idx] / S if S > 0 else 0.0
                        P[st] += pst_a[idx]
                    ts_v: Py_ssize_t = -1
                    sf = 0.0
                    mv = mval[k]
                    if mv > 0.0:
                        rank = 2
                        for rank_v in range(recent_n):
                            if recent[rank_v] == k:
                                rank = rank_v if rank_v < 2 else 2
                                break
                        ts_v = rank + (3 if k == hero else 0)
                        sf = mv / S if S > 0 else 0.0
                    ctx: Py_ssize_t = (awaiting * 2 + quote) * 3 + (0 if ageraw == 0 else 1 if ageraw <= 2 else 2)
                    events.append(float(ctx))
                    events.append(float(ts_v))
                    events.append(pst_a[k])
                    events.append(sf)
                    for st in range(6):
                        events.append(P[st])
                    for st in range(6):
                        events.append(Rv[st])
                # push word token
                if h1:
                    followed[h1] = t
                if quote and not quote_was:
                    quote_pending = 1
                elif quote_pending:
                    first_quote = t
                    quote_pending = 0
                quote_was = quote
                if comma_pending:
                    after_comma = t
                    comma_pending = 0
                if second_pending:
                    second = t
                    second_pending = 0
                if awaiting:
                    prev_op = cur
                    cur = t
                    awaiting = 0
                    age = 0
                    second = 0
                    second_pending = 1
                    after_comma = 0
                    sent_in_para += 1
                    if sent_in_para > 3:
                        sent_in_para = 3
                    if para_pending:
                        para = t
                        para_pending = 0
                else:
                    age += 1
                h1 = t
                if k >= 0:
                    for j in range(touched_n):
                        mval[touched[j]] *= 0.9
                    if mval[k] == 0.0:
                        touched.append(k)
                    mval[k] += 1.0
                    found = -1
                    recent_n = len(recent)
                    for rank_v in range(recent_n):
                        if recent[rank_v] == k:
                            found = rank_v
                            break
                    if found >= 0:
                        del recent[found]
                    recent.insert(0, k)
                    if len(recent) > 12:
                        recent.pop()
                    if hero < 0:
                        hero = k
            else:
                q_after = quote ^ qodd_a[pos - 1]
                if t != 2:
                    if h1:
                        followed[h1] = t
                    if q_after and not quote_was:
                        quote_pending = 1
                    quote_was = q_after
                    if comma_pending:
                        after_comma = t
                        comma_pending = 0
                    if sym[t] & 2:
                        comma_pending = 1
                    age += 1
                    if sym[t] & 1:
                        awaiting = 1
                        last_prev = h1
                    if sym[t] & 4:
                        para_pending = 1
                        sent_in_para = 0
                        para_index += 1
                        if para_index > 3:
                            para_index = 3
                    h1 = t
                else:
                    quote_was = q_after
                quote = q_after
        for j in range(len(touched)):
            mval[touched[j]] = 0.0


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def fit_name_table(events, n_events: Py_ssize_t, ctx_count: Py_ssize_t = 12,
                   statuses: Py_ssize_t = 6, iters: Py_ssize_t = 100,
                   ridge: double = 1.0, shrink: double = 2.0, lr: double = 0.4):
    """Fit regularized log-odds multipliers and prior-fraction shifts for name statuses."""
    if cython.compiled:
        cython.declare(e=Py_ssize_t, off=Py_ssize_t, ctx=Py_ssize_t, ts=Py_ssize_t,
                       s=Py_ssize_t, it=Py_ssize_t, i=Py_ssize_t,
                       p_st=double, sf=double, p0=double, A=double, B=double, Z=double,
                       sumP=double, sumWP=double, sumWR=double, W=double, em=double,
                       Wt=double, sc=double, dsc=double, grad=double, hess=double,
                       mean=double, val=double, dv=double,
                       Wb=double[6], Pb=double[6], Rb=double[6])
    else:
        Wb = [0.0] * 6
        Pb = [0.0] * 6
        Rb = [0.0] * 6
    ev: double[::1] = events
    theta_a = array('d', [0.0]) * (ctx_count * statuses)
    delta_a = array('d', [0.0]) * ctx_count
    theta: double[::1] = theta_a
    delta: double[::1] = delta_a
    if n_events <= 0:
        return [0.0] * (ctx_count * statuses), [0.0] * ctx_count
    obs_a = array('d', [0.0]) * (ctx_count * statuses)
    exp_a = array('d', [0.0]) * (ctx_count * statuses)
    otot_a = array('d', [0.0]) * ctx_count
    gd_a = array('d', [0.0]) * ctx_count
    obs: double[::1] = obs_a
    exps: double[::1] = exp_a
    otot: double[::1] = otot_a
    gd: double[::1] = gd_a
    logit005: double = -2.9444389791664403
    for it in range(iters):
        for i in range(ctx_count * statuses):
            obs[i] = 0.0
            exps[i] = 0.0
        for i in range(ctx_count):
            otot[i] = 0.0
            gd[i] = 0.0
        for e in range(n_events):
            off = e * 16
            ctx = int(ev[off])
            ts = int(ev[off + 1])
            p_st = ev[off + 2]
            sf = ev[off + 3]
            p0 = 1.0 / (1.0 + exp(-(logit005 + delta[ctx])))
            sumP = 0.0
            sumWP = 0.0
            sumWR = 0.0
            for s in range(statuses):
                Pb[s] = ev[off + 4 + s]
                Rb[s] = ev[off + 10 + s]
                Wb[s] = exp(theta[ctx * statuses + s])
                sumP += Pb[s]
                sumWP += Wb[s] * Pb[s]
                sumWR += Wb[s] * Rb[s]
            A = (1.0 - sumP) + sumWP
            B = sumWR
            Z = p0 * A + (1.0 - p0) * B
            if Z <= 1e-30:
                continue
            for s in range(statuses):
                em = p0 * Wb[s] * Pb[s] + (1.0 - p0) * Wb[s] * Rb[s]
                exps[ctx * statuses + s] += em / Z
            if ts >= 0:
                obs[ctx * statuses + ts] += 1.0
                otot[ctx] += 1.0
                Wt = Wb[ts]
                sc = Wt * (p0 * p_st + (1.0 - p0) * sf)
                dsc = Wt * p0 * (1.0 - p0) * (p_st - sf)
            else:
                sc = p0 * p_st
                dsc = p0 * (1.0 - p0) * p_st
            if sc < 1e-30:
                sc = 1e-30
            gd[ctx] += dsc / sc - p0 * (1.0 - p0) * (A - B) / Z
        for s in range(statuses):
            mean = 0.0
            for ctx in range(ctx_count):
                mean += theta[ctx * statuses + s]
            mean /= ctx_count
            for ctx in range(ctx_count):
                grad = obs[ctx * statuses + s] - exps[ctx * statuses + s] - ridge * theta[ctx * statuses + s]
                hess = exps[ctx * statuses + s] + ridge + 1e-9
                if ctx_count > 1 and shrink > 0.0:
                    grad -= shrink * (theta[ctx * statuses + s] - mean)
                    hess += shrink
                val = theta[ctx * statuses + s] + lr * grad / hess
                if val > 3.0:
                    val = 3.0
                elif val < -3.0:
                    val = -3.0
                theta[ctx * statuses + s] = val
        for ctx in range(ctx_count):
            dv = delta[ctx] + lr * gd[ctx] / ((otot[ctx] if otot[ctx] > 1.0 else 1.0) + 2.0)
            if dv > 4.0:
                dv = 4.0
            elif dv < -4.0:
                dv = -4.0
            delta[ctx] = dv
    return [theta_a[i] for i in range(ctx_count * statuses)], [delta_a[i] for i in range(ctx_count)]


# ---------------------------------------------------------------------------
# Exact L2-regularized Newton-Raphson (IRLS) solver for paired logistic fit
# ---------------------------------------------------------------------------
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def solve_logistic(contrasts: list, n: Py_ssize_t, ridge: double = 60.0, offsets=None):
    """Fit beta minimizing sum log(1 + exp(-beta · x_i)) + 0.5 * ridge * ||beta||^2."""
    if cython.compiled:
        cython.declare(m=Py_ssize_t, i=Py_ssize_t, j=Py_ssize_t, k=Py_ssize_t,
                       it=Py_ssize_t, off=Py_ssize_t, i_off=Py_ssize_t,
                       score=double, err=double, wt=double, v=double, s=double,
                       max_step=double, xi=double)
    m = len(contrasts)
    flat_arr = array('d')
    for row in contrasts:
        flat_arr.extend(row)
    flat: double[::1] = flat_arr
    coef_arr = array('d', [0.0]) * n
    coef: double[::1] = coef_arr
    g_arr = array('d', [0.0]) * n
    g: double[::1] = g_arr
    h_arr = array('d', [0.0]) * (n * n)
    h: double[::1] = h_arr

    for it in range(12):
        for i in range(n):
            g[i] = -ridge * coef[i]
            off = i * n
            for j in range(i + 1):
                h[off + j] = 0.0
            h[off + i] = ridge
        for k in range(m):
            off = k * n
            score = 0.0 if offsets is None else offsets[k]
            for i in range(n):
                score += coef[i] * flat[off + i]
            if score > 50.0:
                score = 50.0
            elif score < -50.0:
                score = -50.0
            err = 1.0 / (1.0 + exp(score))
            wt = err * (1.0 - err)
            for i in range(n):
                xi = flat[off + i]
                if xi != 0.0:
                    g[i] += err * xi
                    s = wt * xi
                    i_off = i * n
                    for j in range(i + 1):
                        h[i_off + j] += s * flat[off + j]
        # Cholesky factorization of lower-triangular SPD Hessian H = L L^T
        for i in range(n):
            off = i * n
            for j in range(i + 1):
                v = h[off + j]
                for k in range(j):
                    v -= h[off + k] * h[j * n + k]
                if i == j:
                    h[off + j] = sqrt(v if v > 1e-12 else 1e-12)
                else:
                    h[off + j] = v / h[j * n + j]
        # Forward & backward substitution
        for i in range(n):
            off = i * n
            v = g[i]
            for j in range(i):
                v -= h[off + j] * g[j]
            g[i] = v / h[off + i]
        max_step = 0.0
        for i in range(n - 1, -1, -1):
            v = g[i]
            for j in range(i + 1, n):
                v -= h[j * n + i] * g[j]
            v /= h[i * n + i]
            g[i] = v
            coef[i] += v
            if fabs(v) > max_step:
                max_step = fabs(v)
        if max_step < 1e-5:
            break
    return coef_arr


# ---------------------------------------------------------------------------
# Pure-linear-algebra truncated Document SVD (LSA/PCA) & EM Topic Mixture
# ---------------------------------------------------------------------------
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def fit_doc_svd(n_docs: Py_ssize_t, vocab: Py_ssize_t, R: Py_ssize_t, iters: Py_ssize_t,
                doc_ptr_arr, doc_w_arr, doc_c_arr):
    """Randomized subspace-iteration SVD of L2-normalized TF-IDF document-word matrix.

    Returns int8-quantized (v0_q, v0_scale, v_q, v_scales) where dim 0 is global
    IDF centrality and dims 1..R are centered orthonormal semantic axes.
    """
    if cython.compiled:
        cython.declare(R_tot=Py_ssize_t, P=Py_ssize_t, d=Py_ssize_t, w=Py_ssize_t,
                       p=Py_ssize_t, q=Py_ssize_t, r=Py_ssize_t, i=Py_ssize_t,
                       j=Py_ssize_t, idx=Py_ssize_t, it=Py_ssize_t, sweep=Py_ssize_t,
                       cidx=Py_ssize_t, d_off=Py_ssize_t, w_off=Py_ssize_t,
                       h_u=cython.ulonglong,
                       u1=double, u2=double, c=double, v=double, dot=double, nrm=double,
                       yi=double, bpq=double, max_off=double, tau=double, t=double,
                       cs=double, sn=double, bpp=double, bqq=double, brp=double, brq=double,
                       erp=double, erq=double, s=double, mx=double, sc=double)
    R_tot = R + 1
    P = R_tot + 16
    if P > vocab:
        P = vocab
    if P > n_docs:
        P = n_docs
    if R_tot > P:
        raise ValueError("Document SVD needs at least R + 1 documents and vocabulary entries")

    doc_ptr: cython.int[::1] = doc_ptr_arr
    doc_w: cython.int[::1] = doc_w_arr
    doc_c: double[::1] = doc_c_arr

    Q_arr = array('d', [0.0]) * (vocab * P)
    Y_arr = array('d', [0.0]) * (n_docs * P)
    Z_arr = array('d', [0.0]) * (vocab * P)
    Q: double[::1] = Q_arr
    Y: double[::1] = Y_arr
    Z: double[::1] = Z_arr

    # Deterministic Gaussian-like initialization
    for w in range(vocab):
        for p in range(P):
            h_u = ((w + 1) * 2654435761 ^ (p + 1) * 2246822519) & 0xFFFFFFFF
            h_u = ((h_u ^ (h_u >> 13)) * 3266489917) & 0xFFFFFFFF
            h_u = (h_u ^ (h_u >> 16)) & 0xFFFFFFFF
            u1 = ((h_u & 0xFFFF) + 1.0) / 65537.0
            u2 = (((h_u >> 16) & 0xFFFF) + 1.0) / 65537.0
            Q[w * P + p] = sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2)

    for it in range(iters):
        for i in range(n_docs * P):
            Y[i] = 0.0
        for d in range(n_docs):
            d_off = d * P
            for idx in range(doc_ptr[d], doc_ptr[d + 1]):
                c = doc_c[idx]
                w_off = doc_w[idx] * P
                for p in range(P):
                    Y[d_off + p] += c * Q[w_off + p]
        for i in range(vocab * P):
            Z[i] = 0.0
        for d in range(n_docs):
            d_off = d * P
            for idx in range(doc_ptr[d], doc_ptr[d + 1]):
                c = doc_c[idx]
                w_off = doc_w[idx] * P
                for p in range(P):
                    Z[w_off + p] += c * Y[d_off + p]
        # Modified Gram-Schmidt orthonormalization of columns
        for j in range(P):
            for i in range(j):
                dot = 0.0
                for w in range(vocab):
                    dot += Z[w * P + j] * Q[w * P + i]
                for w in range(vocab):
                    Z[w * P + j] -= dot * Q[w * P + i]
            nrm = 0.0
            for w in range(vocab):
                v = Z[w * P + j]
                nrm += v * v
            nrm = sqrt(nrm) + 1e-12
            for w in range(vocab):
                Q[w * P + j] = Z[w * P + j] / nrm

    # Final projection Y = X Q, B = Y^T Y (P x P symmetric), Jacobi eigendecomposition
    for i in range(n_docs * P):
        Y[i] = 0.0
    for d in range(n_docs):
        for idx in range(doc_ptr[d], doc_ptr[d + 1]):
            c = doc_c[idx]
            w = doc_w[idx]
            for p in range(P):
                Y[d * P + p] += c * Q[w * P + p]

    B_arr = array('d', [0.0]) * (P * P)
    E_arr = array('d', [0.0]) * (P * P)
    B: double[::1] = B_arr
    E: double[::1] = E_arr
    for d in range(n_docs):
        for i in range(P):
            yi = Y[d * P + i]
            if yi != 0.0:
                for j in range(i, P):
                    B[i * P + j] += yi * Y[d * P + j]
    for i in range(P):
        E[i * P + i] = 1.0
        for j in range(i):
            B[i * P + j] = B[j * P + i]

    for sweep in range(45):
        max_off = 0.0
        for p in range(P - 1):
            for q in range(p + 1, P):
                bpq = B[p * P + q]
                if fabs(bpq) > max_off:
                    max_off = fabs(bpq)
                if fabs(bpq) < 1e-12:
                    continue
                tau = (B[q * P + q] - B[p * P + p]) / (2.0 * bpq)
                t = (1.0 if tau >= 0.0 else -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau))
                cs = 1.0 / sqrt(1.0 + t * t)
                sn = t * cs
                bpp = B[p * P + p]
                bqq = B[q * P + q]
                B[p * P + p] = bpp - t * bpq
                B[q * P + q] = bqq + t * bpq
                B[p * P + q] = 0.0
                B[q * P + p] = 0.0
                for r in range(P):
                    if r != p and r != q:
                        brp = B[r * P + p]
                        brq = B[r * P + q]
                        B[r * P + p] = cs * brp - sn * brq
                        B[p * P + r] = B[r * P + p]
                        B[r * P + q] = sn * brp + cs * brq
                        B[q * P + r] = B[r * P + q]
                    erp = E[r * P + p]
                    erq = E[r * P + q]
                    E[r * P + p] = cs * erp - sn * erq
                    E[r * P + q] = sn * erp + cs * erq
        if max_off < 1e-9:
            break

    diag = [B[r * P + r] for r in range(P)]
    ord_idx_arr = array('i', sorted(range(P), key=lambda idx_e: -diag[idx_e]))
    ord_idx: cython.int[::1] = ord_idx_arr

    # Extract right singular vectors V_out[r, w] and int8-quantize per dimension
    V_out_arr = array('d', [0.0]) * (R_tot * vocab)
    V_out: double[::1] = V_out_arr
    for r in range(R_tot):
        cidx = ord_idx[r]
        for w in range(vocab):
            w_off = w * P
            s = 0.0
            for p in range(P):
                s += Q[w_off + p] * E[p * P + cidx]
            V_out[r * vocab + w] = s

    # Canonicalize sign of each singular vector (positive sum) for reproducibility
    for r in range(R_tot):
        s = 0.0
        for w in range(vocab):
            s += V_out[r * vocab + w]
        if s < 0.0:
            for w in range(vocab):
                V_out[r * vocab + w] = -V_out[r * vocab + w]

    # Quantize dim 0 -> v0_q and dims 1..R -> v_q
    mx = 1e-12
    for w in range(vocab):
        v = fabs(V_out[w])
        if v > mx:
            mx = v
    v0_scale = mx / 127.0
    v0_q = bytearray(vocab)
    for w in range(vocab):
        q_i = int(round(V_out[w] / v0_scale))
        if q_i > 127:
            q_i = 127
        elif q_i < -127:
            q_i = -127
        v0_q[w] = q_i & 0xFF

    v_q = bytearray(R * vocab)
    v_scales = []
    for r in range(R):
        mx = 1e-12
        for w in range(vocab):
            v = fabs(V_out[(r + 1) * vocab + w])
            if v > mx:
                mx = v
        sc = mx / 127.0
        v_scales.append(sc)
        for w in range(vocab):
            q_i = int(round(V_out[(r + 1) * vocab + w] / sc))
            if q_i > 127:
                q_i = 127
            elif q_i < -127:
                q_i = -127
            v_q[r * vocab + w] = q_i & 0xFF

    return bytes(v0_q), v0_scale, bytes(v_q), v_scales


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def fit_em_topics(n_docs: Py_ssize_t, vocab: Py_ssize_t, K: Py_ssize_t, iters: Py_ssize_t,
                  alpha_bg: double, doc_ptr_arr, doc_w_arr, doc_c_arr):
    """Fit K-topic Multinomial Mixture via EM on sublinear document word counts.

    Returns (log_pi, log_ratio_q_bytes) where log_ratio = log(P(w|z)/P_bg(w))
    is int8-quantized on [-6, 6] (~65 KiB LZMA for K=16).
    """
    if cython.compiled:
        cython.declare(d=Py_ssize_t, w=Py_ssize_t, k=Py_ssize_t, idx=Py_ssize_t,
                       it=Py_ssize_t, s_idx=Py_ssize_t, e_idx=Py_ssize_t, h_u=cython.ulonglong,
                       grand=double, total=double, mx=double, ll=double, zsum=double,
                       p=double, v=double, pisum=double, lr=double)
    doc_ptr: cython.int[::1] = doc_ptr_arr
    doc_w: cython.int[::1] = doc_w_arr
    doc_c: double[::1] = doc_c_arr

    tot_arr = array('d', [0.0]) * vocab
    bg_arr = array('d', [0.0]) * vocab
    pwz_arr = array('d', [0.0]) * (K * vocab)
    new_pwz_arr = array('d', [0.0]) * (K * vocab)
    log_pwz_arr = array('d', [0.0]) * (K * vocab)
    pi_arr = array('d', [1.0 / K]) * K
    new_pi_arr = array('d', [0.0]) * K
    post_arr = array('d', [0.0]) * K

    tot: double[::1] = tot_arr
    bg: double[::1] = bg_arr
    pwz: double[::1] = pwz_arr
    new_pwz: double[::1] = new_pwz_arr
    log_pwz: double[::1] = log_pwz_arr
    pi: double[::1] = pi_arr
    new_pi: double[::1] = new_pi_arr
    post: double[::1] = post_arr

    grand = 0.0
    for d in range(n_docs):
        for idx in range(doc_ptr[d], doc_ptr[d + 1]):
            tot[doc_w[idx]] += doc_c[idx]
            grand += doc_c[idx]
    for w in range(vocab):
        bg[w] = (tot[w] + 1.0) / (grand + vocab)

    # Deterministic hashed document partition init
    for d in range(n_docs):
        h_u = (d * 2654435761 ^ 2246822519) & 0xFFFFFFFF
        h_u = ((h_u ^ (h_u >> 13)) * 3266489917) & 0xFFFFFFFF
        h_u = (h_u ^ (h_u >> 16)) & 0xFFFFFFFF
        k = h_u % K
        for idx in range(doc_ptr[d], doc_ptr[d + 1]):
            new_pwz[k * vocab + doc_w[idx]] += doc_c[idx]
    for k in range(K):
        total = 0.0
        for w in range(vocab):
            v = new_pwz[k * vocab + w] + 5.0 * bg[w] + 1e-3
            pwz[k * vocab + w] = v
            total += v
        for w in range(vocab):
            p = pwz[k * vocab + w] / total
            pwz[k * vocab + w] = p
            log_pwz[k * vocab + w] = log(p)

    for it in range(iters):
        for idx in range(K * vocab):
            new_pwz[idx] = 0.0
        for k in range(K):
            new_pi[k] = 0.0
        for d in range(n_docs):
            s_idx = doc_ptr[d]
            e_idx = doc_ptr[d + 1]
            mx = -1e300
            for k in range(K):
                ll = log(pi[k])
                for idx in range(s_idx, e_idx):
                    ll += doc_c[idx] * log_pwz[k * vocab + doc_w[idx]]
                post[k] = ll
                if ll > mx:
                    mx = ll
            zsum = 0.0
            for k in range(K):
                post[k] = exp(post[k] - mx)
                zsum += post[k]
            for k in range(K):
                p = post[k] / zsum
                new_pi[k] += p
                if p > 1e-5:
                    for idx in range(s_idx, e_idx):
                        new_pwz[k * vocab + doc_w[idx]] += p * doc_c[idx]
        pisum = 0.0
        for k in range(K):
            pisum += new_pi[k] + 1.0
        for k in range(K):
            pi[k] = (new_pi[k] + 1.0) / pisum
            total = 0.0
            for w in range(vocab):
                v = new_pwz[k * vocab + w] + alpha_bg * bg[w] + 1e-4
                pwz[k * vocab + w] = v
                total += v
            for w in range(vocab):
                p = pwz[k * vocab + w] / total
                pwz[k * vocab + w] = p
                log_pwz[k * vocab + w] = log(p)

    log_pi = [log(pi[k]) for k in range(K)]
    lr_q = bytearray(K * vocab)
    scale_q = 127.0 / 6.0
    for k in range(K):
        for w in range(vocab):
            lr = log(pwz[k * vocab + w] / bg[w])
            if lr > 6.0:
                lr = 6.0
            elif lr < -6.0:
                lr = -6.0
            q_i = int(round(lr * scale_q))
            if q_i > 127:
                q_i = 127
            elif q_i < -127:
                q_i = -127
            lr_q[k * vocab + w] = q_i & 0xFF
    return log_pi, bytes(lr_q)


def copy_push(self, word: bytes):
    """Update the per-story longest-suffix phrase copy index with a committed word.

    Adapted from BeIanChang/heuristic-lm's copy_rich2 (MIT): follow the previous
    occurrence chain of the current word for at most COPY_CAP earlier positions and
    compare up to COPY_K case-folded words backward. Candidates are the tokens that
    followed occurrences with the longest suffix match: slot 0 is the most recent
    occurrence's continuation, slot 1 aggregates other continuations by count.
    """
    if cython.compiled:
        cython.declare(lid=Py_ssize_t, n=Py_ssize_t, j=Py_ssize_t, d=Py_ssize_t,
                       best=Py_ssize_t, idx=Py_ssize_t, pos=Py_ssize_t, total=Py_ssize_t,
                       n_other=Py_ssize_t, cnt=Py_ssize_t, share=double)
    low = word.lower()
    ids: dict = self.copy_index
    lid_v = ids.get(low)
    if lid_v is None:
        lid = len(self.copy_last)
        ids[low] = lid
        self.copy_last.append(-1)
    else:
        lid = lid_v
    hist: list = self.copy_hist
    prev: list = self.copy_prev
    raw: list = self.copy_raw
    n = len(hist)
    j = self.copy_last[lid]
    found_j: list = []
    found_d: list = []
    best = 0
    while j >= 0 and len(found_j) < COPY_CAP:
        d = 1
        while d < COPY_K and d <= j and hist[j - d] == hist[n - d]:
            d += 1
        found_j.append(j)
        found_d.append(d)
        if d > best:
            best = d
        j = prev[j]
    prev.append(self.copy_last[lid])
    hist.append(lid)
    self.copy_last[lid] = n
    raw.append(word)
    self.copy_sep.append(self.copy_last_sep)
    if best <= 0:
        self.copy_ctx = None
        return
    slot0 = b''
    sep0 = b''
    others: dict = {}
    total = 0
    n_other = 0
    for idx in range(len(found_j)):
        if found_d[idx] != best:
            continue
        pos = found_j[idx]
        tok = raw[pos + 1]
        sep = self.copy_sep[pos + 1]
        total += 1
        if total == 1:
            slot0 = tok
            sep0 = sep
        elif tok != slot0:
            rec = others.get(tok)
            if rec is None:
                rec = {}
                others[tok] = rec
            rec[sep] = rec.get(sep, 0) + 1
            n_other += 1
    cands: list = [(0, 1.0, slot0)]
    for tok, rec in others.items():
        cnt = 0
        for v in rec.values():
            cnt += v
        cands.append((1, cnt / float(n_other), tok))
    support = 3 if n_other else (total if total < 3 else 3) - 1
    self.copy_ctx = (best, support, cands, sep0, others)


def copy_predict(self, starts: list, weights: double[::1], factor: double[::1],
                 recent: list, first: Py_ssize_t, lex_len: Py_ssize_t,
                 target: Py_ssize_t, slot):
    """Apply the calibrated copy mixture at a word boundary and stage calibration rows."""
    if cython.compiled:
        cython.declare(total=double, bucket=Py_ssize_t, slot_ctx=Py_ssize_t)
    self.copy_pending = None
    ctx = self.copy_ctx
    if ctx is None:
        return recent
    total = sum(starts)
    if total <= 0.0:
        return recent
    sep0 = ctx[3]
    sep_match = bool(sep0 == self.prefix)
    slot_ctx = slot.context
    bucket = copy_bucket_of(ctx[0], ctx[1], lex_len, sep_match, slot_ctx)
    if self.copy_active:
        recent = copy_mix(self, starts, weights, factor, recent, total, bucket, ctx[2])
    if self.copy_fit is not None and target == 0:
        self.copy_pending = (bucket, ctx[2], weights, factor, recent, total, first)
    return recent


def copy_features(self, first: Py_ssize_t, share: double[::1], strength: double[::1],
                  speech: cython.bint, lex_len: Py_ssize_t):
    """Per-candidate copy features for the word mixer, stored for collect_word."""
    if cython.compiled:
        cython.declare(w=Py_ssize_t, slot=Py_ssize_t, m=Py_ssize_t, support=Py_ssize_t,
                       c0=double, c1=double, ca=double, multi=double, n=double,
                       raw=bytes)
    self.copy_feat = {}
    ctx = self.copy_ctx
    if ctx is None:
        return
    m, support, cands, sep0, seps1 = ctx
    cur_sep = self.prefix
    ids: dict = self.ids
    maps: dict = {}
    for slot, sh, raw in cands:
        w = ids.get(raw, -1)
        if w < first:
            continue
        w = self.alias[w]
        if slot == 0:
            sm = 1.0 if sep0 == cur_sep else 0.0
        else:
            rec = seps1.get(raw)
            if rec is None:
                sm = 0.0
            else:
                tot = 0
                hit = 0
                for sep, cnt in rec.items():
                    tot += cnt
                    if sep == cur_sep:
                        hit += cnt
                sm = hit / float(tot) if tot else 0.0
        pair = maps.get(w)
        if pair is None:
            pair = [0.0, 0.0, 0.0, 0.0]
            maps[w] = pair
        pair[slot] += sh
        pair[2 + slot] += sh * sm
    if not maps:
        return
    multi = 1.0 if support == 3 else 0.0
    deep = 1.0 if lex_len >= 2 else 0.0
    count: dict = self.count
    feats: dict = {}
    for w, vals in maps.items():
        c0 = vals[0]
        c1 = vals[1]
        sm0 = vals[2]
        sm1 = vals[3]
        ca = c0 + c1
        sc = sm0 + sm1
        nc = ca - sc
        n = count.get(w, 0)
        ln = log1p(n)
        feats[w] = (
            c0, c1, ca * m, ca * (1.0 if m >= 2 else 0.0),
            ca * (1.0 if m >= 3 else 0.0),
            c0 * multi, c0 * support,
            ca * share[w], ca * strength[w],
            ca * speech, c0 * speech,
            ca * ln, c0 * ln,
            ca * deep, c0 * deep,
            sm0, sm1, nc,
            sc * m, nc * m,
            sc * share[w], nc * share[w],
        )
    self.copy_feat = feats


def columns(bases, pairs, uni, first, slopes):
    """Keep list iteration for Python. Native loops can instead scan contiguous buffers."""
    priors = [bases]
    if first != SPACE:
        for phase in range(1, 17):
            decay = [exp(-0.25 * phase * b) for b in slopes[first:]]
            priors.append([[v * d for v, d in zip(row, decay)] for row in bases])
    if not cython.compiled:
        return priors, pairs, uni
    bases = [[array('d', row) for row in rows] for rows in priors]
    letters, classes = zip(*pairs) if pairs else ((), ())
    rates = array('d', (uni.get(w, 0.0) for w in range(first + len(pairs))))
    return bases, (array('i', letters), array('i', classes)), rates


def _decode(stream):
    """Read one column of unsigned variable-length integers in bulk."""
    if not stream:
        return array('I', [0])
    buf: cython.const_uchar[::1] = stream
    values: cython.uint[::1] = array('I', [0]) * len(buf)
    i: Py_ssize_t
    n: Py_ssize_t = 0
    shift: cython.uint = 0
    digit: cython.uint
    for i in range(len(buf)):
        if shift > 28 or (shift == 28 and buf[i] >= 16):
            raise ValueError("Count exceeds 32 bits")
        digit = buf[i] & 127
        values[n] |= digit << shift
        if buf[i] < 128:
            n += 1
            shift = 0
        else:
            shift += 7
    if shift:
        raise ValueError("Truncated count")
    return values[:n]


@cython.cclass
class FrozenCounts:
    """Flat open-addressed count table avoiding per-row Python dicts.

    Each entry in `data` stores: key length n, reversed key (n uints),
    row size sz, and sz ascending (label, count) pairs.
    """
    data: cython.uint[::1]
    slots: cython.uint[::1]
    rows: dict

    @property
    def hot(self):
        return self.rows

    def __init__(self, n_rows: Py_ssize_t, n_events: Py_ssize_t, n_key_syms: Py_ssize_t):
        self.rows = {}
        cap: Py_ssize_t = 1 + 2 * n_rows + n_key_syms + 2 * n_events
        if cap > 0xffffffff:
            raise ValueError("Count table exceeds 32-bit offset space")
        self.data = array('I', [0]) * cap
        self.slots = array('I', [0]) * (1 << (3 * n_rows // 2 + 1).bit_length())

    @cython.ccall
    @cython.boundscheck(False)
    @cython.wraparound(False)
    def find(self, key) -> Py_ssize_t:
        slots: cython.uint[::1] = self.slots
        data: cython.uint[::1] = self.data
        mask: Py_ssize_t = len(slots) - 1
        i: Py_ssize_t = hash(key) & mask
        n: Py_ssize_t = len(key)
        start: Py_ssize_t
        j: Py_ssize_t
        value: cython.uint
        while slots[i]:
            start = slots[i]
            if data[start] == n:
                for j in range(n):
                    value = key[n - 1 - j]
                    if value != data[start + 1 + j]:
                        break
                else:
                    return start + n + 1
            i = (i + 1) & mask
        return 0

    @cython.boundscheck(False)
    @cython.wraparound(False)
    def get(self, key, default=None):
        row: dict = self.rows.get(key)
        if row is not None:
            return row
        pos: Py_ssize_t = self.find(key)
        if not pos:
            return default
        data: cython.uint[::1] = self.data
        row = {}
        j: Py_ssize_t
        for j in range(pos + 1, pos + 1 + 2 * data[pos], 2):
            row[data[j]] = data[j + 1]
        return row


def _parent_sorted_wide(ft: FrozenCounts, p_pos: Py_ssize_t, cache: dict):
    """Cache count-sorted word list for wide parent rows (> 64 entries)."""
    cached = cache.get(p_pos)
    if cached is not None:
        return cached
    fdata: cython.uint[::1] = ft.data
    psz: Py_ssize_t = fdata[p_pos]
    pairs = [(fdata[p_pos + 1 + 2 * k + 1], fdata[p_pos + 1 + 2 * k]) for k in range(psz)]
    pairs.sort(key=lambda kv: (-kv[0], kv[1]))
    arr = array('I', (w for _, w in pairs))
    cache[p_pos] = arr
    return arr


@cython.boundscheck(False)
@cython.wraparound(False)
def _load_levels_frozen(blob):
    """Decode `pack_levels` directly into FrozenCounts without building per-row dicts."""
    n_tables, max_depth, mask_thresh_i, is_bytes_b, meta_dims, levels_out = blob
    mask_thresh: Py_ssize_t = mask_thresh_i
    is_bytes: cython.bint = is_bytes_b
    key_type = bytes if is_bytes else tuple
    fts = [FrozenCounts(nr, ne, nk) for nr, ne, nk in meta_dims]
    cursors = [1] * n_tables
    level_starts = [array('I') for _ in range(n_tables)]

    if cython.compiled:
        cython.declare(
            d=Py_ssize_t, ti=Py_ssize_t, src_i=Py_ssize_t, idx=Py_ssize_t,
            st=Py_ssize_t, sz=Py_ssize_t, p=Py_ssize_t, end_p=Py_ssize_t,
            x=cython.uint, c=cython.uint, bk=Py_ssize_t, bpos=Py_ssize_t,
            j=Py_ssize_t, k=Py_ssize_t, n_rows_d=Py_ssize_t, r_idx=Py_ssize_t,
            pos=Py_ssize_t, slot=Py_ssize_t, mask=Py_ssize_t,
            p_pos=Py_ssize_t, psz=Py_ssize_t, gp_pos=Py_ssize_t, gsz=Py_ssize_t,
            n_p=Py_ssize_t, n_gp=Py_ssize_t, n_lit=Py_ssize_t, rsz=Py_ssize_t,
            last=Py_ssize_t, w_u=cython.uint, c_u=cython.uint,
            kw=cython.uint, kc=cython.uint, common=Py_ssize_t, add_n=Py_ssize_t,
            prev_len=Py_ssize_t, mask_pos=Py_ssize_t,
            i_sz_p=Py_ssize_t, i_sz_gp=Py_ssize_t, i_sz_lit=Py_ssize_t,
            i_lb_p=Py_ssize_t, i_lb_gp=Py_ssize_t, i_lb_lit=Py_ssize_t,
            i_cn_p=Py_ssize_t, i_cn_gp=Py_ssize_t, i_cn_lit=Py_ssize_t,
            i_us=Py_ssize_t, i_ut=Py_ssize_t,
            rev_buf=cython.uint[8], prev_k=cython.uint[8],
            pw=cython.uint[64], pc=cython.uint[64],
            rw=cython.uint[64], rc=cython.uint[64],
            bit_pos=Py_ssize_t[4],
        )
    else:
        rev_buf = [0] * 8
        prev_k = [0] * 8
        pw = [0] * 64
        pc = [0] * 64
        rw = [0] * 64
        rc = [0] * 64
        bit_pos = [0, 0, 0, 0]

    fwd_list = [0] * 8
    for d in range(max_depth + 1):
        level_tables = levels_out[d]
        next_starts = [array('I') for _ in range(n_tables)]
        for ti in range(n_tables):
            entry = level_tables[ti]
            if entry is None:
                continue
            (key_blob, mask_bytes_o, sz_p_b, sz_gp_b, sz_lit_b,
             lb_p_b, lb_gp_b, lb_lit_b, cn_p_b, cn_gp_b, cn_lit_b) = entry

            ft: FrozenCounts = fts[ti]
            fdata: cython.uint[::1] = ft.data
            fslots: cython.uint[::1] = ft.slots
            mask = len(fslots) - 1
            pos = cursors[ti]
            cur_starts = next_starts[ti]

            # Build flat reversed-key buffer `keys_flat` of length n_rows_d * d
            kind = key_blob[0]
            keys_flat_arr = array('I')
            if kind == 0:
                n_rows_d = key_blob[1]
            elif kind == 1:
                _, n_rows_d, s_bytes = key_blob
                s_vals: cython.uint[::1] = _decode(s_bytes)
                w_u = 0
                for j in range(n_rows_d):
                    w_u += s_vals[j]
                    keys_flat_arr.append(w_u)
            else:
                _, fb_tuple, n_unann, u_heads_b, u_steps_b, u_tails_b = key_blob
                bit_pos[0] = bit_pos[1] = bit_pos[2] = bit_pos[3] = 0
                fb0 = fb_tuple[0]
                fb1 = fb_tuple[1]
                fb2 = fb_tuple[2]
                fb3 = fb_tuple[3]
                ann_keys = [array('I'), array('I'), array('I'), array('I')]
                for src_i in range(n_tables):
                    if not len(level_starts[src_i]):
                        continue
                    ft_src: FrozenCounts = fts[src_i]
                    sdata: cython.uint[::1] = ft_src.data
                    prev_arr: cython.uint[::1] = level_starts[src_i]
                    for idx in range(len(prev_arr)):
                        st = prev_arr[idx]
                        sz = sdata[st + d]
                        end_p = st + d + 1 + 2 * sz
                        for p in range(st + d + 1, end_p, 2):
                            x = sdata[p]
                            if not is_bytes and x == SPACE:
                                continue
                            c = sdata[p + 1]
                            bk = 0 if c == 1 else (1 if c == 2 else (2 if c <= 5 else 3))
                            bpos = bit_pos[bk]
                            bit_pos[bk] = bpos + 1
                            fb_cur = fb0 if bk == 0 else (fb1 if bk == 1 else (fb2 if bk == 2 else fb3))
                            if (fb_cur[bpos >> 3] >> (bpos & 7)) & 1:
                                ak = ann_keys[bk]
                                ak.append(x)
                                for j in range(d - 1):
                                    ak.append(sdata[st + 1 + j])
                for bk in range(4):
                    keys_flat_arr.extend(ann_keys[bk])
                if n_unann:
                    u_heads: cython.const_uchar[::1] = u_heads_b
                    u_steps: cython.uint[::1] = _decode(u_steps_b)
                    u_tails: cython.uint[::1] = _decode(u_tails_b)
                    i_us = i_ut = 0
                    prev_len = 0
                    for j in range(len(u_heads)):
                        common = u_heads[j] >> 4
                        add_n = u_heads[j] & 15
                        for k in range(common):
                            rev_buf[k] = prev_k[k]
                        if add_n:
                            w_u = u_steps[i_us]
                            i_us += 1
                            if common < prev_len:
                                w_u += prev_k[common]
                            rev_buf[common] = w_u
                            for k in range(common + 1, common + add_n):
                                rev_buf[k] = u_tails[i_ut]
                                i_ut += 1
                        prev_len = common + add_n
                        for k in range(prev_len):
                            prev_k[k] = rev_buf[k]
                            keys_flat_arr.append(rev_buf[k])
                n_rows_d = len(keys_flat_arr) // d

            if not len(keys_flat_arr):
                keys_flat_arr.append(0)
            keys_flat: cython.uint[::1] = keys_flat_arr
            sz_p: cython.uint[::1] = _decode(sz_p_b)
            sz_gp: cython.uint[::1] = _decode(sz_gp_b)
            sz_lit: cython.uint[::1] = _decode(sz_lit_b)
            lb_p: cython.uint[::1] = _decode(lb_p_b)
            lb_gp: cython.uint[::1] = _decode(lb_gp_b)
            lb_lit: cython.uint[::1] = _decode(lb_lit_b)
            cn_p: cython.uint[::1] = _decode(cn_p_b)
            cn_gp: cython.uint[::1] = _decode(cn_gp_b)
            cn_lit: cython.uint[::1] = _decode(cn_lit_b)
            i_sz_p = i_sz_gp = i_sz_lit = 0
            i_lb_p = i_lb_gp = i_lb_lit = 0
            i_cn_p = i_cn_gp = i_cn_lit = 0
            mask_pos = 0
            wide_cache = {}
            gp_wide_cache = {}

            for r_idx in range(n_rows_d):
                # Reconstruct forward key and write header into fdata[pos]
                cur_starts.append(pos)
                fdata[pos] = d
                for j in range(d):
                    w_u = keys_flat[r_idx * d + j]
                    fdata[pos + 1 + j] = w_u
                    fwd_list[d - 1 - j] = w_u
                key = key_type(fwd_list[:d])
                slot = hash(key) & mask
                while fslots[slot]:
                    slot = (slot + 1) & mask
                fslots[slot] = pos
                row_hdr = pos + d + 1

                # Collect (w, c) items from parent, grandparent, literals
                rsz = 0
                big_items = None

                if d > 0:
                    p_pos = ft.find(key[1:])
                else:
                    p_pos = 0

                if p_pos:
                    psz = fdata[p_pos]
                    if psz <= 64:
                        for j in range(psz):
                            pw[j] = fdata[p_pos + 1 + 2 * j]
                            pc[j] = fdata[p_pos + 1 + 2 * j + 1]
                        for j in range(1, psz):
                            kw = pw[j]
                            kc = pc[j]
                            k = j - 1
                            while k >= 0 and (pc[k] < kc or (pc[k] == kc and pw[k] > kw)):
                                pw[k + 1] = pw[k]
                                pc[k + 1] = pc[k]
                                k -= 1
                            pw[k + 1] = kw
                            pc[k + 1] = kc
                        if mask_thresh > 0 and psz <= mask_thresh:
                            for j in range(psz):
                                if (mask_bytes_o[mask_pos >> 3] >> (mask_pos & 7)) & 1:
                                    w_u = pw[j]
                                    c_u = cn_p[i_cn_p]
                                    i_cn_p += 1
                                    if big_items is None and rsz < 64:
                                        rw[rsz] = w_u
                                        rc[rsz] = c_u
                                        rsz += 1
                                    else:
                                        if big_items is None:
                                            big_items = [(rw[k], rc[k]) for k in range(rsz)]
                                        big_items.append((w_u, c_u))
                                mask_pos += 1
                        else:
                            n_p = sz_p[i_sz_p]
                            i_sz_p += 1
                            last = 0
                            for j in range(n_p):
                                last += lb_p[i_lb_p]
                                i_lb_p += 1
                                w_u = pw[last]
                                c_u = cn_p[i_cn_p]
                                i_cn_p += 1
                                if big_items is None and rsz < 64:
                                    rw[rsz] = w_u
                                    rc[rsz] = c_u
                                    rsz += 1
                                else:
                                    if big_items is None:
                                        big_items = [(rw[k], rc[k]) for k in range(rsz)]
                                    big_items.append((w_u, c_u))
                    else:
                        p_arr: cython.uint[::1] = _parent_sorted_wide(ft, p_pos, wide_cache)
                        n_p = sz_p[i_sz_p]
                        i_sz_p += 1
                        last = 0
                        for j in range(n_p):
                            last += lb_p[i_lb_p]
                            i_lb_p += 1
                            w_u = p_arr[last]
                            c_u = cn_p[i_cn_p]
                            i_cn_p += 1
                            if big_items is None and rsz < 64:
                                rw[rsz] = w_u
                                rc[rsz] = c_u
                                rsz += 1
                            else:
                                if big_items is None:
                                    big_items = [(rw[k], rc[k]) for k in range(rsz)]
                                big_items.append((w_u, c_u))
                else:
                    n_p = sz_p[i_sz_p]
                    i_sz_p += 1
                    if n_p:
                        raise ValueError("Missing parent for ranked entries")

                if d > 1:
                    n_gp = sz_gp[i_sz_gp]
                    i_sz_gp += 1
                    if n_gp:
                        gp_pos = ft.find(key[2:])
                        if not gp_pos:
                            raise ValueError("Missing grandparent for ranked entries")
                        gsz = fdata[gp_pos]
                        if gsz <= 64:
                            for j in range(gsz):
                                pw[j] = fdata[gp_pos + 1 + 2 * j]
                                pc[j] = fdata[gp_pos + 1 + 2 * j + 1]
                            for j in range(1, gsz):
                                kw = pw[j]
                                kc = pc[j]
                                k = j - 1
                                while k >= 0 and (pc[k] < kc or (pc[k] == kc and pw[k] > kw)):
                                    pw[k + 1] = pw[k]
                                    pc[k + 1] = pc[k]
                                    k -= 1
                                pw[k + 1] = kw
                                pc[k + 1] = kc
                            last = 0
                            for j in range(n_gp):
                                last += lb_gp[i_lb_gp]
                                i_lb_gp += 1
                                w_u = pw[last]
                                c_u = cn_gp[i_cn_gp]
                                i_cn_gp += 1
                                if big_items is None and rsz < 64:
                                    rw[rsz] = w_u
                                    rc[rsz] = c_u
                                    rsz += 1
                                else:
                                    if big_items is None:
                                        big_items = [(rw[k], rc[k]) for k in range(rsz)]
                                    big_items.append((w_u, c_u))
                        else:
                            gp_arr: cython.uint[::1] = _parent_sorted_wide(ft, gp_pos, gp_wide_cache)
                            last = 0
                            for j in range(n_gp):
                                last += lb_gp[i_lb_gp]
                                i_lb_gp += 1
                                w_u = gp_arr[last]
                                c_u = cn_gp[i_cn_gp]
                                i_cn_gp += 1
                                if big_items is None and rsz < 64:
                                    rw[rsz] = w_u
                                    rc[rsz] = c_u
                                    rsz += 1
                                else:
                                    if big_items is None:
                                        big_items = [(rw[k], rc[k]) for k in range(rsz)]
                                    big_items.append((w_u, c_u))

                n_lit = sz_lit[i_sz_lit]
                i_sz_lit += 1
                if n_lit:
                    last = 0
                    for j in range(n_lit):
                        last += lb_lit[i_lb_lit]
                        i_lb_lit += 1
                        w_u = last
                        c_u = cn_lit[i_cn_lit]
                        i_cn_lit += 1
                        if big_items is None and rsz < 64:
                            rw[rsz] = w_u
                            rc[rsz] = c_u
                            rsz += 1
                        else:
                            if big_items is None:
                                big_items = [(rw[k], rc[k]) for k in range(rsz)]
                            big_items.append((w_u, c_u))

                # Sort ascending by symbol and write into fdata
                if big_items is None:
                    for j in range(1, rsz):
                        kw = rw[j]
                        kc = rc[j]
                        k = j - 1
                        while k >= 0 and rw[k] > kw:
                            rw[k + 1] = rw[k]
                            rc[k + 1] = rc[k]
                            k -= 1
                        rw[k + 1] = kw
                        rc[k + 1] = kc
                    fdata[row_hdr] = rsz
                    pos = row_hdr + 1
                    for j in range(rsz):
                        fdata[pos] = rw[j]
                        fdata[pos + 1] = rc[j]
                        pos += 2
                    if rsz >= 32 or d <= 1:
                        row_dict = {}
                        for j in range(rsz):
                            row_dict[rw[j]] = rc[j]
                        ft.rows[key] = row_dict
                else:
                    big_items.sort()
                    rsz = len(big_items)
                    fdata[row_hdr] = rsz
                    pos = row_hdr + 1
                    row_dict = {}
                    for w_u, c_u in big_items:
                        fdata[pos] = w_u
                        fdata[pos + 1] = c_u
                        pos += 2
                        row_dict[w_u] = c_u
                    ft.rows[key] = row_dict

            cursors[ti] = pos
        level_starts = next_starts

    for ti in range(n_tables):
        ft = fts[ti]
        if cursors[ti] != len(ft.data):
            raise ValueError("Unexpected count table length")
    return fts


def load_levels(blob):
    """Expand hierarchical packed count tables into FrozenCounts (Cython) or dicts."""
    if cython.compiled:
        return _load_levels_frozen(blob)
    else:
        from ._tables import unpack_levels
        return unpack_levels(blob)


def index_rows(table):
    """Index wide rows in columns. Small rows stay in the dictionary."""
    index = {}
    if cython.compiled:
        if isinstance(table, FrozenCounts):
            table = table.hot
        for h, row in table.items():
            if len(row) >= 32:
                reserved = 0.0
                values = array('d')
                for n in row.values():
                    discount = 0.78 if n == 1 else 1.15 if n == 2 else 1.4
                    reserved += discount
                    values.append(n - discount)
                index[h] = (array('i', row), values, float(sum(row.values())), reserved)
    return index


def _backoff(table, history: tuple, size, index: dict, depth: cython.uchar[::1] = None):
    """Interpolate discounted counts, leaving residual mass for the unigram prior."""
    if cython.compiled:
        cython.declare(extra=double[::1], w=Py_ssize_t, count=cython.long,
                       row=dict, start=Py_ssize_t, discount=double, scale=double, reserved=double,
                       labels=cython.int[::1], values=double[::1], i=Py_ssize_t, total=double,
                       pos=Py_ssize_t, sz=Py_ssize_t, tot_i=cython.longlong,
                       p=Py_ssize_t, end_p=Py_ssize_t)
        extra = array('d', [0.0]) * size
    else:
        extra = defaultdict(float)
    longest: dict = {}
    order: Py_ssize_t = 0
    mass: float = 1.0
    if cython.compiled and isinstance(table, FrozenCounts):
        ft: FrozenCounts = table
        fdata: cython.uint[::1] = ft.data
        for start in range(len(history)):
            sub = history[start:]
            idx_row = index.get(sub)
            if idx_row is not None:
                if not order:
                    order = len(history) - start
                    longest = ft.rows[sub]
                labels, values, total, reserved = idx_row
                scale = mass / total
                for i in range(len(labels)):
                    w = labels[i]
                    if depth is not None and not extra[w]:
                        depth[w] = len(history) - start
                    extra[w] += values[i] * scale
                mass = reserved * scale
                continue
            pos = ft.find(sub)
            if not pos:
                continue
            sz = fdata[pos]
            if not sz:
                continue
            end_p = pos + 1 + 2 * sz
            if not order:
                order = len(history) - start
                longest = ft.rows.get(sub)
                if longest is None:
                    longest = {}
                    for p in range(pos + 1, end_p, 2):
                        longest[fdata[p]] = fdata[p + 1]
            tot_i = 0
            for p in range(pos + 1, end_p, 2):
                tot_i += fdata[p + 1]
            scale = mass / float(tot_i)
            reserved = 0.0
            for p in range(pos + 1, end_p, 2):
                w = fdata[p]
                count = fdata[p + 1]
                discount = 0.78 if count == 1 else 1.15 if count == 2 else 1.4
                if depth is not None and not extra[w]:
                    depth[w] = len(history) - start
                extra[w] += (count - discount) * scale
                reserved += discount
            mass = reserved * scale
        return extra, mass, longest, order

    for start in range(len(history)):
        sub = history[start:]
        row = table.get(sub)
        if row:
            if not order:
                longest = row
                order = len(history) - start
            if cython.compiled and len(row) >= 32:
                labels, values, total, reserved = index[sub]
                scale = mass / total
                for i in range(len(labels)):
                    w = labels[i]
                    if depth is not None and not extra[w]:
                        depth[w] = len(history) - start
                    extra[w] += values[i] * scale
                mass = reserved * scale
                continue
            scale = mass / float(sum(row.values()))
            reserved = 0.0
            for w, count in row.items():
                discount = 0.78 if count == 1 else 1.15 if count == 2 else 1.4
                if depth is not None and not extra[w]:
                    depth[w] = len(history) - start
                extra[w] += (count - discount) * scale
                reserved += discount
            mass = reserved * scale
    if not cython.compiled:
        extra.pop(UNK, None)
    return extra, mass, longest, order


def add_topic(self, literal: Py_ssize_t):
    """Visit one word's document cues at its first literal mention."""
    indices: cython.int[::1] = self.topics[literal][0]
    values: double[::1] = self.topics[literal][1]
    sums: double[::1] = self.topic
    peaks: double[::1] = self.peaks
    j: Py_ssize_t
    w: Py_ssize_t
    for j in range(len(indices)):
        w = indices[j]
        sums[w] += values[j]
        peaks[w] = max(peaks[w], values[j])


def cue_rows(table, raw, size, document=False):
    """Index sparse, signed association scores by the earlier token."""
    if document:
        rows = [(array("i"), array("d"))] * size
        for (u, total), counts in table.items():
            rows[u] = (array('i', counts.keys()), array('d', (
                log((n + 0.2) / (total * raw[w] + 0.2)) for w, n in counts.items())))
        return rows
    if not cython.compiled:
        rows = [[] for _ in range(size)]
        for (u, total), counts in table.items():
            rows[u] = [(w, log((n + 0.2) / (total * raw[w] + 0.2))) for w, n in counts.items()]
        return rows
    offsets, words, values = array('i'), array('i'), array('d')
    for (u, total), counts in table.items():
        if u < len(offsets):
            raise ValueError("Cue rows must be sorted by source")
        while len(offsets) <= u:
            offsets.append(len(words))
        for w, n in counts.items():
            words.append(w)
            values.append(log((n + 0.2) / (total * raw[w] + 0.2)))
    while len(offsets) <= size:
        offsets.append(len(words))
    return offsets, words, values


@cython.boundscheck(False)
@cython.wraparound(False)
def _summarize(table, history: tuple, size: Py_ssize_t):
    """Sum signed evidence and retain the strongest positive cue separately."""
    if cython.compiled:
        offsets: cython.int[::1] = table[0]
        words: cython.int[::1] = table[1]
        values: double[::1] = table[2]
        totals: double[::1] = _buffer(size)
        peaks: double[::1] = _buffer(size)
        cython.declare(i=Py_ssize_t, w=Py_ssize_t, u=Py_ssize_t, v=double)
        for u in history:
            for i in range(offsets[u], offsets[u + 1]):
                w = words[i]
                v = values[i]
                totals[w] += v
                peaks[w] = v if v > peaks[w] else peaks[w]
    else:
        totals, peaks = [0.0] * size, [0.0] * size
        for u in history:
            for w, v in table[u]:
                totals[w] += v
                if v > peaks[w]:
                    peaks[w] = v
    return totals, peaks


def _choice(self, weights: double[::1], first: Py_ssize_t, factor: double[::1]):
    """Sample from the base run distribution before redistributing name mass."""
    groups: list = self.groups
    mass: float = 0.0
    c: Py_ssize_t
    i: Py_ssize_t
    for i in range(len(weights)):
        c = groups[first + i]
        mass += weights[i] * factor[c]
    threshold: float = mass * self.rng.random()
    for i in range(len(weights)):
        c = groups[first + i]
        threshold -= weights[i] * factor[c]
        if threshold < 0:
            return first + i
    return UNK


@cython.boundscheck(False)
@cython.wraparound(False)
def update_spectral(doc_R: Py_ssize_t, em_K: Py_ssize_t, j: Py_ssize_t,
                    dw_c: double, idf_j: double,
                    doc_V_proj: double[::1], doc_vec: double[::1], loc_vec: double[::1],
                    em_log_ratio: double[::1], em_logp: double[::1]):
    """Update causal global/local SVD vectors and EM topic log-posteriors for committed word j."""
    if cython.compiled:
        cython.declare(r=Py_ssize_t, k=Py_ssize_t, off=Py_ssize_t, dw=double, vp=double)
    if doc_R > 0:
        dw = dw_c * idf_j
        off = j * doc_R
        for r in range(doc_R):
            vp = doc_V_proj[off + r]
            doc_vec[r] += dw * vp
            loc_vec[r] = 0.88 * loc_vec[r] + idf_j * vp
    if em_K > 0:
        off = j * em_K
        for k in range(em_K):
            em_logp[k] += dw_c * em_log_ratio[off + k]


@cython.boundscheck(False)
@cython.wraparound(False)
def _spectral_prepare(self):
    """Compute normalized global/local spectral vectors and active EM posteriors once per boundary."""
    if cython.compiled:
        cython.declare(R=Py_ssize_t, K=Py_ssize_t, r=Py_ssize_t, k=Py_ssize_t, n_em=Py_ssize_t,
                       ng=double, nl=double, inv_g=double, inv_l=double, mx=double, zs=double, p=double)
    self._doc_norm = self._loc_norm = self._em_entropy = 0.0
    use_g = False
    use_l = False
    ug = None
    ul = None
    if self.doc_R > 0:
        R = self.doc_R
        doc_vec: double[::1] = self.doc_vec
        loc_vec: double[::1] = self.loc_vec
        ng = 0.0
        nl = 0.0
        for r in range(R):
            ng += doc_vec[r] * doc_vec[r]
            nl += loc_vec[r] * loc_vec[r]
        self._doc_norm, self._loc_norm = sqrt(ng), sqrt(nl)
        if ng > 1e-12:
            use_g = True
            inv_g = 1.0 / sqrt(ng + 0.05)
            ug_buf: double[::1] = self.doc_ug
            for r in range(R):
                ug_buf[r] = doc_vec[r] * inv_g
            ug = self.doc_ug
        if nl > 1e-12:
            use_l = True
            inv_l = 1.0 / sqrt(nl + 0.05)
            ul_buf: double[::1] = self.doc_ul
            for r in range(R):
                ul_buf[r] = loc_vec[r] * inv_l
            ul = self.doc_ul
    em_act_k = None
    em_act_p = None
    n_em = 0
    if self.em_K > 0 and self.em_n >= 1:
        K = self.em_K
        em_lp: double[::1] = self.em_logp
        mx = em_lp[0]
        for k in range(1, K):
            if em_lp[k] > mx:
                mx = em_lp[k]
        em_ps: double[::1] = self.em_ps
        zs = 0.0
        for k in range(K):
            p = exp(0.50 * (em_lp[k] - mx))
            em_ps[k] = p
            zs += p
        em_k_buf: cython.int[::1] = self.em_act_k
        em_p_buf: double[::1] = self.em_act_p
        entropy: double = 0.0
        for k in range(K):
            p = em_ps[k] / zs
            if p > 1e-4:
                em_k_buf[n_em] = k
                em_p_buf[n_em] = p
                n_em += 1
                entropy -= p * log(p)
        self._em_entropy = entropy
        em_act_k = self.em_act_k
        em_act_p = self.em_act_p
    return use_g, ug, use_l, ul, em_act_k, em_act_p, n_em


@cython.boundscheck(False)
@cython.wraparound(False)
def _apply_spectral(self, weights: double[::1], first: Py_ssize_t, share: double[::1],
                    position: float, prep):
    """Apply global and local document vectors and the EM lift."""
    use_g, ug_arr, use_l, ul_arr, em_k_arr, em_p_arr, n_em_in = prep
    has_em: cython.bint = n_em_in > 0
    if not (use_g or use_l or has_em):
        return
    if cython.compiled:
        cython.declare(V=Py_ssize_t, R=Py_ssize_t, j=Py_ssize_t, r=Py_ssize_t,
                       w=Py_ssize_t, off=Py_ssize_t, a=Py_ssize_t, n_em=Py_ssize_t,
                       tag_j=Py_ssize_t, dg=double, dl=double, mix=double, el=double,
                       adj=double, sh=double, rep=cython.bint, both_gl=cython.bint,
                       b0=double, b1=double, b2=double, b3=double,
                       b4=double, b5=double, b6=double, b7=double, b8=double, b9=double,
                       g_base=double)
    beta: double[::1] = self.spectral_mix
    b0, b1, b2, b3 = beta[0], beta[1], beta[2], beta[3]
    b4, b5, b6, b7, b8, b9 = beta[4], beta[5], beta[6], beta[7], beta[8], beta[9]
    if not (b0 or b1 or b2 or b3 or b4 or b5 or b6 or b7 or b8 or b9):
        return

    V = len(weights)
    R = self.doc_R
    tag_j = self.tag - first if self.tag >= first else -1
    seen: cython.int[::1] = self.seen

    ug: double[::1] = ug_arr if use_g else _buffer(1)
    ul: double[::1] = ul_arr if use_l else _buffer(1)
    V_score: cython.float[::1] = self.doc_V_score if (use_g or use_l) else array('f', [0.0])
    v0: cython.float[::1] = self.doc_v0 if use_g else array('f', [0.0])
    em_ratios: cython.float[::1] = self.em_ratios if has_em else array('f', [0.0])
    em_k: cython.int[::1] = em_k_arr if has_em else array('i', [0])
    em_p: double[::1] = em_p_arr if has_em else _buffer(1)
    n_em = n_em_in
    global_on: cython.bint = use_g
    local_on: cython.bint = use_l
    both_gl = global_on and local_on
    g_base = b0 + b3 * position

    # Accumulate in small contiguous tiles without changing summation order.
    W: Py_ssize_t = 16
    K: Py_ssize_t = self.em_K
    h: Py_ssize_t
    start: Py_ssize_t
    coeff: double
    combined: double[::1] = _buffer(R)
    if both_gl:
        for r in range(R):
            combined[r] = g_base * ug[r] + b4 * ul[r]
    # More than one separator prefix may predict a word at this position.
    # Only committing a word changes either projection.
    dots: double[::1] = self.doc_dots
    mixes: double[::1] = self.em_mixes
    if self.projected_at != self.position:
        for start in range(0, V, 16):
            for h in range(16):
                dots[start + h] = mixes[start + h] = 0.0
            if both_gl:
                for r in range(R):
                    coeff = combined[r]
                    off = start * R + r * 16
                    for h in range(16):
                        dots[start + h] += coeff * V_score[off + h]
            if has_em:
                for a in range(n_em):
                    coeff = em_p[a]
                    off = start * K + em_k[a] * 16
                    for h in range(16):
                        mixes[start + h] += coeff * em_ratios[off + h]
        if has_em:
            for j in range(V):
                mix = mixes[j]
                mixes[j] = max(-4.0, min(4.0, log(mix))) if mix > 1e-6 else 0.0
        self.projected_at = self.position

    for start in range(0, V, 16):
        for h in range(min(V - start, W)):
            j = start + h
            if j == tag_j or not weights[j]:
                continue
            w = first + j
            rep = seen[w] >= 0
            sh = share[w]
            adj = 0.0
            if both_gl and not rep and sh == 0.0:
                adj = dots[j] + v0[j] * b6
            else:
                if global_on:
                    dg = 0.0
                    for r in range(R):
                        dg += ug[r] * V_score[start * R + r * W + h]
                    adj += dg * (g_base + (b1 if rep else 0.0) + b2 * sh)
                    adj += v0[j] * (b6 + (b7 if rep else 0.0))
                if local_on:
                    dl = 0.0
                    for r in range(R):
                        dl += ul[r] * V_score[start * R + r * W + h]
                    adj += dl * (b4 + (b5 if rep else 0.0))
            if has_em:
                adj += mixes[j] * (b8 + (b9 if rep else 0.0))
            if adj != 0.0:
                if adj > 6.0:
                    adj = 6.0
                elif adj < -6.0:
                    adj = -6.0
                weights[j] *= exp(adj)


def _spectral_for_word(self, w: Py_ssize_t, first: Py_ssize_t, V: Py_ssize_t, prep):
    """Evaluate (dg, dl, v0, em_lift) for a single candidate word during pilot training."""
    if w == self.tag or w < first:
        return 0.0, 0.0, 0.0, 0.0
    use_g, ug, use_l, ul, em_k, em_p, n_em = prep
    j = w - first
    dg = dl = v0_val = em_l = 0.0
    if use_g or use_l:
        R = self.doc_R
        V_score = self.doc_V_score
        if use_g:
            for r in range(R):
                dg += ug[r] * V_score[(j // 16 * R + r) * 16 + j % 16]
            v0_val = self.doc_v0[j]
        if use_l:
            for r in range(R):
                dl += ul[r] * V_score[(j // 16 * R + r) * 16 + j % 16]
    if n_em > 0:
        mix = 0.0
        em_ratios = self.em_ratios
        K = self.em_K
        for a in range(n_em):
            mix += em_p[a] * em_ratios[(j // 16 * K + em_k[a]) * 16 + j % 16]
        if mix > 1e-6:
            em_l = log(mix)
            if em_l > 4.0:
                em_l = 4.0
            elif em_l < -4.0:
                em_l = -4.0
    return dg, dl, v0_val, em_l


@cython.boundscheck(False)
def _context(self, weights: double[::1], first: Py_ssize_t, factor: double[::1],
             share: double[::1], strength: double[::1], position: float,
             speech: cython.bint, history: tuple, target: Py_ssize_t):
    """Fit or apply short-range, long-range and document cue interactions."""
    if cython.compiled:
        cython.declare(near_sums=double[::1], near_peaks=double[::1],
                       far_sums=double[::1], far_peaks=double[::1],
                       w=Py_ssize_t, j=Py_ssize_t, x=double, y=double, z=double, t=double,
                       boost=double, rep=double, hit=double, topic=double, peak=double,
                       rate=double, evidence=double, spec=double, near=double, far=double, doc=double)
    size: Py_ssize_t = first + len(weights)
    training: cython.bint = target != 0
    near_sums, near_peaks = _summarize(self.near, history[-10:-3], size)
    far_sums, far_peaks = _summarize(self.far, history[-40:-10], size)
    seen: cython.int[::1] = self.seen
    tag: Py_ssize_t = self.tag
    rates: double[::1] = self.log_freq
    specificity: double[::1] = self.specificity
    totals: double[::1] = self.topic
    peaks: double[::1] = self.peaks

    if training:
        # Sample up to 2 independent negatives from q for lower-variance IRLS estimation
        pairs_out = []
        for _ in range(2):
            other = _choice(self, weights, first, factor)
            if not other or other == target:
                continue
            selected = (target, other)
            rows = []
            for w in selected:
                x, y, z, t = near_sums[w], near_peaks[w], far_sums[w], far_peaks[w]
                topic = totals[w]
                peak = peaks[w]
                rep = seen[w] >= 0 and w != tag
                hit = share[w]
                evidence = strength[w]
                rate = rates[w]
                spec = specificity[w]
                rows.append([
                    x, x * position, x * speech, x * hit, x * rep,
                    y, y * rep, y * hit, y * evidence, y * rate,
                    z, z * position, z * speech, z * rep, z * rate,
                    t, t * rep, t * speech, t * rate, t * t,
                    topic, topic * position, topic * rep,
                    peak, peak * rep, peak * rate, peak * spec, peak * peak, peak * evidence,
                    y * t, y * peak, t * peak,
                ])
            pairs_out.append((selected, rows))
        return pairs_out

    if cython.compiled:
        cython.declare(coef=cython.double[32])
        for j in range(32):
            coef[j] = self.word_mixer[j]  # noqa: F821 - Cython stack array
    else:
        coef = tuple(self.word_mixer[:32])
    near_bias: float = coef[0] + coef[1] * position + coef[2] * speech
    far_bias: float = coef[10] + coef[11] * position + coef[12] * speech
    far_peak: float = coef[15] + coef[17] * speech
    topic_bias: float = coef[20] + coef[21] * position
    at: Py_ssize_t
    for at in range(size - first):
        w = first + at
        x, y, z, t = near_sums[w], near_peaks[w], far_sums[w], far_peaks[w]
        topic = totals[w]
        peak = peaks[w]
        if not (y + t + peak or x or z or topic):
            continue
        rep = seen[w] >= 0 and w != tag
        hit = share[w]
        evidence = strength[w]
        rate = rates[w]
        spec = specificity[w]
        near = x * (near_bias + coef[3] * hit + coef[4] * rep)
        near += y * (coef[5] + coef[6] * rep + coef[7] * hit + coef[8] * evidence + coef[9] * rate)
        far = z * (far_bias + coef[13] * rep + coef[14] * rate)
        far += t * (far_peak + coef[16] * rep + coef[18] * rate + coef[19] * t)
        doc = topic * (topic_bias + coef[22] * rep)
        doc += peak * (coef[23] + coef[24] * rep + coef[25] * rate + coef[26] * spec
                       + coef[27] * peak + coef[28] * evidence)
        boost = near + far + doc + coef[29] * y * t + (coef[30] * y + coef[31] * t) * peak
        weights[w - first] *= exp(-6.0 if boost < -6.0 else 6.0 if boost > 6.0 else boost)
    return None


def _adapt(self, weights: double[::1], first: Py_ssize_t, h: tuple, quoted, factor: double[::1],
           lift: double[::1], strength: double[::1], share: double[::1], position: float,
           pooled: double[::1], orders: cython.uchar[::1], past: tuple, target: Py_ssize_t,
           layout, matched: dict, slot, lex_len: Py_ssize_t, avals, sentb: Py_ssize_t):
    """Condition recurrence, discourse, skip, and spectral evidence on what the prefix explains."""
    if cython.compiled:
        cython.declare(w=Py_ssize_t, n=Py_ssize_t, boost=double, prior=double, mass=double,
                       rate=double, burst=double, age=double, pair=double, p=double,
                       cue=double, overlap=double)
    apply_odds(self, weights, first, 1 if quoted else 0, sentb)
    freq: double[::1] = self.log_freq
    count: dict = self.count
    specificity: double[::1] = self.specificity
    other: list = self.other_case
    triples: dict = self.trigram.get(h[-2:], {})
    alt: Py_ssize_t
    distance: float
    seen: cython.int[::1] = self.seen
    tag: Py_ssize_t = self.tag
    group: Py_ssize_t
    last: Py_ssize_t = h[-1]
    followers: dict = self.bigram.get(last, {})
    repeats: list = self.burst
    groups: list = self.groups
    before: Py_ssize_t = h[-2]
    speech: cython.bint = quoted
    now: Py_ssize_t = self.position
    beta: double[::1] = self.repeat_mix
    slot_await = slot.awaiting
    slot_quoted = slot.quoted
    slot_age = slot.age
    slot_sip = slot.sentences_in_paragraph
    slot_nrec = slot.recent_count
    slot_followed_cls = slot.follower_class
    slot_eff_followed = slot.follower
    slot_next_sent = slot.sentence
    ent_active: cython.bint = self.entity_active
    eb: double[::1] = self.entity_mix
    word_sent: dict = self.s_word_sent
    copy_features(self, first, share, strength, speech, lex_len)

    # 1. Within-story recurrences, bigram, trigram, other_case
    for w, n in count.items():
        rate = freq[w]
        burst = repeats[w]
        age = now - float(seen[w])
        pair = log1p(followers.get(w, 0))
        group = groups[w]
        distance = log1p(age)
        boost = 0.76 + 1.29 * burst + 0.044 * rate * rate
        boost += (0.5 - 0.255 * (burst + rate)) * log1p(n)
        boost += 0.44 * position * (1 - 0.32 * distance)
        boost += 0.69 * pair * (1 + 5 * (1 - share[w]))
        boost += 0.25 * speech + 0.05 * (lift[group] - strength[w])
        boost -= 0.33 * (age < 5) + 1.1 * (w == last) + 0.55 * (w == before)
        boost += beta[0] + beta[1] * specificity[w] + beta[2] * lift[group] + beta[3] * speech
        boost += beta[4] * orders[w] + beta[5] * pooled[group] + beta[6] * burst * burst
        boost += distance * (beta[7] + beta[8] * rate + beta[9] * speech)
        boost += pair * (beta[10] * strength[w] + beta[11] * share[w]
                         + beta[12] * pooled[group] + beta[13] * rate + beta[14] * burst)
        boost += log1p(triples.get(w, 0)) * (beta[15] + beta[16] * strength[w] + beta[17] * rate)
        boost += beta[18] * log1p(n) * speech
        if ent_active:
            once = 1.0 if n == 1 else 0.0
            multi = 1.0 if n >= 2 else 0.0
            sent_w = word_sent.get(w, -9)
            recent_sent = 1.0 if sent_w >= slot_next_sent - 1 else 0.0
            same_sent = 1.0 if sent_w == slot_next_sent else 0.0
            aw = 1.0 if slot_await else 0.0
            qw = 1.0 if slot_quoted else 0.0
            age_s = slot_age
            if age_s > 8:
                age_s = 8
            age_s = age_s / 8.0
            fh = 1.0 if slot_eff_followed and w == slot_eff_followed else 0.0
            fch = 1.0 if slot_eff_followed and slot_followed_cls == groups[w] - first else 0.0
            boost += (eb[0] * once + eb[1] * multi + eb[2] * recent_sent + eb[3] * same_sent
                      + eb[4] * once * aw + eb[5] * multi * aw + eb[6] * recent_sent * aw
                      + eb[7] * once * qw + eb[8] * multi * qw
                      + eb[9] * recent_sent * qw + eb[10] * age_s + eb[11] * fh + eb[12] * fch)
        weights[w - first] *= exp(boost)
        alt = other[w]
        if alt >= first:
            weights[alt - first] *= exp(beta[19] * log1p(n))

    # 2. Skip bigrams, case-folded pairs and pronoun cues
    if beta[20]:
        sk2_row = self.skip2.get(before)
        if sk2_row:
            for w, n in sk2_row.items():
                weights[w - first] *= exp(beta[20] * log1p(n) * (1.0 - share[w]))
    if beta[21]:
        lbi_row = self.lower_bigram.get(self.last_lower)
        if lbi_row:
            names = self.names
            l2i = self.lower_to_ids
            for lw, n in lbi_row.items():
                lc = beta[21] * log1p(n)
                for w in l2i.get(lw, ()):
                    if w not in followers and w not in names:
                        weights[w - first] *= exp(lc)
    if beta[22] or beta[23]:
        tot_g = self.masc_ev + self.fem_ev
        if beta[22] and tot_g > 0.3:
            lm = beta[22] * log(((self.masc_ev + 1.2) / (tot_g + 2.4)) / 0.5)
            lf = beta[22] * log(((self.fem_ev + 1.2) / (tot_g + 2.4)) / 0.5)
            em_v = exp(lm)
            ef_v = exp(lf)
            for w in self.masc_pro:
                weights[w - first] *= em_v
            for w in self.fem_pro:
                weights[w - first] *= ef_v
        if beta[23] and (self.plur_ev + tot_g) > 0.3:
            lp = beta[23] * log(((self.plur_ev + 0.8) / (self.plur_ev + tot_g + 2.4)) / 0.3333333333333333)
            ep_v = exp(lp)
            for w in self.plur_pro:
                weights[w - first] *= ep_v

    # 3. Skip pairs
    near, far, pairs, fallback = self.skips
    row = pairs.get((h[-3], h[-1]))
    if row is None:
        row = fallback.get((groups[h[-3]], groups[h[-1]]), ())
    hint_rows = near.get(h[-2], ()), far.get(h[-3], ()), row
    beta = self.skip_mix
    for hints in hint_rows:
        for w, cue in hints:
            rate = freq[w]
            overlap = share[w] + 0.5 * (seen[w] >= 0 and w != tag)
            boost = 2.2 + 1.28 * (1 - overlap + 0.08 * (rate - strength[w]))
            boost += beta[0] + beta[1] * cue + beta[2] * rate + beta[3] * speech
            boost += beta[6] * (seen[w] >= 0 and w != tag)
            if hints is row:
                boost += beta[4] + beta[5] * rate
            weights[w - first] *= exp(cue * boost)

    # 4. Pooled name bucket
    if self.names:
        beta = self.name_mix
        boost = (2.17 + beta[1]) * log1p(len(self.mentions)) - 0.25 + beta[0]
        boost += beta[2] * bool(self.mentions) + beta[3] * speech + beta[4] * position
        group = groups[tag]
        boost += 0.17 * lift[group] - 0.11 * strength[tag]
        if self.name_slot_active:
            nb: double[::1] = self.name_slot_mix
            aw = 1.0 if slot_await else 0.0
            qw = 1.0 if slot_quoted else 0.0
            age10 = slot_age
            if age10 > 10:
                age10 = 10
            age10 = age10 / 10.0
            nrec4 = slot_nrec
            if nrec4 > 4:
                nrec4 = 4
            nrec4 = nrec4 / 4.0
            sip3 = slot_sip
            if sip3 > 3:
                sip3 = 3
            sip3 = sip3 / 3.0
            boost += nb[0] * aw + nb[1] * aw * qw + nb[2] * age10 + nb[3] * nrec4 + nb[4] * sip3
        weights[tag - first] *= exp(boost)

    # 5. Multi-band cues, spectral document model and EM topics
    prep = _spectral_prepare(self)
    pair_list = _context(self, weights, first, factor, share, strength, position, speech, past, target)
    if pair_list:
        V = len(weights)
        for pair_rows in pair_list:
            sel = pair_rows[0]
            spec_pair = (_spectral_for_word(self, sel[0], first, V, prep),
                         _spectral_for_word(self, sel[1], first, V, prep))
            self._collect(pair_rows, h, speech, position, lift, pooled, strength, share, orders,
                          hint_rows, layout, matched, spec_pair, slot, avals, sentb)
    elif not target:
        if self.has_gate or self.learning_gate:
            rep0, new0, _ = _word_totals(self, weights, factor)
            self.pre_repeat = rep0 / (rep0 + new0 + 1e-30)
        _apply_spectral(self, weights, first, share, position, prep)

    # Word calibration predicts the pooled name label. Apply its
    # multiplier before splitting name mass. Literal copying happens later.
    feats: dict = self.copy_feat
    if feats:
        beta_c: double[::1] = self.copy_mix
        for w, fv in feats.items():
            score: float = 0.0
            for j in range(len(fv)):
                score += beta_c[j] * fv[j]
            if score < -6.0:
                score = -6.0
            elif score > 6.0:
                score = 6.0
            weights[w - first] *= exp(score)

    recent: list = []
    if self.names:
        mass = weights[tag - first]
        if not self.mentions:
            for idx, p in self.name_list:
                weights[idx] = mass * p
        else:
            aw_i = 1 if slot_await else 0
            qw_i = 1 if slot_quoted else 0
            age_raw_v = slot_age
            age_b = 0 if age_raw_v == 0 else (1 if age_raw_v <= 2 else 2)
            ci = (aw_i * 2 + qw_i) * 3 + age_b
            theta = self.name_theta[ci]
            p0 = 1.0 / (1.0 + exp(-(-2.9444389791664403 + self.name_delta[ci])))
            prior = p0 * mass
            recent_pool = (1.0 - p0) * mass
            mentions = self.mentions
            S = 0.0
            for nm_c in mentions.values():
                S += nm_c
            invS = 1.0 / S if S > 0.0 else 0.0
            rec_names = self.name_recent
            hero_name = self.hero
            name_map = self.name_id_by_bytes
            base_names = self.names
            Z = prior
            nrec_len = len(rec_names)
            for nm_key, nm_c in mentions.items():
                nm_wid = name_map.get(nm_key, 0)
                nm_pk = base_names.get(nm_wid, 0.0) if nm_wid else 0.0
                nm_base = prior * nm_pk + recent_pool * nm_c * invS
                nm_rank = 2
                for ri in range(nrec_len):
                    if rec_names[ri] == nm_key:
                        nm_rank = ri if ri < 2 else 2
                        break
                nm_st = nm_rank + (3 if nm_key == hero_name else 0)
                Z += exp(theta[nm_st]) * nm_base - prior * nm_pk
            scale = mass / Z if Z > 0.0 else 0.0
            base_scale = prior * scale
            for idx, p in self.name_list:
                weights[idx] = base_scale * p
            factor_g = factor[group]
            for nm_key, nm_c in mentions.items():
                nm_wid = name_map.get(nm_key, 0)
                nm_pk = base_names.get(nm_wid, 0.0) if nm_wid else 0.0
                nm_rank = 2
                for ri in range(nrec_len):
                    if rec_names[ri] == nm_key:
                        nm_rank = ri if ri < 2 else 2
                        break
                nm_st = nm_rank + (3 if nm_key == hero_name else 0)
                nm_w = exp(theta[nm_st])
                nm_recent = recent_pool * nm_c * invS
                if nm_wid:
                    nm_base = prior * nm_pk + nm_recent
                    weights[nm_wid - first] += (nm_w * nm_base - prior * nm_pk) * scale
                else:
                    recent.append((nm_key, nm_w * nm_recent * scale * factor_g))
    return recent


@cython.boundscheck(False)
@cython.wraparound(False)
def _marginalize(pairs, weights: double[::1], factor: double[::1]):
    """Accumulate in vocabulary order so both implementations agree bit for bit."""
    if cython.compiled:
        letters: cython.int[::1] = pairs[0]
        classes: cython.int[::1] = pairs[1]
        values = array('d', [0.0]) * 256
        starts: double[::1] = values
        j: Py_ssize_t
        for j in range(len(weights)):
            starts[letters[j]] += weights[j] * factor[classes[j]]
        return values.tolist()
    else:
        starts = [0.0] * 256
        for (b, c), v in zip(pairs, weights):
            starts[b] += v * factor[c]
        return starts


def _punctuation(self, weights: double[::1], factor: double[::1],
                 previous: Py_ssize_t, speech: cython.bint, target: Py_ssize_t):
    """Adjust separator scores for sentence/paragraph cadence, dialogue, and story style."""
    if cython.compiled:
        cython.declare(x=double[74], i=Py_ssize_t, j=Py_ssize_t, w=Py_ssize_t,
                       stop=double, comma=double, line=double, quote=double, question=double,
                       shout=double, apos=double, dbl_line=double, seen=double, pair=double,
                       score=double, space=double, prob=double, mass=double,
                       g_burst=double, same_eos=double, age_rec=double,
                       w_since_eos=Py_ssize_t, eos_cnt=Py_ssize_t, n_iter=Py_ssize_t,
                       say_prev=double, say_seen=double, say_age=double, q_seen=double,
                       q_age=double, para_age=double, age_d=Py_ssize_t)
    else:
        x = [0.0] * 74
    first: Py_ssize_t = SPACE
    training: cython.bint = target != 0
    mass = 0.0
    for i in range(len(weights)):
        mass += weights[i] * factor[first + i]
    if not mass:
        return
    sampled = []
    if training:
        for _ in range(2):
            other = _choice(self, weights, first, factor)
            if other and other != target:
                sampled.append(target)
                sampled.append(other)
        if not sampled:
            return
    coeff: double[::1] = self.gap_mixer
    counts: list = self.delimiters
    flags: cython.uchar[::1] = self.separator_flags
    bits: Py_ssize_t
    followers: dict = self.separators.get(previous, {})
    style: list = self.style
    words: Py_ssize_t = self.position
    position: float = log((words + 10) / 100)
    w_since_eos = words - self.stop
    sentence: float = log1p(w_since_eos)
    clause: float = log1p(words - self.pause)
    length: float = log1p(len(self.prefix))
    title: float = self.prefix.istitle()
    recent: float = self.seen[previous] >= 0
    short: float = words == self.stop
    lines: float = log1p(style[2])
    quotes: float = log1p(style[3])
    endings: float = log1p(style[0])
    commas: float = log1p(style[1])
    questions: float = log1p(style[4])
    shouts: float = log1p(style[5])

    # Enhanced paragraph, burstiness, quote-length, and Beta-Binomial style cues
    gap_burst: list = self.gap_burst
    eos_len_lift: float = self.eos_len_lift[31 if w_since_eos + 1 > 31 else w_since_eos + 1]
    nl_sent_lift: float = self.nl_sent_lift[15 if self.sents_since_nl > 15 else self.sents_since_nl]
    eos_cnt = style[0]
    nl_story: float = log(((self.nl_eos_seen + 1.5 * self.base_nl) / (eos_cnt + 1.5)) / self.base_nl)
    nnl_story: float = log(((self.nnl_seen + 1.5 * self.base_nnl) / (eos_cnt + 1.5)) / self.base_nnl)
    excl_story: float = log(((style[5] + 2.0 * self.base_excl) / (eos_cnt + 2.0)) / self.base_excl)
    quest_story: float = log(((style[4] + 2.0 * self.base_quest) / (eos_cnt + 2.0)) / self.base_quest)
    quote_story: float = log(((style[3] + 2.0 * self.base_quote) / (eos_cnt + 2.0)) / self.base_quote)
    cq_len: float = (log1p(self.words_in_quote + 1) - 1.8) if speech else 0.0
    oq_eos: float = 1.0 if ((not speech) and (w_since_eos + 1) >= 4) else 0.0
    if self.a_say_tok[previous]:
        say_prev = 1.0
        say_seen = 1.0
        say_age = 0.0
    else:
        say_prev = 0.0
        if self.a_say_pos >= 0:
            say_seen = 1.0
            age_d = words - self.a_say_pos
            if age_d < 0:
                age_d = 0
            say_age = log1p(age_d)
        else:
            say_seen = 0.0
            say_age = 0.0
    if self.a_quote_pos >= 0:
        q_seen = 1.0
        age_d = words - self.a_quote_pos
        if age_d < 0:
            age_d = 0
        q_age = log1p(age_d)
    else:
        q_seen = 0.0
        q_age = 0.0
    age_d = words - self.a_para_pos
    if age_d < 0:
        age_d = 0
    para_age = log1p(age_d)
    last_eos: Py_ssize_t = self.last_eos
    last_seen_eos: dict = self.last_seen_eos

    n_iter = len(sampled) if training else len(weights)
    rows = [] if training else None
    for i in range(n_iter):
        w = sampled[i] if training else first + i
        space = w == first
        bits = flags[w]
        stop, comma = bits & 1, (bits >> 1) & 1
        line, quote = (bits >> 2) & 1, (bits >> 3) & 1
        question, shout = (bits >> 4) & 1, (bits >> 5) & 1
        apos, dbl_line = (bits >> 6) & 1, (bits >> 7) & 1
        seen = log1p(counts[w])
        pair = log1p(followers.get(w, 0))
        prob = log(max(1e-6, weights[w - first] * factor[w] / mass))
        g_burst = (gap_burst[w] * seen) if w > first else 0.0
        same_eos = 1.0 if (stop and w == last_eos) else 0.0
        if stop and w in last_seen_eos:
            age_rec = 1.0 / (1.0 + 0.1 * (eos_cnt - last_seen_eos[w]))
        else:
            age_rec = 0.0
        x[:] = [
            prob, prob * prob, prob * speech, prob * sentence, prob * position, prob * pair,
            space, space * length, space * title, space * recent, space * short,
            space * sentence, space * clause, space * speech, space * position,
            seen, seen * speech, seen * position, pair, pair * space, pair * speech,
            stop, stop * sentence, stop * clause, stop * speech, stop * position, stop * endings,
            comma, comma * sentence, comma * clause, comma * speech, comma * commas,
            line, line * lines, line * endings, line * position, line * speech,
            quote, quote * quotes, quote * speech, quote * position, quote * sentence,
            question, question * questions, shout, shout * shouts, apos, apos * speech,
            g_burst, same_eos, stop * eos_len_lift, line * nl_sent_lift,
            line * nl_story, dbl_line * nnl_story, shout * excl_story, question * quest_story,
            quote * quote_story, quote * cq_len, quote * oq_eos, age_rec,
            say_prev, say_prev * stop, say_prev * comma,
            say_prev * quote, say_prev * space, say_seen, say_age,
            say_age * quote, q_seen, q_age, q_age * quote,
            q_age * space, para_age, para_age * space,
        ]
        if training:
            rows.append(list(x))
            if len(rows) == 2:
                self.contrasts.append([a - b for a, b in zip(rows[0], rows[1])])
                rows.clear()
        else:
            score = 0.0
            for j in range(74):
                score += x[j] * coeff[j]
            weights[i] *= exp(-6.0 if score < -6.0 else 6.0 if score > 6.0 else score)


def _substitutions(self, history: tuple, depth: Py_ssize_t, lex,
                   first: Py_ssize_t, distance: Py_ssize_t):
    """Try a neighbour in one history position, keeping only longer matches.

    Back off through those rows in decreasing order. Whatever mass they do
    not allocate goes back to the original distribution. The pilot and the
    decoder must build exactly the same proposals.
    """
    if cython.compiled:
        cython.declare(i=Py_ssize_t, word=Py_ssize_t, k=Py_ssize_t, other=Py_ssize_t,
                       longest=Py_ssize_t, best=Py_ssize_t, bucket=Py_ssize_t,
                       n=Py_ssize_t, count=cython.long, row=dict, total=double,
                       weight=double, norm=double, used=double, reserve=double,
                       mass=double, value=double, discount=double)
    n = len(history)
    word = history[n - distance]
    if word < first or depth >= n:
        return None
    offsets: cython.int[::1] = self.nb_off
    ids: cython.int[::1] = self.nb_ids
    strength: cython.uchar[::1] = self.nb_b
    omega: double[::1] = self.omega
    best, longest, norm = 4, depth, 0.0
    proposals = []
    lex_frozen: cython.bint = cython.compiled and isinstance(lex, FrozenCounts)
    if cython.compiled:
        cython.declare(pos_s=Py_ssize_t, sz_s=Py_ssize_t,
                       p_s=Py_ssize_t, end_s=Py_ssize_t, tot_s=cython.longlong)
    for i in range(offsets[word], offsets[word + 1]):
        bucket = strength[i]
        weight = omega[bucket]
        if weight <= 0.0:
            continue
        tail = (ids[i],) + history[n - distance + 1:]
        mass, used = 1.0, 0.0
        entries = []
        matched = False
        for k in range(n, max(depth, distance - 1), -1):
            sub_k = history[n - k:n - distance] + tail
            if lex_frozen:
                ft_s: FrozenCounts = lex
                pos_s = ft_s.find(sub_k)
                if not pos_s:
                    continue
                fdata_s: cython.uint[::1] = ft_s.data
                sz_s = fdata_s[pos_s]
                if not sz_s:
                    continue
                matched = True
                longest = max(longest, k)
                tot_s = 0
                end_s = pos_s + 1 + 2 * sz_s
                for p_s in range(pos_s + 1, end_s, 2):
                    tot_s += fdata_s[p_s + 1]
                total = float(tot_s)
                reserve = 0.0
                for p_s in range(pos_s + 1, end_s, 2):
                    other = fdata_s[p_s]
                    count = fdata_s[p_s + 1]
                    discount = 0.78 if count == 1 else 1.15 if count == 2 else 1.4
                    reserve += discount
                    if other >= first:
                        value = mass * (count - discount) / total
                        used += value
                        entries.append((other, value))
                mass = mass * reserve / total
                continue
            row = lex.get(sub_k)
            if not row:
                continue
            matched = True
            longest = max(longest, k)
            total = float(sum(row.values()))
            reserve = 0.0
            for other, count in row.items():
                discount = 0.78 if count == 1 else 1.15 if count == 2 else 1.4
                reserve += discount
                if other >= first:
                    value = mass * (count - discount) / total
                    used += value
                    entries.append((other, value))
            mass = mass * reserve / total
        if matched:
            best = min(best, bucket)
            norm += weight
            proposals.append((weight, 1.0 - used, entries))
    if norm <= 0.0:
        return None
    index = (distance - 1) * 12 + (min(3, longest - depth) - 1) * 4 + best
    return index, norm, proposals


def _analogy_event(self, groups: double[::1], total: double, depth: Py_ssize_t, rows):
    """Collect a pilot likelihood and its changes along each proposed direction."""
    target = self.an_target
    prob = groups[target] / total
    if prob <= 0.0:
        return
    incoming, outgoing = [0.0] * 4, [0.0] * 4
    if self.nb_rev is not None:
        for other, bucket in self.nb_rev[target]:
            incoming[bucket] += groups[other]
    inverse = 1.0 / total
    incoming = [x * inverse for x in incoming]
    for i in range(self.nb_off[target], self.nb_off[target + 1]):
        outgoing[self.nb_b[i]] += 1.0
    effects = [-1, 0.0, -1, 0.0]
    for j, proposal in enumerate(rows):
        if proposal is None:
            continue
        index, norm, candidates = proposal
        reserve = added = 0.0
        for weight, backoff, entries in candidates:
            reserve += weight * backoff
            contribution = 0.0
            for word, value in entries:
                if word == target:
                    contribution += value
            added += weight * contribution
        effects[2 * j] = index
        effects[2 * j + 1] = prob * (reserve / norm - 1.0) + added / norm
    self.an_events.append((prob, *effects, min(4, depth), *incoming, *outgoing))


@cython.boundscheck(False)
@cython.cdivision(True)
def _apply_graft(self, weights: double[::1], factor: double[::1], first: Py_ssize_t,
                 history: tuple, depth: Py_ssize_t, lex):
    """Apply the learned neighbour mixtures to pooled word probabilities.

    The alias redistribution preserves all within-name ratios. Output smoothing
    reads from a separate buffer so that an edge cannot propagate twice.
    """
    collecting = self.an_target >= first
    if not (collecting or self.an_graft_on or self.an_smooth_on):
        return
    rows = []
    for offset in range(2):
        if collecting or self.an_j_on[offset]:
            rows.append(_substitutions(self, history, depth, lex, first, offset + 1))
        else:
            rows.append(None)
    if cython.compiled:
        cython.declare(i=Py_ssize_t, alias=Py_ssize_t, index=Py_ssize_t, k=Py_ssize_t,
                       count=Py_ssize_t, entry=Py_ssize_t, total=double, mass=double,
                       value=double, scale=double, mix=double, norm=double, weight=double,
                       backoff=double, part=double, flow=double)
    aliases: cython.int[::1] = self.tok_alias
    classes: cython.int[::1] = self.tok_class
    original: double[::1] = self.gm
    mixed: double[::1] = self.gm2
    final: double[::1] = self.gm3
    additions: double[::1] = self.gadd
    count = len(original)
    for alias in range(count):
        original[alias] = 0.0
    total = 0.0
    for i in range(len(weights)):
        mass = weights[i] * factor[classes[i]]
        original[aliases[i]] += mass
        total += mass
    if total <= 0.0:
        return
    if collecting:
        _analogy_event(self, original, total, depth, rows)
        return

    scale = 1.0
    for proposal in rows:
        if proposal is None:
            continue
        index, norm, candidates = proposal
        mix = self.analogy_w[index]
        if mix <= 0.0:
            continue
        scale -= mix
        for weight, backoff, entries in candidates:
            part = mix * weight / norm
            scale += part * backoff
            for entry, value in entries:
                additions[entry] += part * value
    for alias in range(count):
        mixed[alias] = original[alias] * scale + total * additions[alias]
        additions[alias] = 0.0
        final[alias] = mixed[alias]
    if self.an_smooth_on:
        edges = self.sm_edges[min(4, depth)]
        src: cython.int[::1] = edges[0]
        dst: cython.int[::1] = edges[1]
        rates: double[::1] = edges[2]
        for k in range(len(src)):
            alias = src[k]
            flow = mixed[alias] * rates[k]
            final[alias] -= flow
            final[dst[k]] += flow
    for i in range(len(weights)):
        alias = aliases[i]
        if original[alias] > 0.0:
            weights[i] *= final[alias] / original[alias]


@cython.boundscheck(False)
@cython.wraparound(False)
def _word_totals(self, weights: double[::1], factor: double[::1]):
    """Mass on repeated and new non-name words. Match repeats ignoring case."""
    if cython.compiled:
        cython.declare(j=Py_ssize_t, v=double, repeat=double, new=double, peak=double)
    classes: cython.int[::1] = self.tok_class
    seen: cython.uchar[::1] = self.seen_fold
    names: cython.uchar[::1] = self.is_name
    repeat = new = peak = 0.0
    for j in range(len(weights)):
        if not names[j]:
            v = weights[j] * factor[classes[j]]
            if seen[j]:
                repeat += v
            else:
                new += v
            if v > peak:
                peak = v
    return repeat, new, peak


@cython.boundscheck(False)
@cython.cdivision(True)
def _reliability(self, weights: double[::1], factor: double[::1], first: Py_ssize_t,
                 history, position, depth, phase, quoted, tail, rem):
    """Correct repeat odds, then calibrate the resulting word probabilities.

    The fit path records the very same bins and features that the decoder
    uses. Only the caller, after this calculation, observes the right word.
    """
    # Keep the denominator native in the per-word calibration loop.
    if cython.compiled:
        cython.declare(rep=double, new=double, peak=double, total=double)
    rep, new, peak = _word_totals(self, weights, factor)
    total = rep + new
    if total <= 0.0:
        return
    followers = self.bigram.get(history[-1], {})
    triples = self.trigram.get(history[-2:], {})
    classes: cython.int[::1] = self.tok_class
    names: cython.uchar[::1] = self.is_name
    seen: cython.uchar[::1] = self.seen_fold
    if cython.compiled:
        cython.declare(i=Py_ssize_t, j=Py_ssize_t, word=Py_ssize_t, now=Py_ssize_t,
                       k=Py_ssize_t, band=Py_ssize_t, v=double, scale=double,
                       prob=double, bg=double, tg=double, adj=double)
    now = self.position
    scale = 1.0
    if self.learning_gate or self.has_gate:
        eps = 1e-30
        logit = max(-8.0, min(8.0, log((rep + eps) / (new + eps))))
        bg, tg = 0.0, 0.0
        for word in followers:
            j = word - first
            if j >= 0 and not names[j]:
                bg += weights[j] * factor[classes[j]]
        for word in triples:
            j = word - first
            if j >= 0 and not names[j]:
                tg += weights[j] * factor[classes[j]]
        before = self.pre_repeat
        x = [1., position * .5, min(now / 200., 1.), float(now == self.stop),
             float(quoted), depth / 6., max(-8., log(tail)) / 8., max(-8., log(rem)) / 8.,
             log1p(len(self.count)) / 8., len(self.count) / (now + 1.),
             self.rep_rate, self.last_rep, log1p(len(self.mentions)) / 3.,
             log1p(len(followers)) / 5., log1p(len(triples)) / 3.,
             log1p(max(0, now - self.pause)) / 6.,
             log1p(self._doc_norm) / 5., log1p(self._loc_norm) / 5.,
             self._em_entropy / 3., log1p(self.em_n) / 5., rep / total, logit / 8.,
             before, peak / total, phase / 16., bg / total, tg / total]
        if self.learning_gate:
            self.gate_row = x, logit
            return
        adj = 0.0
        for i in range(len(x)):
            adj += self.gate[i] * x[i]
        scale = exp(max(-4., min(4., adj)))
        total = rep * scale + new
    status: cython.uchar[::1] = self.word_status
    touches: cython.int[::1] = self.seen
    burst: cython.uchar[::1] = self.burst_bin
    multipliers: double[::1] = self.band_weights
    collecting: cython.bint = self.learning_band
    active: cython.bint = self.has_band or collecting
    expected: double[::1] = self.band_expected
    indices: cython.int[::1] = self.band_indices
    if active:
        for word, count in self.count.items():
            status[word - first] = 2 if count > 1 else (5 if now - touches[word] <= 8 else 1)
        for word in followers:
            if word >= first:
                status[word - first] = 3
        for word in triples:
            if word >= first:
                status[word - first] = 4
    for j in range(len(weights)):
        if names[j]:
            continue
        v = weights[j] * (scale if seen[j] else 1.0)
        if active:
            prob = v * factor[classes[j]] / total
            band = 15
            # All smaller positive probabilities saturate at the final bin.
            if prob >= 1.0 / 32768:
                if cython.compiled:
                    band = -ilogb(prob) - 1
                else:
                    band = -frexp(prob)[1]
                band = min(15, max(0, band))
            k = (status[j] * 8 + burst[j]) * 16 + band
            if collecting:
                expected[k] += prob
                indices[j] = k
            else:
                v *= multipliers[k]
        weights[j] = v


def next_run(self, target: Py_ssize_t = 0):
    """Predict a possible boundary without committing it. The pilot supplies labels."""
    if cython.compiled:
        cython.declare(first=Py_ssize_t, w=Py_ssize_t, i=Py_ssize_t,
                       word=double[::1], group=double[::1], uni=double[::1],
                       weights=double[::1], tail=double, rem=double, v=double,
                       p=double, r=double, adj=double, reg=list, groups=list,
                       cc=Py_ssize_t, aa=Py_ssize_t, off=Py_ssize_t, bb=double,
                       nc=Py_ssize_t, nanc=Py_ssize_t, aval=cython.long[16])
    if self.following is not None:
        return self.following
    gap: cython.bint = self.prefix.isalpha()
    prev, h, q = self._boundary()
    slot = None
    if not gap:
        slot = self._slot_query(prev, q)
    first, lex, cls, uni, ratios, bases, pairs, index, lexical_rows, class_rows = self.models[gap]

    position: float = 0.0 if gap else log((self.position + 10) / 100)
    phase = 0 if gap else min(16, round(4 * log1p(self.position / 10)))
    values = bases[phase][q][:]
    weights = values
    matched: dict
    length: Py_ssize_t
    history = tuple(self.alias[w] for w in h)
    orders: cython.uchar[::1] = None if gap else bytearray(first + len(weights))
    word, tail, matched, length = _backoff(lex, history, first + len(weights), lexical_rows, orders)
    pooled: double[::1] = _buffer(self.class_count)
    if not gap:
        if cython.compiled:
            labels: cython.int[::1] = pairs[1]
        else:
            groups = self.groups
        for w in (range(first, first + len(weights)) if cython.compiled else sorted(word)):
            if word[w]:
                i = labels[w - first] if cython.compiled else groups[w]
                pooled[i] += word[w]
    depth: cython.uchar[::1] = bytearray(self.class_count)
    classes = tuple(self.groups[w] for w in h)
    group, rem, _, _ = _backoff(cls, classes, self.class_count, class_rows, depth)
    lift: double[::1] = _buffer(self.class_count)
    factors = _buffer(self.class_count, 1.0)
    factor: double[::1] = factors
    order: Py_ssize_t
    dialogue: cython.bint = q
    support: float
    probability: float
    span: float
    mass: float
    score: float
    beta: double[::1] = self.class_mix
    for i, p, v in ratios:
        probability = group[i] + rem * p
        lift[i] = log(probability / v)
        order = depth[i]
        support = group[i] / probability
        span = min(2, order) + 0.4 * max(0, order - 2)
        if gap:
            factor[i] = exp((0.41 - 0.095 * dialogue) * lift[i] + 0.54 * support + 0.15 * span)
        else:
            mass = pooled[i]
            pooled[i] = log(tail + mass / v)
            score = 0.42 * lift[i] + 0.30 * support + 0.355 * span
            score += (beta[0] + beta[1] * lift[i] + beta[2] * dialogue + beta[3] * order) * lift[i]
            score += beta[4] * pooled[i] + beta[5] * (mass > 0)
            factor[i] = exp(score)
    if (not gap) and target == 0 and self.slot_active:
        lift_flat: double[::1] = self.slot_lift_flat
        smix: double[::1] = self.slot_mix
        soff: cython.int[::1] = self.slot_offsets
        nc = self.slot_classes
        nanc = len(self.slot_offsets)
        if cython.compiled:
            for aa in range(nanc):
                aval[aa] = slot[aa]  # noqa: F821 - Cython stack array
        else:
            aval = slot
        for cc in range(nc):
            bb = 0.0
            for aa in range(nanc):
                bb += smix[aa] * lift_flat[soff[aa] + aval[aa] * nc + cc]
            if bb > 6.0:
                bb = 6.0
            elif bb < -6.0:
                bb = -6.0
            factor[first + cc] *= exp(bb)
    avals = None
    sentb = 0
    if not gap:
        sentb = boundary_sentb(self, prev)
        if self.anchor_offsets:
            avals = anchor_values(self, prev, q)
            apply_anchor_lifts(self, factor, avals)
    strength: double[::1] = None if gap else _buffer(first + len(weights))
    share: double[::1] = None if gap else _buffer(first + len(weights))
    freq: double[::1] = self.log_freq
    log_tail: float = 2 * log(tail)
    beta = self.lex_mix
    calibration: float = beta[3] * log(rem) + beta[4] * 0.5 * log_tail
    mc_beta: float = beta[14]
    evidence: float
    relative: float
    reg = self.register[q]
    groups = self.groups
    for w in (range(first, first + len(weights)) if cython.compiled else word):
        v = word[w]
        if v:
            r = v / (tail * uni[w])
            if gap:
                adj = -0.10 - 0.34 * float(reg[w])
                evidence = (0.52 - 0.025 * length) * log1p(r)
                evidence += 0.25 * log1p(matched.get(w, 0))
                weights[w - first] *= exp(evidence + adj * r / (1 + r))
            else:
                evidence = log1p(r)
                strength[w] = evidence
                share[w] = r / (1 + r)
                i = labels[w - first] if cython.compiled else groups[w]
                relative = lift[i]
                adj = 0.67 + 0.013 * (evidence - relative + float(freq[w]) + log_tail)
                order = orders[w]
                adj += beta[1] * order + beta[2] * evidence + calibration + beta[5] * float(reg[w])
                adj += beta[10] * pooled[i]
                score = 0.9 - 0.19 * relative + beta[6] * relative + beta[7] * length
                score += beta[8] * freq[w] + beta[9] * 0.5 * log_tail
                score += beta[11] * pooled[i] + beta[12] * float(reg[w])
                score *= share[w]
                score += adj * evidence + order * (beta[0] + beta[13] * freq[w])
                if mc_beta != 0.0:
                    score += mc_beta * log1p(matched.get(w, 0))
                weights[w - first] *= exp(score)
    past = self.past if prev == SPACE else self.past[1:] + (self.alias[prev],)
    if gap:
        _punctuation(self, weights, factor, prev, q, target)
        recent = []
    else:
        layout = (0.25 * phase, depth, log(tail), log(rem), length) if target else None
        recent = _adapt(self, weights, first, h, q, factor, lift, strength, share,
                        position, pooled, orders, past, target, layout, matched, slot, length, avals, sentb)
        if target == 0:
            _apply_graft(self, weights, factor, first, history, length, lex)
            if self.has_gate or self.has_band or self.learning_gate or self.learning_band:
                _reliability(self, weights, factor, first, h, position, length, phase, q, tail, rem)
    starts = _marginalize(pairs, weights, factor)
    for token, v in recent:
        starts[token[0]] += v
    if (not gap) and self.oov_mentions:
        tot_s = sum(starts) or 1.0
        oov_sum = sum(self.oov_mentions.values())
        oov_mass = 0.002 * tot_s
        recent = list(recent)
        for token, c in self.oov_mentions.items():
            v = oov_mass * (c / oov_sum)
            recent.append((token, v))
            starts[token[0]] += v
    if not gap:
        recent = copy_predict(self, starts, weights, factor, recent, first, length, target, slot)
    self.following = starts, values, index, factors, recent, prev, h, q
    return self.following


def start_pool(entries: list, weights: double[::1], factors: double[::1]):
    i: Py_ssize_t
    c: Py_ssize_t
    return [(tok, weights[i] * factors[c]) for tok, i, c in entries]


def filter_pool(pool: list, n: Py_ssize_t, byte: Py_ssize_t):
    tok: bytes
    return [(tok, v) for tok, v in pool if len(tok) > n and tok[n] == byte]


def run_mass(pool: list, n: Py_ssize_t):
    token: bytes
    v: float
    b: Py_ssize_t
    end: float = 0.0 if n else 1.0
    run: dict = {}
    for token, v in pool:
        if len(token) == n:
            end += v
        else:
            b = token[n]
            run[b] = float(run.get(b, 0.0)) + v
    return run, end


def mix_bytes(self, run: dict, end: float, observed: Py_ssize_t):
    """Calibrate prefix, spelling, and local-copy byte distributions in log space."""
    if cython.compiled:
        cython.declare(b=Py_ssize_t, j=Py_ssize_t, v=double, val=double, scale=double,
                       lp=double, lb=double, bonus=double, row=dict, total=double,
                       top=double, count=double, seen=double, width=double, depth=double,
                       history=double, age=double, word=cython.bint, alpha=cython.bint)
    word = self.prefix.isalpha()
    discount: float = 1.8 if word else 0.6
    if cython.compiled:
        cython.declare(base=double[::1], char=double[::1], p=double[::1], out=cython.double[256],
                       high=double[::1], hit=double[::1], x=cython.double[64])
        base, char, p, high, hit = self.byte_buffers
        for b in range(256):
            base[b] = 1e-11
            high[b] = hit[b] = 0.0
    else:
        base, char, p, high, hit = self.byte_buffers
        base[:] = [1e-11] * 256
        high[:] = hit[:] = [0.0] * 256
        out = [0.0] * 256
        x = [0.0] * 64
    mass: float = 1.0
    depth = seen = width = 0.0
    suffix: bytes = self.suffix
    chars = self.chars
    if cython.compiled and isinstance(chars, FrozenCounts):
        cython.declare(cpos=Py_ssize_t, csz=Py_ssize_t,
                       cp=Py_ssize_t, cend=Py_ssize_t, ctot=cython.longlong)
        fc: FrozenCounts = chars
        cdata: cython.uint[::1] = fc.data
        for j in range(min(len(suffix), 8), -1, -1):
            cpos = fc.find(suffix[-j:] if j else b'')
            if cpos:
                csz = cdata[cpos]
                if not csz:
                    continue
                ctot = 0
                cend = cpos + 1 + 2 * csz
                for cp in range(cpos + 1, cend, 2):
                    ctot += cdata[cp + 1]
                count = float(ctot)
                if not depth:
                    depth, seen, width = j, count, csz
                scale = mass / (count + discount * csz)
                for cp in range(cpos + 1, cend, 2):
                    b = cdata[cp]
                    v = float(cdata[cp + 1])
                    if not hit[b]:
                        high[b] = j
                        hit[b] = v
                    base[b] += scale * v
                mass = scale * discount * csz
    else:
        for j in range(min(len(suffix), 8), -1, -1):
            row = chars.get(suffix[-j:] if j else b'')
            if row:
                count = sum(row.values())
                if not depth:
                    depth, seen, width = j, count, len(row)
                scale = mass / (count + discount * len(row))
                for b, v in row.items():
                    if not hit[b]:
                        high[b] = j
                        hit[b] = v
                    base[b] += scale * v
                mass = scale * discount * len(row)

    for b in range(256):
        char[b] = base[b]
    match: dict = {}
    span: float = 0.0
    hits: float = 0.0
    top = 0.0
    for j in range(len(suffix), 1, -1):
        row = self.local.get(suffix[-j:])
        if row:
            match = row
            hits = sum(row.values())
            span = j
            scale = 0.4 / hits
            for b, v in match.items():
                char[b] = char[b] + v * scale
                top = max(top, v / hits)
            break

    total = sum(run.values())
    entropy: float = 0.0
    maximum: float = 0.0
    p_sum: float = 0.0
    char_sum: float = 0.0
    for b in range(256):
        char_sum += char[b]
        p[b] = 0.003 * char[b] if total else char[b]
    if total:
        for b, v in run.items():
            if v:
                val = v / total
                entropy -= val * log(val)
                maximum = max(maximum, val)
                p[b] = p[b] + pow(val, 0.93) * pow(base[b], 0.07)
    for b in range(256):
        p_sum += p[b]
    if match:
        scale = 8 * p_sum / hits
        for b, v in match.items():
            p[b] = p[b] * pow(1 + v * scale / p[b], 0.075)
        p_sum = 0.0
        for b in range(256):
            p_sum += p[b]
    escape: float = 0.8 * self.escape if end and not word else self.escape
    a: float = (1 - escape) / p_sum
    share: float = escape / char_sum

    boundary: float = end / total if total else end
    history = self.advantage
    age = self.confidence
    quoted: cython.bint = self.quoted
    for b in range(256):
        p[b] = a * p[b] + share * char[b]
    training: cython.bint = observed >= 0
    other: Py_ssize_t = -1
    threshold: float
    if training:
        threshold = self.rng.random()
        for b in range(256):
            threshold -= p[b]
            if threshold < 0:
                other = b
                break
        rows = []
    coef: double[::1] = self.byte_coefs[1 if word else 0]
    position: float = log((self.position + 10) / 100)
    length: float = min(6, len(self.prefix))
    support: float = log1p(seen)
    breadth: float = log1p(width)
    local: float = log1p(hits)
    distinct: float = log1p(len(match))
    copied: float
    missing: float
    switch: float
    space: float
    lr: float
    freq: float
    drop: float
    norm: float = 0.0
    i: Py_ssize_t
    if training and (other < 0 or observed == other):
        self.forecast = None, share
        return
    for i in range(2 if training else 256):
        b = (observed if i == 0 else other) if training else i
        val = p[b]
        if val > 1e-10 or training:
            lp = max(-12.0, log(val))
            lb = max(-12.0, log(base[b]))
            v = run.get(b, 0.0)
            lr = log(v / total) if v else 0.0
            copied = b in match
            missing = not v
            alpha = 65 <= b <= 90 or 97 <= b <= 122
            switch = alpha != word
            space = b == 32
            drop = high[b] - depth
            freq = log1p(hit[b])
            x[:] = [
                lp * lp, lb * lb, lp * lb, copied * lb, copied * lp,
                missing * lp, missing * lb, switch, switch * lp, 65 <= b <= 90,
                lr, lp * lr, lr * lr, space * word, space * lp,
                space * quoted, space * (v > 0 and v / total == maximum),
                freq * lp, freq * lb, freq * boundary, high[b] * lb, drop == 0,
                lp, lp * word, lp * boundary, lp * depth, lp * span, lp * top,
                lp * entropy, lp * history, lp * age, lp * quoted, lp * maximum, lp * (total > 0),
                lb, lb * boundary, lb * depth, lb * breadth, lb * entropy, lb * history,
                lb * (total > 0), lb * support, lb * length,
                copied, copied * word, copied * position, copied * depth, copied * span,
                copied * local, copied * top, copied * entropy, copied * age, copied * quoted,
                copied * distinct, missing, missing * depth, missing * support,
                drop, drop * word, drop * boundary, drop * position, drop * support,
                drop * breadth, drop * history,
            ]
            if training:
                rows.append(list(x))
                continue
            bonus = 0.0
            for j in range(64):
                bonus += coef[j] * x[j]
            val *= exp(-6.0 if bonus < -6.0 else 6.0 if bonus > 6.0 else bonus)
        out[b] = val
        norm += val
    if training:
        self.byte_rows[1 if word else 0].append([u - v for u, v in zip(*rows)])
        self.forecast = None, share
        return
    probs = [out[b] / norm for b in range(256)]
    self.forecast = probs[:], share
    return probs


# ---------------------------------------------------------------------------
# Contextual token odds (aodds): 36 rows = seen x position tercile x quoted x sentence age
# ---------------------------------------------------------------------------
def fit_aodds(flat_arr, off_arr, first: Py_ssize_t, V: Py_ssize_t, quotes_toggle, sym_flags):
    """Count row-indexed word frequencies and position terciles from training sequences.

    Rows are (story position tercile) x (quoted) x (sentence-age bucket), 36 rows of V - first
    words: row = ((seen * 3 + bin) * 2 + quoted) * 3 + sentence_age.
    Returns (obs, uni, quni, cuts) with obs as an array('q') of shape 36 x (V - first).
    """
    if cython.compiled:
        cython.declare(s=Py_ssize_t, i=Py_ssize_t, n=Py_ssize_t, w=Py_ssize_t, j=Py_ssize_t,
                       pos=Py_ssize_t, q=Py_ssize_t, quoted=cython.bint, sid=Py_ssize_t,
                       twin=Py_ssize_t, Vw=Py_ssize_t, tot=cython.longlong, k=cython.longlong,
                       cum=cython.longlong, c0=Py_ssize_t, c1=Py_ssize_t, cap=Py_ssize_t,
                       r=Py_ssize_t, bin_=Py_ssize_t, sflag=Py_ssize_t, t=Py_ssize_t,
                       stop=Py_ssize_t, sentb=Py_ssize_t, fl=Py_ssize_t)
    flat: cython.int[::1] = flat_arr
    offs: cython.int[::1] = off_arr
    qt: cython.uchar[::1] = quotes_toggle
    sym: cython.uchar[::1] = sym_flags
    Vw = V - first
    cap = 4096
    obs_arr = array('q', [0]) * (36 * Vw)
    uni_arr = array('q', [0]) * Vw
    quni_arr = array('q', [0]) * (2 * Vw)
    hist_arr = array('q', [0]) * (2 * cap)
    obs: cython.longlong[::1] = obs_arr
    uni: cython.longlong[::1] = uni_arr
    quni: cython.longlong[::1] = quni_arr
    hist: cython.longlong[::1] = hist_arr
    n = len(offs) - 1
    for sid in range(n):
        pos = 0
        quoted = False
        for i in range(offs[sid], offs[sid + 1]):
            w = flat[i]
            if w >= first:
                q = 1 if quoted else 0
                twin = pos if pos < cap else cap - 1
                hist[q * cap + twin] += 1
                j = w - first
                uni[j] += 1
                quni[q * Vw + j] += 1
                pos += 1
            elif w == 0:
                pos += 1
            if qt[i]:
                quoted = not quoted
    cuts = [0, 0, 0, 0]
    for q in range(2):
        tot = 0
        for t in range(cap):
            tot += hist[q * cap + t]
        c0 = 0
        c1 = 0
        if tot > 0:
            k = tot // 3
            cum = 0
            c0 = cap - 1
            for t in range(cap):
                cum += hist[q * cap + t]
                if cum > k:
                    c0 = t
                    break
            k = (2 * tot) // 3
            cum = 0
            c1 = cap - 1
            for t in range(cap):
                cum += hist[q * cap + t]
                if cum > k:
                    c1 = t
                    break
        cuts[2 * q] = c0
        cuts[2 * q + 1] = c1
    last_seen_arr = array('i', [-1]) * Vw
    last_seen: cython.int[::1] = last_seen_arr
    for sid in range(n):
        pos = 0
        stop = 0
        quoted = False
        for i in range(offs[sid], offs[sid + 1]):
            w = flat[i]
            if w >= first:
                j = w - first
                sflag = 1 if last_seen[j] == sid else 0
                q = 1 if quoted else 0
                if pos < cuts[2 * q]:
                    bin_ = 0
                elif pos > cuts[2 * q + 1]:
                    bin_ = 2
                else:
                    bin_ = 1
                d = pos - stop
                sentb = 0 if d == 0 else (1 if d <= 3 else 2)
                r = ((sflag * 3 + bin_) * 2 + q) * 3 + sentb
                obs[r * Vw + j] += 1
                last_seen[j] = sid
                pos += 1
            elif w == 0:
                pos += 1
            else:
                fl = sym[w]
                if fl & 1:
                    stop = pos
            if qt[i]:
                quoted = not quoted
    return obs_arr, uni_arr, quni_arr, cuts


@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def apply_odds(self, weights: double[::1], first: Py_ssize_t, speech: cython.bint,
               sentb: Py_ssize_t):
    """Apply the precomputed odds for the current position and sentence bin."""
    if not self.aodds_V:
        return
    table: double[::1] = self.odds_scale
    codes: cython.schar[::1] = self.odds_q
    center: Py_ssize_t = 128 + 256 * speech
    rep: Py_ssize_t
    seen: cython.int[::1] = self.seen
    tag: Py_ssize_t = self.tag
    size: Py_ssize_t = len(weights)
    lo, hi = self.aodds_cuts[speech]
    interval: Py_ssize_t = 0 if self.position < lo else 2 if self.position > hi else 1
    start: Py_ssize_t = ((interval * 2 + speech) * 3 + sentb) * size
    j: Py_ssize_t
    for j in range(size):
        if first + j != tag:
            rep = 1 if seen[first + j] >= 0 else 0
            weights[j] *= table[center + rep * 512 + codes[start + j + rep * 18 * size]]


def _anchor_bins(pos, stop, para, quoted, wq, qpos, say, comma, kind, sents, quotes, pron, lead):
    """Shared bin edges for the training scan and the pending-gap view."""
    return (
        bisect_right((5, 20, 55, 90, 130, 190, 270, 400), pos),
        bisect_right((1, 2, 5, 11, 21), pos - stop),
        bisect_right((1, 20, 55, 100), pos - para),
        4 + bisect_right((1, 4, 12), wq) if quoted else 0,
        1 + bisect_right((1, 2, 4, 8), pos - qpos) if qpos >= 0 else 0,
        1 + bisect_right((1, 2, 5, 10), pos - say) if say >= 0 else 0,
        1 + bisect_right((1, 2, 4, 8), pos - comma) if comma >= 0 else 0,
        kind, min(3, sents), quotes, pron * 2 + quoted, lead + 4,
    )


def count_anchors(flat_arr, off_arr, first: Py_ssize_t, V: Py_ssize_t, K: Py_ssize_t,
                  cls_slot_tok, sym_flags, pron_tok, gender_tok, say_tok, quotes_toggle):
    """Count (anchor value, next word class) pairs over training token sequences."""
    if cython.compiled:
        cython.declare(sid=Py_ssize_t, i=Py_ssize_t, n=Py_ssize_t, w=Py_ssize_t, c=Py_ssize_t,
                       pos=Py_ssize_t, stop=Py_ssize_t, para=Py_ssize_t, comma=Py_ssize_t,
                       say=Py_ssize_t, qpos=Py_ssize_t, quoted=Py_ssize_t, wq=Py_ssize_t,
                       sents=Py_ssize_t, ek=Py_ssize_t, pron=Py_ssize_t, lead=Py_ssize_t,
                       sf=Py_ssize_t, pf=Py_ssize_t, ac=Py_ssize_t, bc=Py_ssize_t,
                       asay=Py_ssize_t, bsay=Py_ssize_t, prevc=Py_ssize_t, cp=Py_ssize_t,
                       sp=Py_ssize_t, pq=Py_ssize_t, slot=Py_ssize_t, fl=Py_ssize_t,
                       pr=Py_ssize_t, g=Py_ssize_t, a=Py_ssize_t, v=Py_ssize_t,
                       aqo=Py_ssize_t, aqc=Py_ssize_t, beos=Py_ssize_t, qpend=Py_ssize_t)
    flat: cython.int[::1] = flat_arr
    offs: cython.int[::1] = off_arr
    cls_tok: cython.short[::1] = cls_slot_tok
    sym: cython.uchar[::1] = sym_flags
    pron_t: cython.uchar[::1] = pron_tok
    gen_t: cython.uchar[::1] = gender_tok
    say_t: cython.uchar[::1] = say_tok
    qt: cython.uchar[::1] = quotes_toggle
    offsets = array('i')
    rows = 0
    for size in ANCHOR_NVALS + (K + 1,) * CLASS_ANCHORS:
        offsets.append(rows)
        rows += size
    starts: cython.int[::1] = offsets
    counts_arr = array('q', [0]) * (rows * K)
    cls_arr = array('q', [0]) * K
    counts: cython.longlong[::1] = counts_arr
    clsc: cython.longlong[::1] = cls_arr
    n = len(offs) - 1
    for sid in range(n):
        pos = 0
        stop = 0
        para = 0
        comma = -1
        say = -1
        qpos = -1
        quoted = 0
        wq = 0
        sents = 0
        ek = 0
        pron = 0
        lead = 0
        sf = K
        pf = K
        ac = K
        bc = K
        asay = K
        bsay = K
        prevc = K
        cp = 0
        sp = 0
        pq = 0
        aqo = K
        aqc = K
        beos = K
        qpend = 0
        for i in range(offs[sid], offs[sid + 1]):
            w = flat[i]
            if w == SPACE:
                if qt[i]:
                    quoted = 1 - quoted
                continue
            if w >= first or w == 0:
                if w >= first:
                    c = cls_tok[w]
                    clsc[c] += 1
                    bins = _anchor_bins(pos, stop, para, quoted, wq, qpos, say, comma,
                                        ek, sents, pq, pron, lead)
                    values = bins + (sf, pf, ac, bc, asay, bsay, aqo, aqc, beos)
                    for a, v in enumerate(values):
                        counts[(starts[a] + v) * K + c] += 1
                    slot = c
                else:
                    slot = K
                if qpend:
                    if qpend == 1:
                        aqo = slot
                    else:
                        aqc = slot
                    qpend = 0
                if sf == K:
                    sf = slot
                if pf == K:
                    pf = slot
                if cp:
                    ac = slot
                    cp = 0
                if sp:
                    asay = slot
                    sp = 0
                if not quoted:
                    pr = pron_t[w]
                    if pr:
                        pron = pr
                    g = gen_t[w]
                    if g == 1:
                        if lead < 4:
                            lead += 1
                    elif g == 2:
                        if lead > -4:
                            lead -= 1
                if say_t[w]:
                    bsay = prevc
                    sp = 1
                    say = pos + 1
                prevc = slot
                if quoted:
                    wq += 1
                pos += 1
            else:
                if qt[i]:
                    quoted = 1 - quoted
                    if quoted:
                        aqo = K
                        qpend = 1
                    else:
                        aqc = K
                        qpend = 2
                fl = sym[w]
                if fl & 8:
                    qpos = pos
                    if pq < 3:
                        pq += 1
                    if not quoted:
                        wq = 0
                if fl & 1:
                    stop = pos
                    beos = prevc
                    if fl & 32:
                        ek = 2
                    elif fl & 16:
                        ek = 3
                    else:
                        ek = 1
                    sf = K
                    if fl & 4:
                        sents = 0
                    else:
                        sents += 1
                elif fl & 4:
                    sents = 0
                if fl & 2:
                    comma = pos
                    bc = prevc
                    cp = 1
                if fl & 4:
                    para = pos
                    pf = K
                    pq = 0
    return counts_arr, cls_arr


def boundary_sentb(self, prev):
    """Sentence-age bucket at a word boundary, including a pending end-of-sentence separator."""
    pos = self.position
    if prev > SPACE and prev < self.first_word:
        if self.symbols[prev][0]:
            return 0
    d = pos - self.stop
    return 0 if d == 0 else (1 if d <= 3 else 2)


def anchor_values(self, prev, q):
    """Causal anchor values at a word boundary, virtually applying the pending separator token."""
    K = self.K
    pos = self.position
    stop = self.stop
    para = self.a_para_pos
    comma = self.a_comma_pos
    say = self.a_say_pos
    qpos = self.a_quote_pos
    wq = self.words_in_quote
    sents = self.sents_since_nl
    ek = self.a_last_eos_kind
    pron = self.a_pron
    lead = self.a_lead
    sf = self.a_sent_first
    pf = self.a_para_first
    ac = self.a_after_comma
    bc = self.a_before_comma
    asay = self.a_after_say
    bsay = self.a_before_say
    pq = self.a_para_quotes
    aqo = self.a_after_qopen
    aqc = self.a_after_qclose
    beos = self.a_before_eos
    qs = 1 if q else 0
    if prev > SPACE and prev < self.first_word:
        sym = self.symbols[prev]
        if sym[3]:
            qpos = pos
            if pq < 3:
                pq += 1
            if not qs:
                wq = 0
            if qs != (1 if self.quoted else 0):
                if qs:
                    aqo = K
                else:
                    aqc = K
        if sym[0]:
            stop = pos
            beos = self.a_prev_cls
            ek = 2 if sym[5] else (3 if sym[4] else 1)
            sf = K
            if sym[2]:
                sents = 0
            else:
                sents += 1
        elif sym[2]:
            sents = 0
        if sym[1]:
            comma = pos
            bc = self.a_prev_cls
        if sym[2]:
            para = pos
            pf = K
            pq = 0
    bins = _anchor_bins(pos, stop, para, qs, wq, qpos, say, comma, ek, sents, pq, pron, lead)
    return bins + (sf, pf, ac, bc, asay, bsay, aqo, aqc, beos)


@cython.boundscheck(False)
@cython.wraparound(False)
def apply_anchor_lifts(self, factor: double[::1], avals):
    """Multiply class factors by exp(sum_a beta[a] * lift_a[value_a][class])."""
    if cython.compiled:
        cython.declare(k=Py_ssize_t, a=Py_ssize_t, v=Py_ssize_t, adj=double,
                       K=Py_ssize_t, M=Py_ssize_t, nb=Py_ssize_t)
    if not avals:
        return
    beta: double[::1] = self.anchor_mix
    if not any(beta):
        return
    lifts: double[::1] = self.anchor_lifts
    off: cython.int[::1] = self.anchor_offsets
    slots: cython.int[::1] = self.induced_classes
    K = self.K
    M = len(avals)
    nb = len(beta)
    if M > nb:
        M = nb
    for k in range(K):
        adj = 0.0
        for a in range(M):
            v = avals[a]
            adj += beta[a] * lifts[(off[a] + v) * K + k]
        if adj != 0.0:
            if adj > 6.0:
                adj = 6.0
            elif adj < -6.0:
                adj = -6.0
            factor[slots[k]] *= exp(adj)
