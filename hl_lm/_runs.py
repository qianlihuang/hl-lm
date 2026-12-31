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
from collections import defaultdict

try:
    import cython
except ImportError:
    class cython:
        compiled = False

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
    from cython import double, Py_ssize_t
    from cython.cimports.libc.math import cos, exp, fabs, log, log1p, pow, sqrt
else:
    from math import cos, exp, fabs, log, log1p, pow, sqrt

UNK, BOS, SPACE = range(3)


def _buffer(size, value=0.0):
    if cython.compiled:
        return array('d', [value]) * size
    else:
        return [value] * size


def byte_buffers():
    """Spelling, spelling plus copy, base prediction, match depth and count."""
    return [_buffer(256) for _ in range(5)]


# ---------------------------------------------------------------------------
# Exact L2-regularized Newton-Raphson (IRLS) solver for paired logistic fit
# ---------------------------------------------------------------------------
@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
def solve_logistic(contrasts: list, n: Py_ssize_t, ridge: double = 60.0):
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
            score = 0.0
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


def index_rows(table):
    """Index wide rows in columns. Small rows stay in the dictionary."""
    index = {}
    if cython.compiled:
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


def _backoff(table: dict, history: tuple, size, index: dict, depth: cython.uchar[::1] = None):
    """Interpolate discounted counts, leaving residual mass for the unigram prior."""
    if cython.compiled:
        cython.declare(extra=double[::1], w=Py_ssize_t, count=cython.long,
                       row=dict, start=Py_ssize_t, discount=double, scale=double, reserved=double,
                       labels=cython.int[::1], values=double[::1], i=Py_ssize_t, total=double)
        extra = array('d', [0.0]) * size
    else:
        extra = defaultdict(float)
    longest: dict = {}
    order: Py_ssize_t = 0
    mass: float = 1.0
    for start in range(len(history)):
        row = table.get(history[start:])
        if row:
            if not order:
                longest = row
                order = len(history) - start
            if cython.compiled and len(row) >= 32:
                labels, values, total, reserved = index[history[start:]]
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


def cue_rows(table, raw, size, document=False):
    """Index sparse, signed association scores by the earlier token."""
    rows = [[] for _ in range(size)]
    for (u, total), counts in table.items():
        rows[u] = [(w, log((n + 0.2) / (total * raw[w] + 0.2))) for w, n in counts.items()]
    if document or not cython.compiled:
        return rows
    offsets, words, values = array('i', [0]), array('i'), array('d')
    for row in rows:
        for w, v in row:
            words.append(w)
            values.append(v)
        offsets.append(len(words))
    return offsets, words, values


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
                if v > peaks[w]:
                    peaks[w] = v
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
        for k in range(K):
            p = em_ps[k] / zs
            if p > 1e-4:
                em_k_buf[n_em] = k
                em_p_buf[n_em] = p
                n_em += 1
        em_act_k = self.em_act_k
        em_act_p = self.em_act_p
    return use_g, ug, use_l, ul, em_act_k, em_act_p, n_em


@cython.boundscheck(False)
@cython.wraparound(False)
def _apply_spectral(self, weights: double[::1], first: Py_ssize_t, share: double[::1],
                    position: float, prep):
    """Apply centered Document SVD (global + local scene + v0) and EM K=16 lift in one cache-friendly pass."""
    use_g, ug_arr, use_l, ul_arr, em_k_arr, em_p_arr, n_em_in = prep
    has_em: cython.bint = n_em_in > 0
    if not (use_g or use_l or has_em):
        return
    if cython.compiled:
        cython.declare(V=Py_ssize_t, R=Py_ssize_t, K=Py_ssize_t, j=Py_ssize_t, r=Py_ssize_t,
                       w=Py_ssize_t, off=Py_ssize_t, eoff=Py_ssize_t, a=Py_ssize_t, n_em=Py_ssize_t,
                       tag_j=Py_ssize_t, dg=double, dl=double, vs=double, mix=double, el=double,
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
    K = self.em_K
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
    both_gl = use_g and use_l
    g_base = b0 + b3 * position

    # Precompute combined vector for the ~97% of words that are unseen with zero lexical share.
    u_comb_arr = self.doc_ucomb
    u_comb: double[::1] = u_comb_arr if both_gl else _buffer(1)
    if both_gl:
        for r in range(R):
            u_comb[r] = g_base * ug[r] + b4 * ul[r]

    for j in range(V):
        if j == tag_j:
            continue
        w = first + j
        rep = seen[w] >= 0
        sh = share[w]
        adj = 0.0
        if both_gl:
            off = j * R
            if (not rep) and sh == 0.0:
                dg = 0.0
                for r in range(R):
                    dg += u_comb[r] * V_score[off + r]
                adj += dg + v0[j] * b6
            else:
                dg = 0.0
                dl = 0.0
                for r in range(R):
                    vs = V_score[off + r]
                    dg += ug[r] * vs
                    dl += ul[r] * vs
                adj += dg * (g_base + (b1 if rep else 0.0) + b2 * sh)
                adj += v0[j] * (b6 + (b7 if rep else 0.0))
                adj += dl * (b4 + (b5 if rep else 0.0))
        elif use_g:
            off = j * R
            dg = 0.0
            for r in range(R):
                dg += ug[r] * V_score[off + r]
            adj += dg * (g_base + (b1 if rep else 0.0) + b2 * sh)
            adj += v0[j] * (b6 + (b7 if rep else 0.0))
        elif use_l:
            off = j * R
            dl = 0.0
            for r in range(R):
                dl += ul[r] * V_score[off + r]
            adj += dl * (b4 + (b5 if rep else 0.0))
        if has_em:
            eoff = j * K
            mix = 0.0
            for a in range(n_em):
                mix += em_p[a] * em_ratios[eoff + em_k[a]]
            if mix > 1e-6:
                el = log(mix)
                if el > 4.0:
                    el = 4.0
                elif el < -4.0:
                    el = -4.0
                adj += el * (b8 + (b9 if rep else 0.0))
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
        off = j * R
        V_score = self.doc_V_score
        if use_g:
            for r in range(R):
                dg += ug[r] * V_score[off + r]
            v0_val = self.doc_v0[j]
        if use_l:
            for r in range(R):
                dl += ul[r] * V_score[off + r]
    if n_em > 0:
        K = self.em_K
        eoff = j * K
        mix = 0.0
        em_ratios = self.em_ratios
        for a in range(n_em):
            mix += em_p[a] * em_ratios[eoff + em_k[a]]
        if mix > 1e-6:
            em_l = log(mix)
            if em_l > 4.0:
                em_l = 4.0
            elif em_l < -4.0:
                em_l = -4.0
    return dg, dl, v0_val, em_l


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
            coef[j] = self.word_mixer[j]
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
           layout, matched: dict):
    """Condition recurrence, discourse, skip, and spectral evidence on what the prefix explains."""
    if cython.compiled:
        cython.declare(w=Py_ssize_t, n=Py_ssize_t, boost=double, prior=double, mass=double,
                       rate=double, burst=double, age=double, pair=double, p=double,
                       cue=double, overlap=double)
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
        weights[w - first] *= exp(boost)
        alt = other[w]
        if alt >= first:
            weights[alt - first] *= exp(beta[19] * log1p(n))

    # 2. Zero-artifact discourse additions (skip2, case-folded bigram, causal pronouns)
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
        weights[tag - first] *= exp(boost)

    # 5. Multi-band cue context + Spectral Document SVD & EM K=16
    prep = _spectral_prepare(self)
    pair_list = _context(self, weights, first, factor, share, strength, position, speech, past, target)
    if pair_list:
        V = len(weights)
        for pair_rows in pair_list:
            sel = pair_rows[0]
            spec_pair = (_spectral_for_word(self, sel[0], first, V, prep),
                         _spectral_for_word(self, sel[1], first, V, prep))
            self._collect(pair_rows, h, speech, position, lift, pooled, strength, share, orders,
                          hint_rows, layout, matched, spec_pair)
    elif not target:
        _apply_spectral(self, weights, first, share, position, prep)

    if self.names:
        mass = weights[tag - first]
        prior = 0.05 * mass if self.mentions else mass
        for w, p in self.names.items():
            weights[w - first] = prior * p
        if self.mentions:
            recent = (mass - prior) * factor[group] / sum(self.mentions.values())
            return [(name, recent * c) for name, c in self.mentions.items()]
    return []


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
        cython.declare(x=double[60], i=Py_ssize_t, j=Py_ssize_t, w=Py_ssize_t,
                       stop=double, comma=double, line=double, quote=double, question=double,
                       shout=double, apos=double, dbl_line=double, seen=double, pair=double,
                       score=double, space=double, prob=double, mass=double,
                       g_burst=double, same_eos=double, age_rec=double,
                       w_since_eos=Py_ssize_t, eos_cnt=Py_ssize_t, n_iter=Py_ssize_t)
    else:
        x = [0.0] * 60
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
    symbols: list = self.symbols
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
    last_eos: Py_ssize_t = self.last_eos
    last_seen_eos: dict = self.last_seen_eos

    n_iter = len(sampled) if training else len(weights)
    rows = [] if training else None
    for i in range(n_iter):
        w = sampled[i] if training else first + i
        space = w == first
        stop, comma, line, quote, question, shout, apos, dbl_line = symbols[w]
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
        ]
        if training:
            rows.append(list(x))
            if len(rows) == 2:
                self.contrasts.append([a - b for a, b in zip(rows[0], rows[1])])
                rows.clear()
        else:
            score = 0.0
            for j in range(60):
                score += x[j] * coeff[j]
            weights[i] *= exp(-6.0 if score < -6.0 else 6.0 if score > 6.0 else score)


def next_run(self, target: Py_ssize_t = 0):
    """Predict a possible boundary without committing it. The pilot supplies labels."""
    if cython.compiled:
        cython.declare(first=Py_ssize_t, w=Py_ssize_t, i=Py_ssize_t,
                       word=double[::1], group=double[::1], uni=double[::1],
                       weights=double[::1], tail=double, rem=double, v=double,
                       p=double, r=double, adj=double, reg=list, groups=list)
    if self.following is not None:
        return self.following
    gap: cython.bint = self.prefix.isalpha()
    prev, h, q = self._boundary()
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
                        position, pooled, orders, past, target, layout, matched)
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
    chars: dict = self.chars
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
    coef: double[::1] = self.byte_mixer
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
        self.contrasts.append([u - v for u, v in zip(*rows)])
        self.forecast = None, share
        return
    probs = [out[b] / norm for b in range(256)]
    self.forecast = probs[:], share
    return probs
