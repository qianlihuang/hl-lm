"""Fit the within-story copy mixture and distributional neighbour backoff."""

from array import array
from collections import defaultdict
from math import log, sqrt

from ._runs import COPY_BUCKETS, COPY_PARENTS, SPACE, copy_mask_of, copy_parent_of

# Distributional neighbour analogy (BeIanChang/heuristic-lm analogy.cpp, MIT).
# Neighbour table: top-K cosine neighbours of PPMI left/right context vectors.
NB_K = 8
NB_FEAT = 160
NB_POST = 300
NB_MIN_COUNT = 2
NB_MIN_SIM = 0.25
NB_BUCKETS = (0.75, 0.55, 0.40)
AN_LAM = 24  # 2 substituted positions * 3 depth-gain buckets * 4 similarity buckets
AN_BETA = 20  # 5 context depths * 4 similarity buckets
AN_DIM = AN_LAM + AN_BETA


def _copy_weights(events, parent_prior, groups, pseudo_count):
    """Fit a two-slot mixture. All remaining weight belongs to the base.

    Each group receives the same number of pseudo-events. At the parent level
    they favour the base. Children borrow their parent's fitted distribution.
    """
    counts = [float(pseudo_count)] * len(groups)
    weights = []
    for mask in groups:
        weights.extend((.5 / mask.bit_count() if mask & (1 << s) else 0.) for s in range(2))
    for group, _, _, _ in events:
        counts[group] += 1
    for _ in range(40):
        expected = [0.0] * len(weights)
        for group, base, recent, earlier in events:
            i = 2 * group
            a, b = weights[i], weights[i + 1]
            total = (1. - (a + b)) * base + (a * recent + b * earlier)
            if total > 1e-300:
                expected[i] += a * recent / total
                expected[i + 1] += b * earlier / total
        for group, count in enumerate(counts):
            i = 2 * group
            weights[i] = (expected[i] + parent_prior[i]) / count
            weights[i + 1] = (expected[i + 1] + parent_prior[i + 1]) / count
    return weights


def _fit_copy_table(events):
    """Fit coarse history groups before finer context buckets."""
    masks = [copy_mask_of(b) for b in range(COPY_BUCKETS)]
    parents = [copy_parent_of(b) for b in range(COPY_BUCKETS)]
    coarse = [0] * COPY_PARENTS
    rows = []
    for b, base, recent, earlier in events:
        parent = parents[b]
        coarse[parent] |= masks[b]
        rows.append((parent, base, recent, earlier))
    initial = [0.0] * (2 * COPY_PARENTS)
    prior = _copy_weights(rows, initial, coarse, 4)
    pseudo = [8 * prior[2 * p + s] for p in parents for s in range(2)]
    weights = _copy_weights(events, pseudo, masks, 8)
    for i in range(0, len(weights), 2):
        total = weights[i] + weights[i + 1]
        if total >= .999:
            weights[i] *= .999 / total
            weights[i + 1] *= .999 / total
    return array("d", weights)


def _neighbors(seqs, alias, first, size, k):
    """Build a compact top-k distributional neighbour table from training sequences.

    Vectors are L2-normalised positive-PMI counts of immediate left and right
    context tokens (spaces skipped, names already aliased). Sparse cosine scores
    are accumulated through capped feature postings; ties break by word id.
    Returns (counts_bytes, ids_bytes, buckets_bytes, omega) or None.
    """
    if size <= first or len(seqs) < 2:
        return None
    A = size
    ctx = [{} for _ in range(A)]
    tw = [0] * A
    tf = {}
    for seq in seqs:
        prev = -1
        for w in seq:
            if w == SPACE:
                continue
            a = alias[w]
            if prev >= 0:
                row = ctx[prev]
                f = A + a
                row[f] = row.get(f, 0) + 1
                tf[f] = tf.get(f, 0) + 1
                row = ctx[a]
                row[prev] = row.get(prev, 0) + 1
                tf[prev] = tf.get(prev, 0) + 1
                tw[prev] += 1
                tw[a] += 1
            prev = a
    total = sum(tw)
    if total <= 0:
        return None
    vecs = {}
    for w in range(first, A):
        cw = tw[w]
        if cw < NB_MIN_COUNT:
            continue
        items = []
        for f, c in ctx[w].items():
            pmi = log((c * total) / (cw * tf[f]))
            if pmi > 0.0:
                items.append((f, pmi * sqrt(c)))
        if not items:
            continue
        items.sort(key=lambda pair: (-pair[1], pair[0]))
        items = items[:NB_FEAT]
        norm = sqrt(sum(v * v for _, v in items)) or 1.0
        vecs[w] = [(f, v / norm) for f, v in items]
    if not vecs:
        return None
    postings = defaultdict(list)
    for w in sorted(vecs):
        for f, v in vecs[w]:
            postings[f].append((w, v))
    for f in postings:
        lst = postings[f]
        if len(lst) > NB_POST:
            lst.sort(key=lambda pair: (-pair[1], pair[0]))
            del lst[NB_POST:]
    scores = {}
    for f in sorted(postings):
        lst = postings[f]
        for i in range(len(lst)):
            w1, x1 = lst[i]
            for j in range(i + 1, len(lst)):
                w2, x2 = lst[j]
                key = (w1, w2) if w1 < w2 else (w2, w1)
                scores[key] = scores.get(key, 0.0) + x1 * x2
    adj = {w: [] for w in vecs}
    for (a, b), val in scores.items():
        if val >= NB_MIN_SIM:
            adj[a].append((b, val))
            adj[b].append((a, val))
    t0, t1, t2 = NB_BUCKETS
    counts = bytearray(A)
    ids = array('H' if A <= 65535 else 'I')
    buckets = bytearray()
    sums = [0.0] * 4
    nums = [0] * 4
    for w in sorted(adj):
        lst = adj[w]
        lst.sort(key=lambda pair: (-pair[1], pair[0]))
        lst = lst[:k]
        counts[w] = len(lst)
        for u, val in lst:
            ids.append(u)
            b = 0 if val >= t0 else 1 if val >= t1 else 2 if val >= t2 else 3
            buckets.append(b)
            sums[b] += val
            nums[b] += 1
    if not ids:
        return None
    means = [sums[b] / nums[b] if nums[b] else 0.0 for b in range(4)]
    top = max(means) or 1.0
    omega = tuple((m / top) if nums[b] else 0.0 for b, m in enumerate(means))
    return bytes(counts), ids.tobytes(), bytes(buckets), omega


def _fit_analogy(events):
    """Fit non-negative weights to a first-order model of word probability.

    Each event stores the pre-graft target probability p and at most two linear
    coefficients (per substituted position) plus output-smoothing coefficients.
    At prediction time smoothing acts on the mixed distribution. This pilot
    uses the original distribution for both terms and omits their products.
    """
    theta = [0.0] * AN_DIM
    if not events:
        return array('d', theta)
    rows = []
    for ev in events:
        p, k1, c1, k2, c2, d_idx, in0, in1, in2, in3, o0, o1, o2, o3 = ev
        if not (p > 0.0):
            continue
        terms = []
        if k1 >= 0 and c1 != 0.0:
            terms.append((k1, c1))
        if k2 >= 0 and c2 != 0.0:
            terms.append((k2, c2))
        base = AN_LAM + d_idx * 4
        for b, (inb, outb) in enumerate(((in0, o0), (in1, o1), (in2, o2), (in3, o3))):
            cb = inb - p * outb
            if cb != 0.0:
                terms.append((base + b, cb))
        if terms:
            rows.append((p, terms))
    if not rows:
        return array('d', theta)
    upper = [0.45] * AN_LAM + [0.9 / NB_K] * AN_BETA
    n_par = AN_DIM
    for _ in range(14):
        g = [0.0] * n_par
        H = [[0.0] * n_par for _ in range(n_par)]
        for p, terms in rows:
            val = p
            for a, ca in terms:
                val += theta[a] * ca
            if val <= 1e-300:
                continue
            inv = 1.0 / val
            for a, ca in terms:
                g[a] += ca * inv
            for i in range(len(terms)):
                a, ca = terms[i]
                sa = ca * inv
                ha = H[a]
                for j in range(i + 1):
                    b, cb = terms[j]
                    hv = sa * cb * inv
                    ha[b] += hv
                    if a != b:
                        H[b][a] += hv
        free = [a for a in range(n_par) if theta[a] > 1e-12 or g[a] > 1e-12]
        if not free:
            break
        m = len(free)
        Am = [[H[a][b] for b in free] for a in free]
        for i in range(m):
            Am[i][i] += 1e-9
        vec = [g[a] for a in free]
        # Cholesky solve A delta = g
        L = [[0.0] * m for _ in range(m)]
        ok = True
        for i in range(m):
            for j in range(i + 1):
                s = Am[i][j] - sum(L[i][t] * L[j][t] for t in range(j))
                if i == j:
                    if s <= 1e-18:
                        ok = False
                    L[i][j] = sqrt(s) if s > 0 else 0.0
                else:
                    L[i][j] = s / L[j][j] if L[j][j] > 0 else 0.0
            if not ok:
                break
        if not ok:
            break
        y = [0.0] * m
        for i in range(m):
            s = vec[i] - sum(L[i][t] * y[t] for t in range(i))
            y[i] = s / L[i][i] if L[i][i] > 0 else 0.0
        delta = [0.0] * m
        for i in range(m - 1, -1, -1):
            s = y[i] - sum(L[t][i] * delta[t] for t in range(i + 1, m))
            delta[i] = s / L[i][i] if L[i][i] > 0 else 0.0
        step = 1.0
        moved = 0.0
        for _try in range(8):
            new = theta[:]
            good = True
            for idx, a in enumerate(free):
                v = theta[a] + step * delta[idx]
                if v < 0.0:
                    v = 0.0
                elif v > upper[a]:
                    v = upper[a]
                new[a] = v
            # Backtrack if any of the fitted target probabilities would vanish.
            for p, terms in rows:
                val = p
                for a, ca in terms:
                    val += new[a] * ca
                if val <= 0.0:
                    good = False
                    break
            if good:
                moved = max(abs(new[a] - theta[a]) for a in free)
                if _try == 0 or moved > 0.0:
                    theta = new
                    break
            step *= 0.5
        if moved < 1e-6:
            break
    mx0 = max(theta[:12])
    mx1 = max(theta[12:AN_LAM])
    if mx0 + mx1 >= 0.9:
        f = 0.9 / (mx0 + mx1)
        for a in range(AN_LAM):
            theta[a] *= f
    return array('d', theta)


def install_neighbours(self, tokens, first_word, nbr):
    # Compact neighbour arrays for Cython/Python analogy grafting and smoothing.
    self.tok_alias = array('i', (self.alias[first_word + j] for j in range(len(tokens) - first_word)))
    self.tok_class = array('i', (self.groups[first_word + j] for j in range(len(tokens) - first_word)))
    self.nb_off = array('i', [0]) * (len(tokens) + 1)
    self.nb_ids = array('i')
    self.nb_b = bytearray()
    self.omega = array('d', [1.0, 1.0, 1.0, 1.0])
    self.nb_rev = None
    if nbr is not None:
        counts_b, ids_b, buckets_b, omega_t = nbr
        typ = 'H' if len(tokens) <= 65535 else 'I'
        raw_ids = array(typ)
        raw_ids.frombytes(ids_b)
        off = [0] * (len(tokens) + 1)
        acc = 0
        for a in range(len(tokens)):
            acc += counts_b[a]
            off[a + 1] = acc
        self.nb_off = array('i', off)
        self.nb_ids = array('i', raw_ids)
        self.nb_b = bytearray(buckets_b)
        self.omega = array('d', omega_t)
        rev = [[] for _ in range(len(tokens))]
        for a in range(len(tokens)):
            for idx in range(off[a], off[a + 1]):
                rev[self.nb_ids[idx]].append((a, self.nb_b[idx]))
        self.nb_rev = rev
    # Precompute non-zero output-smoothing edges per context depth bucket.
    self.sm_edges = []
    for d_idx in range(5):
        src = array('i')
        dst = array('i')
        wt = array('d')
        base = AN_LAM + d_idx * 4
        for a in range(len(tokens)):
            for idx in range(self.nb_off[a], self.nb_off[a + 1]):
                lv = self.analogy_w[base + self.nb_b[idx]]
                if lv > 0.0:
                    src.append(a)
                    dst.append(self.nb_ids[idx])
                    wt.append(lv)
        self.sm_edges.append((src, dst, wt))
    self.gm = array('d', [0.0]) * len(tokens)
    self.gm2 = array('d', [0.0]) * len(tokens)
    self.gm3 = array('d', [0.0]) * len(tokens)
    self.gadd = array('d', [0.0]) * len(tokens)
    self.an_target = -1
    self.an_events = None


# Copy, analogy, discourse and calibration ideas adapted from BeIanChang/heuristic-lm.
# https://github.com/BeIanChang/heuristic-lm/tree/9b8a073705b91299a6db7bd9b7dc5a75b46698bb
# MIT License
#
# Copyright (c) 2027 BeIanChang
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
