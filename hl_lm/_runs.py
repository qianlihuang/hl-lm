r"""Predict word and separator runs. Optionally compile this file with Cython.

    mkdir -p build
    python3 -m cython -3 hl_lm/_runs.py -o build/_runs.c
    cc -O3 -ffp-contract=off -shared -fPIC $(python3-config --includes) \
        build/_runs.c -o "hl_lm/_runs$(python3-config --extension-suffix)" -lm

Keep the generated C outside the package. Both paths use the same saved tables.

The log-linear coefficients below were calibrated on held-out training stories
using sampled alternatives at run boundaries. Prediction only uses the prefix.
"""
from __future__ import annotations

from array import array
from collections import defaultdict

try:
    import cython
except ImportError:
    class cython:
        compiled = False

if cython.compiled:
    from cython import double, Py_ssize_t
    from cython.cimports.libc.math import exp, log, log1p
else:
    from math import exp, log, log1p

UNK, BOS, SPACE = range(3)


def _buffer(size, value=0.0):
    if cython.compiled:
        return array('d', [value]) * size
    return [value] * size


def columns(bases, pairs, uni, first, burst):
    """Keep list iteration for Python. Native loops can instead scan contiguous buffers."""
    # Cache the introduction prior in bins of log story position. Words that
    # cluster in a few stories are less likely to be introduced late.
    priors = [bases]
    if first != SPACE:
        for phase in range(1, 17):
            decay = [exp(-0.05 * phase * b) for b in burst[first:]]
            priors.append([[v * d for v, d in zip(row, decay)] for row in bases])
    if not cython.compiled:
        return priors, pairs, uni
    bases = [[array('d', row) for row in rows] for rows in priors]
    letters, classes = zip(*pairs) if pairs else ((), ())
    rates = array('d', (uni.get(w, 0.0) for w in range(first + len(pairs))))
    return bases, (array('i', letters), array('i', classes)), rates


def _backoff(table: dict, history: tuple, size, depth: list = None):
    """Interpolate discounted counts, leaving residual mass for the unigram prior."""
    # Each continuation is discounted once per matching suffix. Dense buffers
    # make repeated additions cheap in native code. Python touches only hits.
    if cython.compiled:
        cython.declare(extra=double[::1], w=Py_ssize_t, count=cython.long,
                       row=dict, start=Py_ssize_t, discount=double, scale=double, reserved=double)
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
            scale = mass / float(sum(row.values()))
            reserved = 0.0
            for w, count in row.items():
                discount = 0.78 if count == 1 else 1.15 if count == 2 else 1.4
                if depth is not None and not extra[w]:
                    depth[w] = len(history) - start
                extra[w] += (count - discount) * scale
                reserved += discount
            # Sum discounts directly to avoid losing a small positive tail.
            mass = reserved * scale
    if not cython.compiled:
        extra.pop(UNK, None)
    return extra, mass, longest, order


def _intro_dist(self, h):
    """Return a fit-learned name distribution for an introduction slot, else None."""
    if not getattr(self, 'intro_on', False):
        return None
    intro = getattr(self, 'intro', None)
    if not intro:
        return None
    last = h[-1]
    before = h[-2]
    if last == intro['named_id']:
        table = intro['named']
        return table.get(before) or table.get(0)
    if last == intro['called_id']:
        ctx = before
        if ctx in intro['copula']:
            ctx = h[-3]
        return intro['called'].get(ctx)
    if last == intro['is_id'] and before == intro['name_id']:
        return intro['name_is'] or None
    return None


def _adapt(self, weights: double[::1], first: Py_ssize_t, h: tuple, quoted, factor: double[::1],
           lift: double[::1], strength: double[::1], share: double[::1], position: float):
    """Condition recurrence and related-word evidence on what the prefix explains."""
    if cython.compiled:
        cython.declare(w=Py_ssize_t, n=Py_ssize_t, boost=double, prior=double, mass=double,
                       rate=double, burst=double, age=double, pair=double, p=double,
                       cue=double, overlap=double)
    freq: list = self.log_freq
    count: dict = self.count
    seen: list = self.seen
    topic: dict = self.topic
    tag: Py_ssize_t = self.tag
    group: Py_ssize_t
    last: Py_ssize_t = h[-1]
    followers: dict = self.bigram.get(last, {})
    repeats: list = self.burst
    groups: list = self.groups
    before: Py_ssize_t = h[-2]
    speech: cython.bint = quoted
    now: Py_ssize_t = self.position
    # A repeated noun and a repeated function word have different base rates.
    # A repeated pair is most informative when the global model barely knows it.
    for w, n in count.items():
        rate = freq[w]
        burst = repeats[w]
        age = now - float(seen[w])
        pair = log1p(followers.get(w, 0))
        boost = 0.76 + 1.29 * burst + 0.044 * rate * rate
        boost += (0.5 - 0.255 * (burst + rate)) * log1p(n)
        boost += 0.44 * position * (1 - 0.32 * log1p(age))
        boost += 0.69 * pair * (1 + 5 * (1 - share[w]))
        group = groups[w]
        boost += 0.25 * speech + 0.05 * (lift[group] - strength[w])
        boost -= 0.33 * (age < 5) + 1.1 * (w == last) + 0.55 * (w == before)
        weights[w - first] *= exp(boost)

    # A topic cue mainly predicts the first mention. The name bucket pools
    # spellings, so a cue for one particular spelling should not boost it.
    for w, cue in topic.items():
        if w != tag:
            rate = freq[w]
            boost = 2 - 0.145 * rate - 0.28 * position - 0.64 * cue
            weights[w - first] *= exp(cue * (boost - 1.55 * (seen[w] is not None)))

    # Discount skip pairs already explained by a contiguous context or a repeat.
    near, far, pairs, fallback = self.skips
    row = pairs.get((h[-3], h[-1]))
    if row is None:
        # Generalize only a missing pair, so we never count a pair twice.
        row = fallback.get((groups[h[-3]], groups[h[-1]]), ())
    for hints in (near.get(h[-2], ()), far.get(h[-3], ()), row):
        for w, cue in hints:
            rate = freq[w]
            overlap = share[w] + 0.5 * (seen[w] is not None and w != tag)
            boost = 2.2 + 1.28 * (1 - overlap + 0.08 * (rate - strength[w]))
            weights[w - first] *= exp(cue * boost)

    if self.names:
        # A story with several characters needs more probability for names.
        boost = 2.17 * log1p(len(self.mentions)) - 0.25
        group = groups[tag]
        boost += 0.17 * lift[group] - 0.11 * strength[tag]
        mass = weights[tag - first] * exp(boost)
        dist = _intro_dist(self, h)
        if dist:
            # Introduction slots name a new character. Keep Record 7 name mass,
            # but spend it on the context prior and skip the repeat cache.
            inv = self.inv
            mentions = self.mentions
            filtered = {}
            for w, p in dist.items():
                spell = inv.get(w)
                if spell is not None and spell not in mentions:
                    filtered[w] = p
            if not filtered:
                filtered = dist
            z = sum(filtered.values()) or 1.0
            for w in self.names:
                weights[w - first] = 0.0
            for w, p in filtered.items():
                if w >= first:
                    weights[w - first] = mass * p / z
            return []
        prior = 0.05 * mass if self.mentions else mass
        for w, p in self.names.items():
            weights[w - first] = prior * p
        if self.mentions:
            recent = (mass - prior) * factor[group] / sum(self.mentions.values())
            return [(name, recent * c) for name, c in self.mentions.items()]
    return []


def _agree(self, weights, first, history):
    """Reweight gendered pronouns from this story's persistent subject."""
    if not getattr(self, 'names_on', False):
        return
    lead = self.lead
    if not lead:
        return
    row = self.pron_lifts.get(lead)
    if not row:
        return
    recent = False
    id_gender = self.id_gender
    for tok in history:
        if id_gender.get(tok) == lead:
            recent = True
            break
    scale = self.agree_scale * (self.agree_recent if recent else 1.0)
    n = len(weights)
    for wid, lift in row:
        j = wid - first
        if 0 <= j < n:
            weights[j] *= exp(scale * lift)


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


def next_run(self):
    """Consider the boundary hypothesis without committing to it."""
    if cython.compiled:
        cython.declare(first=Py_ssize_t, w=Py_ssize_t, i=Py_ssize_t,
                       word=double[::1], group=double[::1], uni=double[::1],
                       weights=double[::1], tail=double, rem=double, v=double,
                       p=double, r=double, adj=double, reg=list, groups=list)
    if self.following is not None:
        return self.following
    gap: cython.bint = self.prefix.isalpha()
    prev = self.ids.get(self.prefix, UNK if gap else SPACE)
    if prev == UNK and self.prefix.istitle():
        prev = self.tag
    h = self.history if prev == SPACE else self.history[1:] + (prev,)
    q = self.quoted ^ bool(self.prefix.count(b'"') % 2)
    first, lex, cls, uni, ratios, bases, pairs, index = self.models[gap]

    # Combine lexical evidence with the relative lift of its learned class.
    position: float = 0.0 if gap else log((self.position + 10) / 100)
    phase = 0 if gap else min(16, round(4 * log1p(self.position / 10)))
    values = bases[phase][q][:]
    weights = values
    matched: dict
    length: Py_ssize_t
    history = tuple(self.alias[w] for w in h)
    word, tail, matched, length = _backoff(lex, history, first + len(weights))
    depth: list = [0] * self.class_count
    classes = tuple(self.groups[w] for w in h)
    group, rem, _, _ = _backoff(cls, classes, self.class_count, depth)
    lift: double[::1] = _buffer(self.class_count)
    factors = _buffer(self.class_count, 1.0)
    factor: double[::1] = factors
    order: Py_ssize_t
    dialogue: cython.bint = q
    support: float
    probability: float
    span: float
    for i, p, v in ratios:
        probability = group[i] + rem * p
        lift[i] = log(probability / v)
        # Long class matches and high probability need not coincide.
        order = depth[i]
        support = group[i] / probability
        span = min(2, order) + 0.4 * max(0, order - 2)
        if gap:
            factor[i] = exp((0.41 - 0.095 * dialogue) * lift[i] + 0.54 * support + 0.15 * span)
        else:
            factor[i] = exp(0.42 * lift[i] + 0.30 * support + 0.355 * span)
    strength: double[::1] = None if gap else _buffer(first + len(weights))
    share: double[::1] = None if gap else _buffer(first + len(weights))
    freq: list = self.log_freq
    log_tail: float = 2 * log(tail)
    evidence: float
    relative: float
    reg = self.register[q]
    groups = self.groups
    # A suffix contributes r times the backoff mass for this word. Keep its
    # log lift and the fraction already explained for the story adjustment.
    for w in (range(first, first + len(weights)) if cython.compiled else word):
        v = word[w]
        if v:
            r = v / (tail * uni[w])
            if gap:
                # Reward the count at the longest match. Temper the pooled
                # lower-order evidence when that suffix is already precise.
                adj = -0.10 - 0.34 * float(reg[w])
                evidence = (0.52 - 0.025 * length) * log1p(r)
                evidence += 0.25 * log1p(matched.get(w, 0))
                weights[w - first] *= exp(evidence + adj * r / (1 + r))
            else:
                evidence = log1p(r)
                strength[w] = evidence
                share[w] = r / (1 + r)
                i = groups[w]
                relative = lift[i]
                adj = 0.67 + 0.013 * (evidence - relative + float(freq[w]) + log_tail)
                weights[w - first] *= exp(adj * evidence + (0.9 - 0.19 * relative) * share[w])
    recent = [] if gap else _adapt(self, weights, first, h, q, factor, lift, strength, share, position)
    if not gap:
        _agree(self, weights, first, h)
    starts = _marginalize(pairs, weights, factor)
    for token, v in recent:
        starts[token[0]] += v
    self.following = starts, values, index, factors, recent, prev, h, q
    return self.following
