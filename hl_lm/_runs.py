r"""Predict word and separator runs. Optionally compile this file with Cython.

    mkdir -p build
    python3 -m cython -3 hl_lm/_runs.py -o build/_runs.c
    cc -O3 -ffp-contract=off -shared -fPIC $(python3-config --includes) \
        build/_runs.c -o "hl_lm/_runs$(python3-config --extension-suffix)" -lm

Keep the generated C outside the package. Both paths use the same saved tables.

The pilot fits log-linear corrections on training stories omitted from its
count tables. At inference the coefficients are fixed and only story state
changes. The Python and Cython paths use the same feature order.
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
    from cython.cimports.libc.math import exp, log, log1p, pow
else:
    from math import exp, log, log1p, pow

UNK, BOS, SPACE = range(3)


def _buffer(size, value=0.0):
    if cython.compiled:
        return array('d', [value]) * size
    else:
        return [value] * size


def byte_buffers():
    """Spelling, spelling plus copy, base prediction, match depth and count."""
    return [_buffer(256) for _ in range(5)]


def columns(bases, pairs, uni, first, slopes):
    """Keep list iteration for Python. Native loops can instead scan contiguous buffers."""
    # Cache the introduction prior in bins of log story position. Words that
    # cluster in a few stories are less likely to be introduced late.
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
    # Each continuation is discounted once per matching suffix. Dense buffers
    # make repeated additions cheap in native code. Python touches only hits.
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
            # Sum discounts directly to avoid losing a small positive tail.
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


def _context(self, weights: double[::1], first: Py_ssize_t, factor: double[::1],
             share: double[::1], strength: double[::1], position: float,
             speech: cython.bint, history: tuple, target: Py_ssize_t):
    """Fit or apply the short-range, long-range and document cue interactions."""
    if cython.compiled:
        cython.declare(near_sums=double[::1], near_peaks=double[::1],
                       far_sums=double[::1], far_peaks=double[::1],
                       w=Py_ssize_t, j=Py_ssize_t, x=double, y=double, z=double, t=double,
                       boost=double, rep=double, hit=double, topic=double, peak=double,
                       rate=double, evidence=double, spec=double, near=double, far=double, doc=double)
    size: Py_ssize_t = first + len(weights)
    training: cython.bint = target != 0
    if training:
        other = _choice(self, weights, first, factor)
        if not other or other == target:
            return
        selected = (target, other)
    near_sums, near_peaks = _summarize(self.near, history[-10:-3], size)
    far_sums, far_peaks = _summarize(self.far, history[-40:-10], size)
    seen: cython.int[::1] = self.seen
    tag: Py_ssize_t = self.tag
    rates: double[::1] = self.log_freq
    specificity: double[::1] = self.specificity
    totals: double[::1] = self.topic
    peaks: double[::1] = self.peaks
    if cython.compiled:
        cython.declare(coef=cython.double[32])
        for j in range(32):
            coef[j] = self.word_mixer[j]
    else:
        coef = tuple(self.word_mixer[:32])
    count: Py_ssize_t = len(selected) if training else size - first
    if training:
        rows = []
    # Factor the dot product below so position and dialogue are applied once
    # per boundary. The feature order is shared with the contrast rows.
    near_bias: float = coef[0] + coef[1] * position + coef[2] * speech
    far_bias: float = coef[10] + coef[11] * position + coef[12] * speech
    far_peak: float = coef[15] + coef[17] * speech
    topic_bias: float = coef[20] + coef[21] * position
    # x and z are signed sums. Their strongest positive cues are y and t.
    at: Py_ssize_t
    for at in range(count):
        w = selected[at] if training else first + at
        x, y, z, t = near_sums[w], near_peaks[w], far_sums[w], far_peaks[w]
        topic = totals[w]
        peak = peaks[w]
        if not (training or y + t + peak or x or z or topic):
            continue
        rep = seen[w] >= 0 and w != tag
        hit = share[w]
        evidence = strength[w]
        rate = rates[w]
        spec = specificity[w]
        if training:
            rows.append([
                x, x * position, x * speech, x * hit, x * rep,
                y, y * rep, y * hit, y * evidence, y * rate,
                z, z * position, z * speech, z * rep, z * rate,
                t, t * rep, t * speech, t * rate, t * t,
                topic, topic * position, topic * rep,
                peak, peak * rep, peak * rate, peak * spec, peak * peak, peak * evidence,
                y * t, y * peak, t * peak,
            ])
            continue

        near = x * (near_bias + coef[3] * hit + coef[4] * rep)
        near += y * (coef[5] + coef[6] * rep + coef[7] * hit + coef[8] * evidence + coef[9] * rate)
        far = z * (far_bias + coef[13] * rep + coef[14] * rate)
        far += t * (far_peak + coef[16] * rep + coef[18] * rate + coef[19] * t)
        doc = topic * (topic_bias + coef[22] * rep)
        doc += peak * (coef[23] + coef[24] * rep + coef[25] * rate + coef[26] * spec
                       + coef[27] * peak + coef[28] * evidence)
        boost = near + far + doc + coef[29] * y * t + (coef[30] * y + coef[31] * t) * peak
        weights[w - first] *= exp(-6.0 if boost < -6.0 else 6.0 if boost > 6.0 else boost)
    if training:
        return selected, rows


def _adapt(self, weights: double[::1], first: Py_ssize_t, h: tuple, quoted, factor: double[::1],
           lift: double[::1], strength: double[::1], share: double[::1], position: float,
           pooled: double[::1], orders: cython.uchar[::1], past: tuple, target: Py_ssize_t, layout):
    """Condition recurrence and related-word evidence on what the prefix explains."""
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
    # A repeated noun and a repeated function word have different base rates.
    # A repeated pair is most informative when the global model barely knows it.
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

    # Discount skip pairs already explained by a contiguous context or a repeat.
    near, far, pairs, fallback = self.skips
    row = pairs.get((h[-3], h[-1]))
    if row is None:
        # Generalize only a missing pair, so we never count a pair twice.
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

    if self.names:
        # A story with several characters needs more probability for names.
        beta = self.name_mix
        boost = (2.17 + beta[1]) * log1p(len(self.mentions)) - 0.25 + beta[0]
        boost += beta[2] * bool(self.mentions) + beta[3] * speech + beta[4] * position
        group = groups[tag]
        boost += 0.17 * lift[group] - 0.11 * strength[tag]
        weights[tag - first] *= exp(boost)

    pair_rows = _context(self, weights, first, factor, share, strength, position, speech, past, target)
    if pair_rows:
        self._collect(pair_rows, h, speech, position, lift, pooled, strength, share, orders,
                      hint_rows, layout)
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
    """Adjust separator scores for sentence length, dialogue and past usage."""
    if cython.compiled:
        cython.declare(x=double[48], i=Py_ssize_t, j=Py_ssize_t, w=Py_ssize_t,
                       stop=double, comma=double, line=double, quote=double, question=double,
                       shout=double, apos=double, seen=double, pair=double, score=double,
                       space=double, prob=double, mass=double)
    else:
        x = [0.0] * 48
    first: Py_ssize_t = SPACE
    training: cython.bint = target != 0
    if training:
        other = _choice(self, weights, first, factor)
        if not other or other == target:
            return
        selected = (target, other)
        rows = []
    coeff: double[::1] = self.gap_mixer
    counts: list = self.delimiters
    symbols: list = self.symbols
    followers: dict = self.separators.get(previous, {})
    style: list = self.style
    words: Py_ssize_t = self.position
    position: float = log((words + 10) / 100)
    sentence: float = log1p(words - self.stop)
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
    mass = 0.0
    for i in range(len(weights)):
        mass += weights[i] * factor[first + i]
    if not mass:
        return
    for i in range(2 if training else len(weights)):
        w = selected[i] if training else first + i
        space = w == first
        stop, comma, line, quote, question, shout, apos = symbols[w]
        seen = log1p(counts[w])
        pair = log1p(followers.get(w, 0))
        prob = log(max(1e-6, weights[w - first] * factor[w] / mass))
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
        ]
        if training:
            rows.append(list(x))
        else:
            score = 0.0
            for j in range(48):
                score += x[j] * coeff[j]
            weights[w - first] *= exp(max(-6.0, min(6.0, score)))
    if training:
        self.contrasts.append([a - b for a, b in zip(*rows)])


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

    # Combine lexical evidence with the relative lift of its learned class.
    position: float = 0.0 if gap else log((self.position + 10) / 100)
    phase = 0 if gap else min(16, round(4 * log1p(self.position / 10)))
    values = bases[phase][q][:]
    weights = values
    matched: dict
    length: Py_ssize_t
    history = tuple(self.alias[w] for w in h)
    orders: cython.uchar[::1] = None if gap else bytearray(first + len(weights))
    word, tail, matched, length = _backoff(lex, history, first + len(weights), lexical_rows, orders)
    # A lexical context may have supported the class but never this spelling.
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
        # Long class matches and high probability need not coincide.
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
                weights[w - first] *= exp(score)
    past = self.past if prev == SPACE else self.past[1:] + (self.alias[prev],)
    if gap:
        _punctuation(self, weights, factor, prev, q, target)
        recent = []
    else:
        layout = (0.25 * phase, depth, log(tail), log(rem), length) if target else None
        recent = _adapt(self, weights, first, h, q, factor, lift, strength, share,
                        position, pooled, orders, past, target, layout)
    starts = _marginalize(pairs, weights, factor)
    for token, v in recent:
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
    """Calibrate the prefix, spelling and local-copy predictions in log space."""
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

    # The two moving averages only see past outcomes within this story.
    boundary: float = end / total if total else end
    history = self.advantage
    age = self.confidence
    quoted: cython.bint = self.quoted
    # Form the uncalibrated byte distribution. At training time sample
    # from this distribution before using the observed byte as a label.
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
            # Each channel's log probability interacts with prefix-only
            # reliability signals. Use the same features for fitting and scoring.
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
            val *= exp(max(-6.0, min(6.0, bonus)))
        out[b] = val
        norm += val
    if training:
        self.contrasts.append([u - v for u, v in zip(*rows)])
        self.forecast = None, share
        return
    probs = [out[b] / norm for b in range(256)]
    # Keep the pre-calibration probabilities in p for the spelling posterior.
    self.forecast = probs[:], share
    return probs
