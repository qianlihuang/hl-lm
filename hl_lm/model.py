"""A word and separator model with causal byte backoff. Optional Cython acceleration."""
import lzma
import pickle
import re
from array import array
from collections import Counter, defaultdict
from math import exp, log, sqrt
from random import Random

from ._learn import BYTE_DIM, GAP_DIM, WORD_DIM, collect_word, fit, prior_features
from ._runs import (
    BOS, SPACE, UNK, byte_buffers, columns, cue_rows, filter_pool, index_rows,
    mix_bytes, next_run, run_mass, start_pool,
)
from ._tables import pack, pack_rows, unpack, unpack_rows
from .interface import BaseHLLM

RUNS = re.compile(rb'[A-Za-z]+|[^A-Za-z]+')
START = (BOS,) * 6
# Minimum count, log-lift weight and prior for the two distances, word pair
# and its class fallback. Both pair rows use the same smoothing.
SKIP_PARAMS = ((4, 0.15, 100), (4, 0.17, 100), (3, 0.075, 8), (3, 0.075, 8))
FORMAT = b"HL-LM-mix-1\0"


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


def _grams(seqs, first, code, gap):
    """Lower orders count distinct left extensions before pruning."""
    counts = Counter()
    for seq in seqs:
        h = START
        for w in seq:
            if (BOS < w < first) == gap:
                counts[h + (code[w],)] += 1
            if w != SPACE:
                h = h[1:] + (code[w],)
    tables = {}
    for n in range(len(START), 0, -1):
        back = Counter()
        rows = defaultdict(dict)
        for key, c in counts.items():
            back[key[1:]] += 1
            if c > 1 or n < 5:
                rows[key[:-1]][key[-1]] = c
        cutoff = 4 if gap and n >= 2 else 1 + (n >= 4)
        for h in sorted(rows):
            if sum(rows[h].values()) >= cutoff:
                tables[h] = dict(sorted(rows[h].items()))
        counts = back
    total = sum(counts.values())
    prior = {w: c / total for (w,), c in counts.items()}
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
            # Keep the original denominator, including discarded pairs.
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
        if not docs:  # Names share a single history and recurrence prior.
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


def _fit(stories):
    runs = [RUNS.findall(story) for story in stories]
    freq = Counter(w for s in runs for w in s)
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
        # Use a single lexical history for names. Keep the spelling for the story cache.
        label = max(groups) + 1
        tag = min(names)
        for i in names:
            alias[i], groups[i] = tag, label

    # Cue words predict which other words are likely in this document.
    doc_rates, topics = _topics(seqs, first)
    counts, speech, documents = Counter(), Counter(), Counter()
    quotes = {i for i, w in enumerate(tokens) if w and w.count(b'"') % 2}
    skips = [defaultdict(Counter) for _ in SKIP_PARAMS]
    for seq in seqs:
        h, quoted = START, False
        counts.update(seq)
        documents.update({alias[w] for w in seq if w >= first})
        for w in seq:
            if quoted:
                speech[w] += 1
            quoted ^= w in quotes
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
        lex, uni = _grams(seqs, first, alias, gap)
        cls, prior = _grams(seqs, first, groups, gap)
        marg = Counter()
        for w in active:
            marg[groups[w]] += uni.get(w, 0)
        ratios = [(c, prior[c], p) for c, p in marg.items() if p]
        norm = sum(counts[w] for w in active if alias[w] == w) or 1
        raw = {w: counts[w] / norm for w in active}
        # A fresh word gets a flatter prior. Repetitions are handled by the story cache.
        power, style = (0.83, 0.92) if gap else (0.73, 0.34)
        bases = [[uni.get(w, 0.0)**power * exp(style * reg[w]) for w in active]
                 for reg in register]
        if gap:
            # Dialogue depends less on class context and more on marginal counts.
            bases[1] = [v * raw[w]**0.10 for w, v in zip(active, bases[1])]
        models.append((active.start, lex, cls, uni, ratios, raw, bases))

    raw = models[0][5]
    bands = [_associations(seqs, alias, first, raw, near, far) for near, far in ((4, 10), (11, 40))]

    # Repeated suffixes stop updating shorter contexts once their extension is known.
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
    byte_table = {h: dict(sorted(row.items())) for h, row in sorted(chars.items())
                  if len(h) <= 5 or sum(row.values()) > 1}
    tables = [topics, *bands, *skips]
    return tokens, groups, alias, names, register, burst, doc_rates, tables, models, byte_table


class HLLM(BaseHLLM):
    """Calibrate word, separator and byte distributions from training prefixes."""

    def train(self, stories):
        # Only the temporary pilot sees labeled contrasts. Fit its run and byte
        # corrections on disjoint subsets of the remaining training stories.
        # Then estimate the count tables again using the entire training set.
        order = list(stories)
        Random(71231).shuffle(order)
        split = len(order) * 4 // 5
        run_end = split + min(800, len(order) // 10)
        byte_end = run_end + min(512, len(order) // 10)
        mixers = None
        if run_end > split:
            pilot = HLLM()
            pilot._install(_fit(order[:split]))
            pilot.rng = Random(42)
            word, gap = pilot._fit_runs(order[split:run_end])
            pilot._install(pilot.state, (word, gap, pilot.byte_mixer))
            byte_mixer = pilot._fit_bytes(order[run_end:byte_end])
            mixers = pilot.word_mixer, pilot.gap_mixer, byte_mixer
            del pilot
        self._install(_fit(stories), mixers)

    def _fit_runs(self, stories):
        """Sample an alternative for each known run before committing the run."""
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
        return fit(words, WORD_DIM), fit(gaps, GAP_DIM)

    def _fit_bytes(self, stories):
        """Use the fitted word mixer to predict a separate slice of training data."""
        self.contrasts = []
        for story in stories:
            self.reset()
            for byte in story:
                self._predict(byte)
                self.update(byte)
        return fit(self.contrasts, BYTE_DIM)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        *meta, tables, models, chars = self.state
        rows = [pack_rows(t) for t in tables]
        packed = [(first, pack(lex), pack(cls), *rest) for first, lex, cls, *rest in models]
        mixers = self.word_mixer, self.gap_mixer, self.byte_mixer
        payload = pickle.dumps((mixers, *meta, rows, packed, pack(chars)), protocol=5)
        path.write_bytes(FORMAT + lzma.compress(payload, preset=6))

    @classmethod
    def load(cls, path):
        """Only load trusted local artifacts. The payload uses pickle."""
        raw = path.read_bytes()
        if not raw.startswith(FORMAT):
            raise ValueError("Incompatible artifact. Run scripts/generate.py with --retrain.")
        model = cls()
        mixers, *meta, rows, packed, chars = pickle.loads(lzma.decompress(raw[len(FORMAT):]))
        models = [(first, unpack(lex), unpack(cls), *rest) for first, lex, cls, *rest in packed]
        tables = [unpack_rows(row) for row in rows]
        model._install((*meta, tables, models, unpack(chars, bytes)), mixers)
        return model

    def _install(self, state, mixers=None):
        """Build the same in-memory indexes after training and after loading."""
        if mixers is None:
            mixers = [array('d', [0.0]) * n for n in (WORD_DIM, GAP_DIM, BYTE_DIM)]
        if tuple(map(len, mixers)) != (WORD_DIM, GAP_DIM, BYTE_DIM):
            raise ValueError("Incompatible mixer sizes. Retrain the model.")
        self.word_mixer, self.gap_mixer, self.byte_mixer = mixers
        # The first 32 coefficients weight context cues in _runs._context.
        # The remaining blocks follow the order in _learn.collect_word.
        self.class_mix = self.word_mixer[44:50]
        self.lex_mix = self.word_mixer[50:64]
        self.repeat_mix = self.word_mixer[64:84]
        self.skip_mix = self.word_mixer[84:91]
        self.name_mix = self.word_mixer[91:]
        self.state = state
        (tokens, self.groups, self.alias, names, self.register, self.burst,
         doc_rates, tables, models, self.chars) = state
        topics, near, far, *skips = tables
        self.ids = {w: i for i, w in enumerate(tokens)}
        total = sum(names.values())
        self.class_count = max(self.groups) + 1
        self.names = {w: c / total for w, c in names.items()}
        self.tag = min(names, default=UNK)
        self.models = []
        # The first two IDs are reserved for unknown tokens and start-of-story.
        self.symbols = [None, None]
        for token in tokens[SPACE:models[0][0]]:
            self.symbols.append((any(b in token for b in b'.!?'), b',' in token, b'\n' in token,
                                 b'"' in token, b'?' in token, b'!' in token, b"'" in token))
        self.other_case = [self.ids.get(w.lower() if w.istitle() else w.title(), UNK)
                           if w else UNK for w in tokens]
        for first, lex, cls, uni, ratios, raw, bases in models:
            index = defaultdict(list)
            pairs = []
            for j in range(len(bases[0])):
                token = tokens[first + j]
                pairs.append((token[0], self.groups[first + j]))
                index[token[0]].append((token, j, self.groups[first + j]))
            decay = self.burst.copy()
            if first != SPACE:
                # Calibrate the fresh-word prior once, before caching position bins.
                # Compare token frequency with diversity of left contexts.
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

    def reset(self):
        """Every story starts with an empty cache and the same prior over channels."""
        self.history = START
        self.past = (BOS,) * 40
        self.quoted = False
        self.count = {}
        self.bigram = defaultdict(dict)
        self.trigram = defaultdict(dict)
        self.seen = array('i', [-1]) * len(self.groups)
        self.mentions = {}
        self.topic = array('d', [0.0]) * len(self.groups)
        self.peaks = array('d', [0.0]) * len(self.groups)
        self.position = self.stop = self.pause = 0
        self.style = [0] * 7  # Counts for the seven separator flags in self.symbols.
        self.delimiters = [0] * len(self.symbols)
        self.separators = defaultdict(dict)
        self.prefix = self.suffix = b''
        self.pool = []
        self.local = {}
        self.following = self.forecast = None
        self.escape = 0.2
        self.byte_buffers = byte_buffers()
        self.advantage = self.confidence = 0.0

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
        # Posterior probability of the byte model, with a small chance of switching.
        self.escape = 0.999 * (share * char[byte] / probs[byte]) + 0.0001
        for n in range(2, len(self.suffix) + 1):
            row = self.local.setdefault(self.suffix[-n:], {})
            row[byte] = row.get(byte, 0) + 1
        piece = bytes([byte])
        self.suffix = (self.suffix + piece)[-9:]
        # A change of run type commits exactly one previously hypothetical boundary.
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
            if w and self.seen[w] < 0:
                for t, v in self.topics[w]:
                    self.topic[t] += v
                    self.peaks[t] = max(self.peaks[t], v)
            if w in self.names:
                for t in self.mentions:
                    self.mentions[t] *= 0.9
                self.mentions[self.prefix] = self.mentions.get(self.prefix, 0.0) + 1
            elif w:
                self.count[w] = self.count.get(w, 0) + 1
                for row in (self.bigram[self.history[-1]], self.trigram[self.history[-2:]]):
                    row[w] = row.get(w, 0) + 1
            self.seen[w] = self.position
            self.position += 1
        elif w >= SPACE:
            symbols = self.symbols[w]
            self.delimiters[w] += 1
            row = self.separators[self.history[-1]]
            row[w] = row.get(w, 0) + 1
            if w != SPACE:
                for i, value in enumerate(symbols):
                    self.style[i] += value
                if symbols[0]:
                    self.stop = self.position
                if symbols[0] or symbols[1]:
                    self.pause = self.position
        if w != SPACE:
            self.past = self.past[1:] + (self.alias[w],)
        self.history, self.quoted = h, q
