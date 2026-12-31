"""Adaptive context-mixing run model with spectral semantics and discourse cadence.

Combines pilot-calibrated word, separator, and byte log-linear mixers with:
  - multi-band directed word associations (distances 4..10 and 11..40) + document cues,
  - centered low-rank Document SVD (LSA/PCA, R=64 int8) and K=16 EM topic mixture,
  - story-level paragraph/quote cadence & separator burstiness,
  - within-story phrase copy, case-folded bigrams, causal pronoun binding, and OOV cache.
"""
import lzma
import pickle
import re
from array import array
from collections import Counter, defaultdict
from math import exp, log, log1p, sqrt
from random import Random

from ._learn import BYTE_DIM, GAP_DIM, WORD_DIM, collect_word, fit_logistic, prior_features
from ._runs import (
    BOS, SPACE, UNK, byte_buffers, columns, cue_rows, filter_pool,
    fit_doc_svd, fit_em_topics, index_rows, mix_bytes, next_run, run_mass,
    start_pool, update_spectral,
)
from ._tables import pack, pack_rows, unpack, unpack_rows
from .interface import BaseHLLM

RUNS = re.compile(rb'[A-Za-z]+|[^A-Za-z]+')
START = (BOS,) * 6
SKIP_PARAMS = ((4, 0.15, 100), (4, 0.17, 100), (3, 0.075, 8), (3, 0.075, 8))
FORMAT = b"HL-LM-mix-2\0"

# Closed-class lexical cues for causal pronoun gender/plural tracking (generalizes to unseen names).
MASC_CUES = frozenset({
    b"boy", b"man", b"dad", b"daddy", b"father", b"brother", b"prince", b"king",
    b"uncle", b"grandpa", b"grandfather", b"son",
    b"he", b"He", b"him", b"Him", b"his", b"His", b"himself",
})
FEM_CUES = frozenset({
    b"girl", b"woman", b"mom", b"mommy", b"mother", b"sister", b"princess", b"queen",
    b"aunt", b"grandma", b"grandmother", b"daughter", b"fairy",
    b"she", b"She", b"her", b"Her", b"hers", b"herself",
})
PLUR_CUES = frozenset({
    b"they", b"They", b"them", b"Them", b"their", b"Their", b"friends", b"both",
    b"two", b"three", b"children", b"kids", b"parents", b"brothers", b"sisters",
    b"animals", b"birds", b"toys",
})
MASC_PRO = frozenset({b"he", b"He", b"him", b"Him", b"his", b"His", b"himself"})
FEM_PRO = frozenset({b"she", b"She", b"her", b"Her", b"hers", b"Hers", b"herself"})
PLUR_PRO = frozenset({b"they", b"They", b"them", b"Them", b"their", b"Their", b"theirs", b"themselves"})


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
    return tokens, groups, alias, names, register, burst, doc_rates, gap_aux, spectral, tables, models, byte_table


class HLLM(BaseHLLM):
    """Calibrate word, separator, and byte distributions from held-out training prefixes."""

    def train(self, stories):
        order = list(stories)
        Random(71231).shuffle(order)
        split = len(order) * 4 // 5
        run_end = split + min(1400, len(order) // 10)
        byte_end = run_end + min(768, len(order) // 10)
        mixers = None
        if run_end > split and len(order) >= 64:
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
        """Use the fitted word and gap mixers to calibrate byte mixing on a disjoint slice."""
        self.contrasts = []
        for story in stories:
            self.reset()
            for byte in story:
                self._predict(byte)
                self.update(byte)
        return fit_logistic(self.contrasts, BYTE_DIM, ridge=60.0)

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
        """Build identical in-memory indexes after training and after loading."""
        if mixers is None:
            mixers = [array('d', [0.0]) * n for n in (WORD_DIM, GAP_DIM, BYTE_DIM)]
        if tuple(map(len, mixers)) != (WORD_DIM, GAP_DIM, BYTE_DIM):
            raise ValueError("Incompatible mixer sizes. Retrain the model.")
        self.word_mixer, self.gap_mixer, self.byte_mixer = mixers
        # Block layout matching _learn.collect_word and _runs:
        #   0..31: _context (32), 32..43: prior/decay (12), 44..49: class (6),
        #  50..64: lex (15), 65..88: repeat/discourse (24), 89..95: skip (7),
        #  96..100: name (5), 101..110: spectral SVD + EM (10).
        self.class_mix = self.word_mixer[44:50]
        self.lex_mix = self.word_mixer[50:65]
        self.repeat_mix = self.word_mixer[65:89]
        self.skip_mix = self.word_mixer[89:96]
        self.name_mix = self.word_mixer[96:101]
        self.spectral_mix = self.word_mixer[101:111]
        self.state = state
        (tokens, self.groups, self.alias, names, self.register, self.burst,
         doc_rates, gap_aux, spectral, tables, models, self.chars) = state
        topics, near, far, *skips = tables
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
        self.gap_burst, self.eos_len_lift, self.nl_sent_lift, g_bases = gap_aux
        self.base_nl, self.base_nnl, self.base_excl, self.base_quest, self.base_quote = g_bases

        self.other_case = [self.ids.get(w.lower() if w.istitle() else w.title(), UNK)
                           if w else UNK for w in tokens]
        first_word = models[0][0]
        self.first_word = first_word
        self.lower_to_ids = defaultdict(list)
        self.id_to_lower = [b''] * len(tokens)
        for i in range(first_word, len(tokens)):
            lw = tokens[i].lower()
            self.id_to_lower[i] = lw
            self.lower_to_ids[lw].append(i)
        self.lower_to_ids = dict(self.lower_to_ids)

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
            V_score = array('f', [0.0]) * (V * R)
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
                    V_score[off + r] = V_proj[off + r] * inv
            self.doc_V_proj = V_proj
            self.doc_V_score = V_score

            self.em_K = K
            self.em_log_pi = list(log_pi)
            # Store transposed [V * K] float32 for L1-cache-contiguous access per word j!
            em_lr = array('d', [0.0]) * (V * K)
            em_rat = array('f', [0.0]) * (V * K)
            inv_q = 6.0 / 127.0
            for k in range(K):
                koff = k * V
                for j in range(V):
                    bv = em_lr_q[koff + j]
                    if bv >= 128:
                        bv -= 256
                    val = bv * inv_q
                    em_lr[j * K + k] = val
                    em_rat[j * K + k] = exp(val)
            self.em_log_ratio = em_lr
            self.em_ratios = em_rat
            self.doc_ug = array('d', [0.0]) * R
            self.doc_ul = array('d', [0.0]) * R
            self.doc_ucomb = array('d', [0.0]) * R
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

    def reset(self):
        """Every story starts with an empty cache and the same prior over channels."""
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

            if w in self.masc_cue:
                self.masc_ev = 0.92 * self.masc_ev + (1.5 if w in self.masc_pro else 1.0)
                self.fem_ev *= 0.92
            elif w in self.fem_cue:
                self.fem_ev = 0.92 * self.fem_ev + (1.5 if w in self.fem_pro else 1.0)
                self.masc_ev *= 0.92
            if w in self.plur_cue:
                self.plur_ev = 0.95 * self.plur_ev + 1.0

            if self.quoted:
                self.words_in_quote += 1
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
        if w != SPACE:
            self.past = self.past[1:] + (self.alias[w],)
        self.history, self.quoted = h, q
