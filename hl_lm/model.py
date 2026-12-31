"""A word and separator model with causal byte backoff. Optional Cython acceleration."""
import lzma
import os
import pickle
import re
from collections import Counter, defaultdict
from math import exp, log, sqrt

from ._runs import UNK, BOS, SPACE, columns, next_run
from ._tables import pack, unpack
from .interface import BaseHLLM

# Record 7 used a 6-token window. Window 8 keeps distance-7 cues such as the
# `girl` in `... girl named Lily who was sad. `. Set HL_LM_WINDOW=6 to ablate.
WINDOW = int(os.environ.get("HL_LM_WINDOW", "8"))
if WINDOW < 6:
    raise ValueError("HL_LM_WINDOW must be at least 6")
START = (BOS,) * WINDOW
# Minimum count, log-lift weight and prior for the two distances, word pair
# and its class fallback. Both pair rows use the same smoothing.
SKIP_PARAMS = ((4, 0.15, 100), (4, 0.17, 100), (3, 0.075, 8), (3, 0.075, 8))
FORMAT = b"HL-LM-runs-4-introhist\0"
MALE_PRON = frozenset({b"he", b"him", b"his"})
FEMALE_PRON = frozenset({b"she", b"her", b"hers"})
PRONOUNS = MALE_PRON | FEMALE_PRON
INTRO = frozenset({b"named", b"called"})
AGREE_SCALE = 0.62
AGREE_RECENT = 0.38
# Family titles are weak in mixed-child stories, so keep a closed class.
FAMILY = {
    b"mom": -1, b"mommy": -1, b"mother": -1, b"mum": -1,
    b"dad": 1, b"daddy": 1, b"father": 1,
}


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


def _topics(seqs, first):
    """Estimate signed word associations from counts in stories containing a cue."""
    pairs, df, totals = defaultdict(Counter), Counter(), Counter()
    for s in seqs:
        freq = Counter(w for w in s if w >= first)
        df.update(freq.keys())
        totals.update(freq)
        for w in freq:
            pairs[w].update(freq)
    out = {}
    for w, row in sorted(pairs.items()):
        if df[w] < 8:
            continue
        weights = {}
        for t, n in row.items():
            if w != t and n >= 4:
                lift = log((n + 10) / (df[w] * totals[t] / len(seqs) + 10))
                if abs(lift) > 0.2:
                    weights[t] = round(lift, 2)
        top = sorted(weights, key=lambda t: -abs(weights[t]))[:64]
        if top:
            out[w] = {t: weights[t] for t in sorted(top)}
    return out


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


def _fit(stories):
    runs = [re.findall(rb'[A-Za-z]+|[^A-Za-z]+', story) for story in stories]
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
    topics = _topics(seqs, first)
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
        norm = sum(counts[w] for w in active) or 1
        raw = {w: counts[w] / norm for w in active}
        # A fresh word gets a flatter prior. Repetitions are handled by the story cache.
        power, style = (0.83, 0.92) if gap else (0.73, 0.34)
        bases = [[uni.get(w, 0.0)**power * exp(style * reg[w]) for w in active]
                 for reg in register]
        if gap:
            # Dialogue depends less on class context and more on marginal counts.
            bases[1] = [v * raw[w]**0.10 for w, v in zip(active, bases[1])]
        models.append((active.start, lex, cls, uni, ratios, raw, bases))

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
    intro = _intro_tables(seqs, tokens, names, ids)
    entities = _learn_entities(seqs, tokens, names)
    return tokens, groups, alias, names, topics, skips, register, burst, models, byte_table, intro, entities


def _intro_tables(seqs, tokens, names, ids):
    """Fit name distributions after introduction cues. No hand-listed sample names."""
    named = ids.get(b'named', UNK)
    called = ids.get(b'called', UNK)
    name = ids.get(b'name', UNK)
    is_id = ids.get(b'is', UNK)
    copula = {ids.get(w, UNK) for w in (b'was', b'is', b'be', b'been', b'being')}
    copula.discard(UNK)
    name_ids = set(names)
    title_ids = {i for i, w in enumerate(tokens)
                 if i >= 3 and w and w.isalpha() and w.istitle() and w != b'I'}
    named_counts, named_n = defaultdict(Counter), Counter()
    called_counts, called_n, called_hit = defaultdict(Counter), Counter(), Counter()
    name_is_counts, name_is_n, name_is_hit = Counter(), 0, 0
    for seq in seqs:
        words = [w for w in seq if w != SPACE]
        for i, w in enumerate(words):
            if i == 0 or w == UNK:
                continue
            prev = words[i - 1]
            left = words[i - 2] if i >= 2 else BOS
            interesting = w in name_ids or w in title_ids
            if prev == named:
                named_n[left] += 1
                named_n[0] += 1
                if interesting:
                    named_counts[left][w] += 1
                    named_counts[0][w] += 1
            elif prev == called:
                ctx = left
                if ctx in copula and i >= 3:
                    ctx = words[i - 3]
                called_n[ctx] += 1
                if interesting:
                    called_hit[ctx] += 1
                    called_counts[ctx][w] += 1
            elif prev == is_id and left == name:
                name_is_n += 1
                if interesting:
                    name_is_hit += 1
                    name_is_counts[w] += 1

    def normalize(counter):
        total = sum(counter.values())
        if not total:
            return {}
        return {w: c / total for w, c in sorted(counter.items())}

    named_dist = {}
    for left, n in named_n.items():
        if left and n < 8:
            continue
        row = normalize(named_counts[left])
        if row:
            named_dist[left] = row
    called_dist = {}
    for ctx, n in called_n.items():
        if n >= 12 and called_hit[ctx] / n >= 0.75 and called_counts[ctx]:
            called_dist[ctx] = normalize(called_counts[ctx])
    name_is_dist = {}
    if name_is_n >= 8 and name_is_hit / name_is_n >= 0.7:
        name_is_dist = normalize(name_is_counts)
    return {
        'named_id': named,
        'called_id': called,
        'name_id': name,
        'is_id': is_id,
        'copula': tuple(sorted(copula)),
        'named': named_dist,
        'called': called_dist,
        'name_is': name_is_dist,
    }


def _token_gender(token, spell_gender):
    if not token:
        return 0
    return spell_gender.get(token) or spell_gender.get(token.lower(), 0)


def _learn_entities(seqs, tokens, names):
    """Learn story cues and pronoun lifts from training stories only."""
    name_spells = {tokens[i] for i in names}
    votes = defaultdict(lambda: [0, 0])
    person = Counter()
    initial = defaultdict(lambda: [0, 0])
    for seq in seqs:
        recent = []
        fresh = True
        prev = b""
        pending_initial = None
        for w in seq:
            tok = tokens[w] if 0 <= w < len(tokens) and tokens[w] else b""
            if tok.isalpha():
                low = tok.lower()
                key = tok if tok in name_spells else low
                if prev.lower() == b"little":
                    person[low] += 1
                if low in PRONOUNS:
                    gender = 1 if low in MALE_PRON else -1
                    for spell in recent[-8:]:
                        votes[spell][0 if gender > 0 else 1] += 1
                    if pending_initial is not None:
                        initial[pending_initial][0 if gender > 0 else 1] += 1
                        pending_initial = None
                elif fresh:
                    pending_initial = low
                if low == b"named" and recent:
                    person[recent[-1].lower()] += 1
                recent.append(key)
                fresh = False
                prev = tok
            elif tok and any(c in tok for c in b".!?\n"):
                fresh = True
                prev = tok
                pending_initial = None
            elif tok:
                prev = tok
    spell_gender = {}
    for spell, (male, female) in votes.items():
        total = male + female
        if not total or spell.lower() in PRONOUNS:
            continue
        if spell in name_spells:
            if total >= 6 and max(male, female) >= 0.75 * total:
                spell_gender[spell] = 1 if male > female else -1
        elif total >= 24 and max(male, female) >= 0.88 * total and person[spell.lower()] >= 20:
            gender = 1 if male > female else -1
            spell_gender[spell] = gender
            spell_gender[spell[:1].upper() + spell[1:]] = gender
    for spell, (male, female) in initial.items():
        total = male + female
        if (total >= 50 and max(male, female) >= 0.70 * total
                and spell not in PRONOUNS and person[spell] >= 20):
            gender = 1 if male > female else -1
            spell_gender.setdefault(spell, gender)
            titled = spell[:1].upper() + spell[1:]
            spell_gender.setdefault(titled, gender)
    for spell, gender in FAMILY.items():
        spell_gender.setdefault(spell, gender)
        spell_gender.setdefault(spell[:1].upper() + spell[1:], gender)
    given = {1: Counter(), -1: Counter()}
    prior = Counter()
    for seq in seqs:
        lead, fresh, prev = 0, True, b""
        for w in seq:
            tok = tokens[w] if 0 <= w < len(tokens) and tokens[w] else b""
            if tok.isalpha():
                low = tok.lower()
                if low in PRONOUNS:
                    prior[w] += 1
                    if lead:
                        given[lead][w] += 1
                lead = _update_lead(lead, fresh, prev, tok, spell_gender, bound={})
                fresh = False
                prev = tok
            elif tok and any(c in tok for c in b".!?\n"):
                fresh = True
                prev = tok
            elif tok:
                prev = tok
    n_pron = max(sum(prior.values()), 1)
    pron_lifts = {1: [], -1: []}
    ids = [w for w, c in prior.items() if c]
    for lead in (1, -1):
        mass = sum(given[lead].values())
        for w in ids:
            p_g = (given[lead][w] + 1) / (mass + len(ids))
            p_u = (prior[w] + 1) / (n_pron + len(ids))
            lift = log(p_g / p_u)
            if abs(lift) >= 0.04:
                pron_lifts[lead].append((w, lift))
        pron_lifts[lead].sort()
    id_gender = {}
    for i, tok in enumerate(tokens):
        gender = _token_gender(tok, spell_gender)
        if not gender and tok and tok.lower() in MALE_PRON:
            gender = 1
        elif not gender and tok and tok.lower() in FEMALE_PRON:
            gender = -1
        if gender:
            id_gender[i] = gender
    return {
        "spell_gender": spell_gender,
        "pron_lifts": pron_lifts,
        "id_gender": id_gender,
        "agree_scale": AGREE_SCALE,
        "agree_recent": AGREE_RECENT,
    }


def _update_lead(lead, fresh, prev, token, spell_gender, bound):
    """Causal discourse gender. Object names do not steal the subject."""
    low = token.lower()
    gender = bound.get(token) or _token_gender(token, spell_gender)
    if low in {b"he", b"she"}:
        return 1 if low == b"he" else -1
    if low in {b"his", b"hers"}:
        return 1 if low == b"his" else -1
    if low == b"her" and (fresh or not lead):
        return -1
    if gender and (fresh or not lead or prev.lower() in INTRO):
        return gender
    return lead


class HLLM(BaseHLLM):
    """Alternate letter runs and separator runs, then marginalize over their prefixes."""

    def train(self, stories):
        self._install(_fit(stories))

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        *meta, models, chars, intro, entities = self.state
        packed = [(first, pack(lex), pack(cls), *rest) for first, lex, cls, *rest in models]
        payload = pickle.dumps((*meta, packed, pack(chars), intro, entities), protocol=5)
        path.write_bytes(FORMAT + lzma.compress(payload, preset=6))

    @classmethod
    def load(cls, path):
        """Only load trusted local artifacts. The payload uses pickle."""
        raw = path.read_bytes()
        if not raw.startswith(FORMAT):
            raise ValueError("Incompatible artifact. Run scripts/generate.py with --retrain.")
        model = cls()
        *meta, packed, chars, intro, entities = pickle.loads(lzma.decompress(raw[len(FORMAT):]))
        models = [(first, unpack(lex), unpack(cls), *rest) for first, lex, cls, *rest in packed]
        model._install((*meta, models, unpack(chars, bytes), intro, entities))
        return model

    def _install(self, state):
        self.state = state
        (tokens, self.groups, self.alias, names, self.topics, skips,
         self.register, self.burst, models, self.chars, intro, entities) = state
        self.ids = {w: i for i, w in enumerate(tokens)}
        self.inv = {i: w for w, i in self.ids.items()}
        self.intro = intro
        self.intro_on = os.environ.get('HL_LM_INTRO', '1') != '0'
        self.names_on = os.environ.get('HL_LM_NAMES', '1') != '0'
        self.spell_gender = entities["spell_gender"]
        self.pron_lifts = entities["pron_lifts"]
        self.id_gender = entities["id_gender"]
        self.agree_scale = entities["agree_scale"]
        self.agree_recent = entities["agree_recent"]
        total = sum(names.values())
        self.class_count = max(self.groups) + 1
        self.names = {w: c / total for w, c in names.items()}
        self.tag = min(names, default=UNK)
        self.models = []
        for first, lex, cls, uni, ratios, raw, bases in models:
            index = defaultdict(list)
            pairs = []
            for j in range(len(bases[0])):
                token = tokens[first + j]
                pairs.append((token[0], self.groups[first + j]))
                index[token[0]].append((token, j, self.groups[first + j]))
            bases, pairs, uni = columns(bases, pairs, uni, first, self.burst)
            self.models.append((first, lex, cls, uni, ratios, bases, pairs, dict(index)))
        first, raw = models[0][0], models[0][5]
        self.log_freq = [0.0] * first + [log(100 * raw[w]) for w in range(first, len(tokens))]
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
        self.quoted = False
        self.count = {}
        self.bigram = defaultdict(dict)
        self.seen = [None] * len(self.groups)
        self.mentions = {}
        self.topic = {}
        self.position = 0
        self.prefix = self.suffix = b''
        self.pool = []
        self.local = {}
        self.following = self.forecast = None
        self.escape = 0.2
        self.lead = 0
        self.fresh_sent = True
        self.prev_word = b''
        self.bound = {}

    _next_run = next_run

    def predict(self):
        """Share next-byte mass between longer tokens and possible run endings."""
        if self.forecast is not None:
            return self.forecast[0][:]
        n = len(self.prefix)
        end = 0.0 if n else 1.0
        run = defaultdict(float)
        for token, v in self.pool:
            if len(token) == n:
                end += v
            else:
                run[token[n]] += v
        if end:
            starts = self._next_run()[0]
            scale = end / (sum(starts) or 1.0)
            for b, v in enumerate(starts):
                if v:
                    run[b] += scale * v

        # After a letter, leave more mass for short spelling contexts. A rare
        # suffix can otherwise dominate the next byte in an unfamiliar word.
        in_word = self.prefix.isalpha()
        discount = 1.8 if in_word else 0.6
        base, mass = [1e-11] * 256, 1.0
        for j in range(min(len(self.suffix), 8), -1, -1):
            row = self.chars.get(self.suffix[-j:] if j else b'')
            if row:
                scale = mass / (sum(row.values()) + discount * len(row))
                for b, v in row.items():
                    base[b] += scale * v
                mass = scale * discount * len(row)
        char = base.copy()
        match = None
        for j in range(len(self.suffix), 1, -1):
            match = self.local.get(self.suffix[-j:])
            if match:
                scale = 0.4 / sum(match.values())
                for b, v in match.items():
                    char[b] += v * scale
                break
        total = sum(run.values())
        if total:
            p = [0.003 * x for x in char]
            for b, v in run.items():
                p[b] += (v / total)**0.93 * base[b]**0.07
        else:
            p = char.copy()
        if match:
            scale = 8 * sum(p) / sum(match.values())
            for b, v in match.items():
                p[b] *= (1 + v * scale / p[b])**0.075
        # At a possible word onset the run model has a fresh lexical prior.
        # Discount spelling here, then update its posterior using this same mix.
        escape = 0.8 * self.escape if end and not in_word else self.escape
        a, b = (1 - escape) / sum(p), escape / sum(char)
        probs = [a * x + b * y for x, y in zip(p, char)]
        self.forecast = probs[:], char, b
        return probs

    def update(self, byte):
        if self.forecast is None:
            self.predict()
        probs, char, share = self.forecast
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
            if self.prefix.isalpha():
                if w and self.seen[w] is None:
                    for t, v in self.topics.get(w, {}).items():
                        # Keep signed log evidence so a repeated word can discount it.
                        lift = self.topic.get(t, 0.0) + 0.18 * v
                        self.topic[t] = min(1.08, max(-1.08, lift))
                if w in self.names:
                    for t in self.mentions:
                        self.mentions[t] *= 0.9
                    self.mentions[self.prefix] = self.mentions.get(self.prefix, 0.0) + 1
                elif w:
                    self.count[w] = self.count.get(w, 0) + 1
                    row = self.bigram[self.history[-1]]
                    row[w] = row.get(w, 0) + 1
                self.seen[w] = self.position
                self.position += 1
                self._observe_word(self.prefix)
            elif self.prefix:
                if any(c in self.prefix for c in b'.!?\n'):
                    self.fresh_sent = True
                self.prev_word = self.prefix
            self.history, self.quoted = h, q
            self.pool = [(tok, weights[i] * factor[c]) for tok, i, c in index.get(byte, ())]
            self.pool.extend((tok, v) for tok, v in recent if tok[0] == byte)
            self.prefix = b''
        else:
            n = len(self.prefix)
            self.pool = [(tok, v) for tok, v in self.pool if len(tok) > n and tok[n] == byte]
        self.prefix += piece
        self.forecast = self.following = None

    def _observe_word(self, token):
        """Bind this story's names and keep a causal subject gender."""
        gender = _token_gender(token, self.spell_gender) or self.bound.get(token, 0)
        wid = self.ids.get(token, UNK)
        if wid in self.names and gender:
            self.bound[token] = gender
        low = token.lower()
        if low in {b"he", b"she", b"his", b"her", b"hers"}:
            observed = 1 if low in MALE_PRON else -1
            for name in self.mentions:
                if name not in self.bound and name not in self.spell_gender:
                    self.bound[name] = observed
        self.lead = _update_lead(
            self.lead, self.fresh_sent, self.prev_word, token,
            self.spell_gender, self.bound)
        self.fresh_sent = False
        self.prev_word = token
