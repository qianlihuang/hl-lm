"""Training counts for the two kinds of discourse features.

Twelve fixed slots describe discourse roles. Twenty-one additional class
features include sentence, paragraph, quote, pronoun and speaker context.
The word mixer learns how much to trust each family.
"""

from array import array
from math import log

from ._layout import (
    ANCHOR_FIXED,
    ANCHOR_NVALS,
    CLASS_ANCHORS,
    NAME_CONTEXTS,
    NAME_STATUSES,
)
from ._runs import SPACE, collect_entity_slot, count_anchors, fit_aodds, fit_name_table

AODDS_ROWS = 36
SAY_CUES = frozenset({b"said", b"asked", b"replied", b"whispered", b"says", b"saying"})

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


def slot_classes_for_tokens(symbols, first, groups, n_classes):
    """Use identical punctuation and word classes when counting and predicting."""
    ids = array('i', [n_classes]) * first
    for i in range(SPACE, first):
        bits = symbols[i]
        if bits & 1:
            ids[i] += 1  # sentence end
        elif bits & 2:
            ids[i] += 2  # comma
        elif bits & 8:
            ids[i] += 3  # quote
    ids.extend(c - first for c in groups[first:])
    return ids


def _fit_entity_slot(flat, offsets, sym, first, groups, names, toggles):
    """Count pairings of each role with the next word class and fit name status."""
    slot_classes = max(groups[first:], default=first) - first + 1
    # Include punctuation and the missing-context sentinel.
    v_count = slot_classes + 5
    tok_cls = slot_classes_for_tokens(sym, first, groups, slot_classes)
    name_ids = sorted(names)
    n_names = len(name_ids)
    name_idx = array('i', [-1]) * len(groups)
    p_static = array('d', [0.0]) * n_names
    total_names = sum(names.values()) or 1
    for k, tid in enumerate(name_ids):
        name_idx[tid] = k
        p_static[k] = names[tid] / total_names
    anchor_rows = tuple(v_count if fixed is None else fixed for fixed in ANCHOR_FIXED)
    a_offsets = array('i')
    flat_size = 0
    for nv in anchor_rows:
        a_offsets.append(flat_size)
        flat_size += nv * slot_classes
    counts_flat = array('q', [0]) * flat_size
    class_counts = array('q', [0]) * slot_classes
    events = array('d')
    collect_entity_slot(
        flat, offsets, first, slot_classes, tok_cls, sym, toggles,
        name_idx, n_names, p_static, a_offsets, len(anchor_rows),
        counts_flat, class_counts, events,
    )
    total = sum(class_counts)
    p_cls = [(class_counts[c] + 1.0) / (total + slot_classes) for c in range(slot_classes)]
    q_bytes = bytearray()
    for a, nv in enumerate(anchor_rows):
        base = a_offsets[a]
        for v in range(nv):
            roff = base + v * slot_classes
            row = counts_flat[roff:roff + slot_classes]
            n_v = sum(row)
            if not n_v:
                q_bytes.extend(bytes(slot_classes))
                continue
            for count, p in zip(row, p_cls):
                q = (count + 1.0) / (n_v + slot_classes)
                lift = min(2.0, max(-2.0, log(q / p)))
                q_bytes.append(round(lift * 40.0) & 255)
    theta, delta = fit_name_table(events, len(events) // 16, NAME_CONTEXTS, NAME_STATUSES)
    slot_pack = (slot_classes, anchor_rows, bytes(q_bytes))
    name_pack = (theta, delta)
    return slot_pack, name_pack


def _class_slots(groups, first, n):
    """Map vocabulary word classes to compact slots 0..K-1; K is the none/OOV sentinel."""
    class_count = max(groups) + 1
    slots = sorted({groups[w] for w in range(first, n)})
    mapping = [-1] * class_count
    for k, c in enumerate(slots):
        mapping[c] = k
    return slots, mapping, len(slots)


def _token_tables(tokens):
    """Per-token symbol bits, pronoun code, gender cue and speech-verb flag."""
    n = len(tokens)
    sym = bytearray(n)
    pron = bytearray(n)
    gender = bytearray(n)
    say = bytearray(n)
    for i, tok in enumerate(tokens):
        if not tok:
            continue
        f = 0
        if any(b in tok for b in b'.!?'):
            f |= 1
        if b',' in tok:
            f |= 2
        if b'\n' in tok:
            f |= 4
        if b'"' in tok:
            f |= 8
        if b'?' in tok:
            f |= 16
        if b'!' in tok:
            f |= 32
        sym[i] = f
        if tok in FEM_PRO:
            pron[i] = 1
        if tok in MASC_PRO:
            pron[i] = 2
        if tok in PLUR_PRO:
            pron[i] = 3
        if tok in MASC_CUES and tok not in FEM_CUES:
            gender[i] = 1
        elif tok in FEM_CUES and tok not in MASC_CUES:
            gender[i] = 2
        if tok.lower() in SAY_CUES:
            say[i] = 1
    return sym, pron, gender, say


def _flatten_seqs(seqs):
    flat = array('i')
    offs = array('i', [0])
    for seq in seqs:
        flat.extend(seq)
        offs.append(len(flat))
    return flat, offs


def _quantize(ratio, bound):
    """Store log enrichment at 0.05 nat resolution, suppressing tiny changes."""
    q = round(20 * max(-bound, min(bound, log(ratio))))
    return 0 if abs(q) < 2 else q & 255


def _build_anchor_tables(counts, cls_counts, K):
    """Each context value has a distinct row of smoothed class log-lifts."""
    if not K:
        return [], []
    nvals = list(ANCHOR_NVALS) + [K + 1] * CLASS_ANCHORS
    total = sum(cls_counts)
    prior = [(n + 0.5) / (total + 0.5 * K) for n in cls_counts]
    tables = []
    offset = 0
    for nv in nvals:
        out = bytearray(nv * K)
        for start in range(0, len(out), K):
            row = counts[offset + start:offset + start + K]
            n = sum(row)
            if n:
                for c, observed in enumerate(row):
                    out[start + c] = _quantize((observed + 4) / (n * prior[c] + 4), 2.5)
        tables.append(bytes(out))
        offset += len(out)
    return tables, nvals


def _word_odds(flat, offsets, first, size, toggles, symbols):
    """Estimate each word's lift within a repeat, position, speech and age bin."""
    obs, _, uni, cuts = fit_aodds(flat, offsets, first, size, toggles, symbols)
    width = size - first
    table = bytearray(AODDS_ROWS * width)
    totals = sum(uni[:width]), sum(uni[width:])
    for r in range(AODDS_ROWS):
        quoted = (r // 3) & 1
        start = r * width
        row = obs[start:start + width]
        n = sum(row)
        if not n or not totals[quoted]:
            continue
        denom = totals[quoted] + 0.5 * width
        for j, count in enumerate(row):
            expected = n * ((uni[quoted * width + j] + 0.5) / denom)
            ratio = (count + 6) / (expected + 6)
            table[start + j] = _quantize(max(0.012, min(100.0, ratio)), 5.0)
    return (cuts[0], cuts[1]), (cuts[2], cuts[3]), bytes(table)


def fit_discourse(seqs, tokens, first, groups, names, toggles):
    """Keep the literal token ID and each raw separator's quote parity aligned."""
    flat, offsets = _flatten_seqs(seqs)
    sym, pron, gender, say = _token_tables(tokens)
    slots, name_table = _fit_entity_slot(flat, offsets, sym, first, groups, names, toggles)
    size = len(tokens)
    if first == size:
        return slots, name_table, None, None
    odds = _word_odds(flat, offsets, first, size, toggles, sym)
    _, mapping, K = _class_slots(groups, first, size)
    classes = array('h', [K]) * first
    classes.extend(mapping[c] for c in groups[first:])
    counts, totals = count_anchors(flat, offsets, first, size, K, classes, sym,
                                   pron, gender, say, toggles)
    tables, sizes = _build_anchor_tables(counts, totals, K)
    return slots, name_table, odds, (tuple(sizes), tuple(tables))
