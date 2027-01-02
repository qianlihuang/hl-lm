"""Lossless hierarchical storage for n-gram count tables and sparse cue/skip bundles."""
from collections import defaultdict

SPACE = 2


def _put(stream, n):
    """Append an unsigned base-128 integer."""
    while n >= 128:
        stream.append(128 | (n & 127))
        n >>= 7
    stream.append(n)


def _numbers(stream):
    it = iter(stream)
    for b in it:
        n, shift = b & 127, 7
        while b >= 128:
            b = next(it)
            n |= (b & 127) << shift
            shift += 7
        yield n


def _pack_bits(bits):
    out = bytearray((len(bits) + 7) // 8)
    for i, b in enumerate(bits):
        if b:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def _rank_by_count(row):
    """Sort row events by descending count, breaking ties by ascending symbol."""
    ordered = sorted(row.items(), key=lambda kv: (-kv[1], kv[0]))
    return [w for w, _ in ordered], {w: i for i, (w, _) in enumerate(ordered)}


def pack_levels(tables, max_depth, mask_thresh, is_bytes=False):
    """Encode 1 or 2 disjoint-event count tables level-by-level with prefix announcements.

    Each level d > 1 (or d >= 1 for bytes) announces candidate keys (p + x) from all
    level-(d-1) events across `tables` (skipping SPACE for token tables), bucketed by
    announcing count (1, 2, 3..5, 6+). Row labels are coded via count-ranked parent
    bitmasks (when |parent| <= mask_thresh) or rank deltas, with grandparent fallback.
    """
    n_tables = len(tables)
    by_depth = [[{} for _ in range(max_depth + 1)] for _ in range(n_tables)]
    meta_dims = []
    for ti, tbl in enumerate(tables):
        n_rows = n_events = n_key_syms = 0
        for h, row in tbl.items():
            d = len(h)
            # Store rows sorted by ascending symbol for deterministic announcements.
            srow = dict(sorted(row.items()))
            by_depth[ti][d][h] = srow
            n_rows += 1
            n_events += len(srow)
            n_key_syms += d
        meta_dims.append((n_rows, n_events, n_key_syms))

    ordered_prev = [[] for _ in range(n_tables)]
    levels_out = []

    for d in range(max_depth + 1):
        ordered_cur = [[] for _ in range(n_tables)]
        level_tables = []

        for ti in range(n_tables):
            rows_d = by_depth[ti][d]
            if not rows_d:
                level_tables.append(None)
                continue

            # 1. Keys at depth d
            if d == 0:
                ordered_keys = sorted(rows_d)
                key_blob = (0, len(ordered_keys))
            elif d == 1 and not is_bytes:
                ordered_keys = sorted(rows_d)
                s = bytearray()
                prev_w = 0
                for h in ordered_keys:
                    _put(s, h[0] - prev_w)
                    prev_w = h[0]
                key_blob = (1, len(ordered_keys), bytes(s))
            else:
                flag_bits = [[] for _ in range(4)]
                ann_buckets = [[] for _ in range(4)]
                ann_set = set()
                for src_i in range(n_tables):
                    src_rows = by_depth[src_i][d - 1]
                    for p in ordered_prev[src_i]:
                        for x, c in src_rows[p].items():
                            if not is_bytes and x == SPACE:
                                continue
                            cand = (p + bytes([x])) if is_bytes else (p + (x,))
                            bk = 0 if c == 1 else (1 if c == 2 else (2 if c <= 5 else 3))
                            present = 1 if cand in rows_d else 0
                            flag_bits[bk].append(present)
                            if present:
                                ann_buckets[bk].append(cand)
                                ann_set.add(cand)
                unann = sorted((h for h in rows_d if h not in ann_set), key=lambda h: h[::-1])
                u_heads, u_steps, u_tails = bytearray(), bytearray(), bytearray()
                prev_k = ()
                for h in unann:
                    k = h[::-1]
                    i = 0
                    while i < len(prev_k) and prev_k[i] == k[i]:
                        i += 1
                    u_heads.append(16 * i + len(k) - i)
                    if k:
                        _put(u_steps, k[i] - (prev_k[i] if i < len(prev_k) else 0))
                        for sym in k[i + 1:]:
                            _put(u_tails, sym)
                    prev_k = k
                ordered_keys = (
                    ann_buckets[0] + ann_buckets[1] + ann_buckets[2] + ann_buckets[3] + unann
                )
                key_blob = (
                    2,
                    tuple(_pack_bits(fb) for fb in flag_bits),
                    len(unann),
                    bytes(u_heads),
                    bytes(u_steps),
                    bytes(u_tails),
                )

            ordered_cur[ti] = ordered_keys

            # 2. Row contents (parent bitmask or count-rank delta, grandparent fallback, literals)
            mask_bits = []
            sz_p, sz_gp, sz_lit = bytearray(), bytearray(), bytearray()
            lb_p, lb_gp, lb_lit = bytearray(), bytearray(), bytearray()
            cn_p, cn_gp, cn_lit = bytearray(), bytearray(), bytearray()
            p_cache = {}
            gp_cache = {}
            p_rows = by_depth[ti][d - 1] if d > 0 else None
            gp_rows = by_depth[ti][d - 2] if d > 1 else None

            for h in ordered_keys:
                row = rows_d[h]
                if d > 0:
                    sh = h[1:]
                    parent = p_cache.get(sh)
                    if parent is None:
                        prow = p_rows.get(sh)
                        parent = _rank_by_count(prow)[1] if prow else {}
                        if len(p_cache) > 65536:
                            p_cache.clear()
                        p_cache[sh] = parent
                else:
                    parent = {}

                gp = None
                in_p, in_gp, out_lit = [], [], []
                for w, c in row.items():
                    r = parent.get(w)
                    if r is not None:
                        in_p.append((r, c))
                    elif d > 1:
                        if gp is None:
                            gsh = h[2:]
                            gp = gp_cache.get(gsh)
                            if gp is None:
                                gprow = gp_rows.get(gsh)
                                gp = _rank_by_count(gprow)[1] if gprow else {}
                                if len(gp_cache) > 65536:
                                    gp_cache.clear()
                                gp_cache[gsh] = gp
                        gr = gp.get(w)
                        if gr is not None:
                            in_gp.append((gr, c))
                        else:
                            out_lit.append((w, c))
                    else:
                        out_lit.append((w, c))

                if mask_thresh > 0 and 0 < len(parent) <= mask_thresh:
                    in_p_map = dict(in_p)
                    for r in range(len(parent)):
                        c_val = in_p_map.get(r)
                        if c_val is not None:
                            mask_bits.append(1)
                            _put(cn_p, c_val)
                        else:
                            mask_bits.append(0)
                else:
                    _put(sz_p, len(in_p))
                    if in_p:
                        in_p.sort()
                        last = 0
                        for r, c in in_p:
                            _put(lb_p, r - last)
                            last = r
                            _put(cn_p, c)

                if d > 1:
                    _put(sz_gp, len(in_gp))
                    if in_gp:
                        in_gp.sort()
                        last = 0
                        for r, c in in_gp:
                            _put(lb_gp, r - last)
                            last = r
                            _put(cn_gp, c)

                _put(sz_lit, len(out_lit))
                if out_lit:
                    out_lit.sort()
                    last = 0
                    for w, c in out_lit:
                        _put(lb_lit, w - last)
                        last = w
                        _put(cn_lit, c)

            level_tables.append((
                key_blob,
                _pack_bits(mask_bits) if mask_bits else b"",
                bytes(sz_p), bytes(sz_gp), bytes(sz_lit),
                bytes(lb_p), bytes(lb_gp), bytes(lb_lit),
                bytes(cn_p), bytes(cn_gp), bytes(cn_lit),
            ))

        levels_out.append(tuple(level_tables))
        ordered_prev = ordered_cur

    return (n_tables, max_depth, mask_thresh, is_bytes, tuple(meta_dims), tuple(levels_out))


def unpack_levels(blob):
    """Pure Python decoder for `pack_levels`; returns a list of count dicts."""
    n_tables, max_depth, mask_thresh, is_bytes, _, levels_out = blob
    tables = [{} for _ in range(n_tables)]
    by_depth = [[{} for _ in range(max_depth + 1)] for _ in range(n_tables)]
    ordered_prev = [[] for _ in range(n_tables)]

    for d, level_tables in enumerate(levels_out):
        ordered_cur = [[] for _ in range(n_tables)]
        for ti, entry in enumerate(level_tables):
            if entry is None:
                continue
            (key_blob, mask_bytes, sz_p_b, sz_gp_b, sz_lit_b,
             lb_p_b, lb_gp_b, lb_lit_b, cn_p_b, cn_gp_b, cn_lit_b) = entry

            kind = key_blob[0]
            if kind == 0:
                ordered_keys = [b"" if is_bytes else ()] if key_blob[1] else []
            elif kind == 1:
                _, n_keys, s_bytes = key_blob
                it = _numbers(s_bytes)
                ordered_keys = []
                w = 0
                for _ in range(n_keys):
                    w += next(it)
                    ordered_keys.append((w,))
            else:
                _, fb_tuple, n_unann, u_heads, u_steps_b, u_tails_b = key_blob
                bit_pos = [0, 0, 0, 0]
                ann_buckets = [[] for _ in range(4)]
                for src_i in range(n_tables):
                    src_rows = by_depth[src_i][d - 1]
                    for p in ordered_prev[src_i]:
                        for x, c in src_rows[p].items():
                            if not is_bytes and x == SPACE:
                                continue
                            bk = 0 if c == 1 else (1 if c == 2 else (2 if c <= 5 else 3))
                            pos = bit_pos[bk]
                            bit_pos[bk] = pos + 1
                            if (fb_tuple[bk][pos >> 3] >> (pos & 7)) & 1:
                                cand = (p + bytes([x])) if is_bytes else (p + (x,))
                                ann_buckets[bk].append(cand)
                u_steps = _numbers(u_steps_b)
                u_tails = _numbers(u_tails_b)
                unann = []
                prev_k = ()
                key_type = bytes if is_bytes else tuple
                for head in u_heads:
                    i, n = divmod(head, 16)
                    k = prev_k[:i]
                    if n:
                        first_s = next(u_steps) + (prev_k[i] if i < len(prev_k) else 0)
                        k += (first_s,) + tuple(next(u_tails) for _ in range(n - 1))
                    prev_k = k
                    unann.append(key_type(reversed(k)))
                ordered_keys = (
                    ann_buckets[0] + ann_buckets[1] + ann_buckets[2] + ann_buckets[3] + unann
                )

            ordered_cur[ti] = ordered_keys

            sz_p = _numbers(sz_p_b)
            sz_gp = _numbers(sz_gp_b)
            sz_lit = _numbers(sz_lit_b)
            lb_p = _numbers(lb_p_b)
            lb_gp = _numbers(lb_gp_b)
            lb_lit = _numbers(lb_lit_b)
            cn_p = _numbers(cn_p_b)
            cn_gp = _numbers(cn_gp_b)
            cn_lit = _numbers(cn_lit_b)
            mask_pos = 0
            p_cache = {}
            gp_cache = {}
            p_rows = by_depth[ti][d - 1] if d > 0 else None
            gp_rows = by_depth[ti][d - 2] if d > 1 else None
            dst_d = by_depth[ti][d]
            dst_t = tables[ti]

            for h in ordered_keys:
                if d > 0:
                    sh = h[1:]
                    p_list = p_cache.get(sh)
                    if p_list is None:
                        prow = p_rows.get(sh)
                        p_list = _rank_by_count(prow)[0] if prow else ()
                        if len(p_cache) > 65536:
                            p_cache.clear()
                        p_cache[sh] = p_list
                else:
                    p_list = ()

                items = []
                if mask_thresh > 0 and 0 < len(p_list) <= mask_thresh:
                    for w in p_list:
                        if (mask_bytes[mask_pos >> 3] >> (mask_pos & 7)) & 1:
                            items.append((w, next(cn_p)))
                        mask_pos += 1
                else:
                    n_p = next(sz_p)
                    last = 0
                    for _ in range(n_p):
                        last += next(lb_p)
                        items.append((p_list[last], next(cn_p)))

                if d > 1:
                    n_gp = next(sz_gp)
                    if n_gp:
                        gsh = h[2:]
                        gp_list = gp_cache.get(gsh)
                        if gp_list is None:
                            gprow = gp_rows.get(gsh)
                            gp_list = _rank_by_count(gprow)[0] if gprow else ()
                            if len(gp_cache) > 65536:
                                gp_cache.clear()
                            gp_cache[gsh] = gp_list
                        last = 0
                        for _ in range(n_gp):
                            last += next(lb_gp)
                            items.append((gp_list[last], next(cn_gp)))

                n_lit = next(sz_lit)
                if n_lit:
                    last = 0
                    for _ in range(n_lit):
                        last += next(lb_lit)
                        items.append((last, next(cn_lit)))

                items.sort()
                row = dict(items)
                dst_d[h] = row
                dst_t[h] = row

        ordered_prev = ordered_cur

    return tables


def pack_cue_bundle(tables):
    """Lossless compact codec for [topics, near, far, skip0, skip1, skip2, skip3]."""
    topics, near, far, *skips = tables

    # 1. Topics: exploit symmetry topics[u][w] == topics[w][u]
    t_totals = {}
    t_adj = {}
    for (u, tot), row in topics.items():
        t_totals[u] = tot
        t_adj[u] = row

    tk_u, tk_tot = bytearray(), bytearray()
    prev = 0
    for u in sorted(t_totals):
        _put(tk_u, u - prev)
        _put(tk_tot, t_totals[u])
        prev = u

    undir = defaultdict(dict)
    for u, row in t_adj.items():
        for w, n in row.items():
            if u < w:
                undir[u][w] = (1, n)
            else:
                prev_e = undir[w].get(u)
                if prev_e is not None and prev_e[1] == n:
                    undir[w][u] = (3, n)
                else:
                    # Fallback if ever asymmetric (e.g. synthetic test)
                    undir[w][u] = (2, n) if prev_e is None else (4, (prev_e[1], n))

    tu_u, tu_sz, tu_w, tu_mk, tu_n = bytearray(), bytearray(), bytearray(), bytearray(), bytearray()
    prev_u = 0
    for u in sorted(undir):
        _put(tu_u, u - prev_u)
        prev_u = u
        row = undir[u]
        _put(tu_sz, len(row))
        prev_w = 0
        for w in sorted(row):
            mk, n = row[w]
            _put(tu_w, w - prev_w)
            prev_w = w
            tu_mk.append(mk)
            if mk == 4:
                _put(tu_n, n[0])
                _put(tu_n, n[1])
            else:
                _put(tu_n, n)
    topics_blob = (
        len(t_totals), bytes(tk_u), bytes(tk_tot),
        len(undir), bytes(tu_u), bytes(tu_sz), bytes(tu_w), bytes(tu_mk), bytes(tu_n),
    )

    # 2. Near & Far: cross-table target rank reference against prior cue tables
    def _pack_ref(tbl, ref_maps):
        ku, ktot = bytearray(), bytearray()
        sz_r, sz_l = bytearray(), bytearray()
        lb_r, lb_l = bytearray(), bytearray()
        cn_r, cn_l = bytearray(), bytearray()
        prev_u = 0
        items = sorted(tbl.items())
        for (u, tot), row in items:
            _put(ku, u - prev_u)
            _put(ktot, tot)
            prev_u = u
            ref = {}
            rk = 0
            for rm in ref_maps:
                rrow = rm.get(u)
                if rrow:
                    for w, _ in sorted(rrow.items(), key=lambda kv: (-kv[1], kv[0])):
                        if w not in ref:
                            ref[w] = rk
                            rk += 1
            in_r, out_l = [], []
            for w, n in row.items():
                r = ref.get(w)
                if r is not None:
                    in_r.append((r, n))
                else:
                    out_l.append((w, n))
            _put(sz_r, len(in_r))
            _put(sz_l, len(out_l))
            if in_r:
                in_r.sort()
                last = 0
                for r, n in in_r:
                    _put(lb_r, r - last)
                    last = r
                    _put(cn_r, n)
            if out_l:
                out_l.sort()
                last = 0
                for w, n in out_l:
                    _put(lb_l, w - last)
                    last = w
                    _put(cn_l, n)
        return (
            len(items), bytes(ku), bytes(ktot),
            bytes(sz_r), bytes(sz_l), bytes(lb_r), bytes(lb_l), bytes(cn_r), bytes(cn_l),
        )

    near_adj = {u: row for (u, _), row in near.items()}
    near_blob = _pack_ref(near, [t_adj])
    far_blob = _pack_ref(far, [near_adj, t_adj])

    # 3. Skips[0..3]: delta-coded 1-int or 2-int keys
    skip_blobs = []
    for si, tbl in enumerate(skips):
        k0s, k1s, szs, lbls, cnts = bytearray(), bytearray(), bytearray(), bytearray(), bytearray()
        items = sorted(tbl.items())
        if si >= 2:
            prev0 = prev1 = 0
            for (a, b), row in items:
                if a == prev0:
                    _put(k0s, 0)
                    _put(k1s, b - prev1)
                else:
                    _put(k0s, a - prev0)
                    _put(k1s, b)
                prev0, prev1 = a, b
                _put(szs, len(row))
                prev_w = 0
                for w, n in sorted(row.items()):
                    _put(lbls, w - prev_w)
                    prev_w = w
                    _put(cnts, n)
        else:
            prev0 = 0
            for a, row in items:
                _put(k0s, a - prev0)
                prev0 = a
                _put(szs, len(row))
                prev_w = 0
                for w, n in sorted(row.items()):
                    _put(lbls, w - prev_w)
                    prev_w = w
                    _put(cnts, n)
        skip_blobs.append((len(items), bytes(k0s), bytes(k1s), bytes(szs), bytes(lbls), bytes(cnts)))

    return (topics_blob, near_blob, far_blob, tuple(skip_blobs))


def unpack_cue_bundle(blob):
    """Reconstruct exact [topics, near, far, skip0, skip1, skip2, skip3] dicts."""
    topics_blob, near_blob, far_blob, skip_blobs = blob

    # 1. Topics
    n_tot, tk_u_b, tk_tot_b, n_u, tu_u_b, tu_sz_b, tu_w_b, tu_mk_b, tu_n_b = topics_blob
    tk_u = _numbers(tk_u_b)
    tk_tot = _numbers(tk_tot_b)
    t_totals = {}
    u = 0
    for _ in range(n_tot):
        u += next(tk_u)
        t_totals[u] = next(tk_tot)

    t_adj = defaultdict(dict)
    tu_u = _numbers(tu_u_b)
    tu_sz = _numbers(tu_sz_b)
    tu_w = _numbers(tu_w_b)
    tu_n = _numbers(tu_n_b)
    mk_pos = 0
    u = 0
    for _ in range(n_u):
        u += next(tu_u)
        w = 0
        for _ in range(next(tu_sz)):
            w += next(tu_w)
            mk = tu_mk_b[mk_pos]
            mk_pos += 1
            if mk == 1:
                t_adj[u][w] = next(tu_n)
            elif mk == 2:
                t_adj[w][u] = next(tu_n)
            elif mk == 3:
                n = next(tu_n)
                t_adj[u][w] = n
                t_adj[w][u] = n
            else:
                t_adj[u][w] = next(tu_n)
                t_adj[w][u] = next(tu_n)
    topics = {(u, t_totals[u]): dict(sorted(t_adj[u].items())) for u in sorted(t_totals) if u in t_adj}

    # 2. Near & Far
    def _unpack_ref(rblob, ref_maps):
        n_rows, ku_b, ktot_b, sz_r_b, sz_l_b, lb_r_b, lb_l_b, cn_r_b, cn_l_b = rblob
        ku = _numbers(ku_b)
        ktot = _numbers(ktot_b)
        sz_r = _numbers(sz_r_b)
        sz_l = _numbers(sz_l_b)
        lb_r = _numbers(lb_r_b)
        lb_l = _numbers(lb_l_b)
        cn_r = _numbers(cn_r_b)
        cn_l = _numbers(cn_l_b)
        out = {}
        adj = {}
        u = 0
        for _ in range(n_rows):
            u += next(ku)
            tot = next(ktot)
            nr = next(sz_r)
            nl = next(sz_l)
            items = []
            if nr:
                ref_list = []
                seen = set()
                for rm in ref_maps:
                    rrow = rm.get(u)
                    if rrow:
                        for w, _ in sorted(rrow.items(), key=lambda kv: (-kv[1], kv[0])):
                            if w not in seen:
                                seen.add(w)
                                ref_list.append(w)
                last = 0
                for _ in range(nr):
                    last += next(lb_r)
                    items.append((ref_list[last], next(cn_r)))
            if nl:
                last = 0
                for _ in range(nl):
                    last += next(lb_l)
                    items.append((last, next(cn_l)))
            items.sort()
            row = dict(items)
            out[(u, tot)] = row
            adj[u] = row
        return out, adj

    near, near_adj = _unpack_ref(near_blob, [t_adj])
    far, _ = _unpack_ref(far_blob, [near_adj, t_adj])

    # 3. Skips
    skips = []
    for si, sblob in enumerate(skip_blobs):
        n_rows, k0_b, k1_b, sz_b, lb_b, cn_b = sblob
        k0 = _numbers(k0_b)
        k1 = _numbers(k1_b)
        sz = _numbers(sz_b)
        lb = _numbers(lb_b)
        cn = _numbers(cn_b)
        tbl = {}
        if si >= 2:
            a = b = 0
            for _ in range(n_rows):
                da = next(k0)
                if da == 0:
                    b += next(k1)
                else:
                    a += da
                    b = next(k1)
                row = {}
                w = 0
                for _ in range(next(sz)):
                    w += next(lb)
                    row[w] = next(cn)
                tbl[(a, b)] = row
        else:
            a = 0
            for _ in range(n_rows):
                a += next(k0)
                row = {}
                w = 0
                for _ in range(next(sz)):
                    w += next(lb)
                    row[w] = next(cn)
                tbl[a] = row
        skips.append(tbl)

    return [topics, near, far, *skips]


class PackedCueBundle:
    """Retain only compressed cue columns between load and re-save."""

    __slots__ = ("blob",)

    def __init__(self, blob):
        self.blob = blob

    def unpack(self):
        return unpack_cue_bundle(self.blob)
