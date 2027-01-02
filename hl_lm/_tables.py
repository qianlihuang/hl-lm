"""Lossless storage for sorted count tables and sparse cue rows."""
from functools import lru_cache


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


def pack(table):
    """Write suffixes before their extensions and separate columns for LZMA."""
    if hasattr(table, "packed"):
        return table.packed

    @lru_cache(maxsize=16)
    def ranks(h):
        return {w: i for i, w in enumerate(table.get(h, ()))}

    heads, steps, tails, sizes, labels, counts = [bytearray() for _ in range(6)]
    prev = ()
    for key in sorted(h[::-1] for h in table):
        # Shared and new lengths each fit in four bits (at most eight symbols).
        i = 0
        while i < len(prev) and prev[i] == key[i]:
            i += 1
        heads.append(16 * i + len(key) - i)
        if key:
            _put(steps, key[i] - (prev[i] if i < len(prev) else 0))
            for symbol in key[i + 1:]:
                _put(tails, symbol)
        prev = key

        h = key[::-1]
        row = table[h]
        parent = ranks(h[1:]) if h else {}
        _put(sizes, len(row))
        # Sorted child labels have increasing ranks. Pruning can remove a
        # label from the parent, so reserve codes >= len(parent) for literals.
        last = 0
        for w, count in row.items():
            if w in parent:
                _put(labels, parent[w] - last)
                last = parent[w]
            else:
                _put(labels, len(parent) + w)
            _put(counts, count)
    return heads, steps, tails, sizes, labels, counts


def unpack(columns, key_type=tuple):
    table = {}

    @lru_cache(maxsize=16)
    def labels_for(h):
        return tuple(table.get(h, ()))

    heads, *streams = columns
    steps, tails, sizes, labels, counts = map(_numbers, streams)
    prev = ()
    for head in heads:
        i, n = divmod(head, 16)
        key = prev[:i]
        if n:
            first = next(steps) + (prev[i] if i < len(prev) else 0)
            key += (first,) + tuple(next(tails) for _ in range(n - 1))
        prev = key
        h = key_type(reversed(key))
        parent = labels_for(h[1:]) if h else ()
        row = {}
        last = 0
        for _ in range(next(sizes)):
            code = next(labels)
            if code < len(parent):
                last += code
                w = parent[last]
            else:
                w = code - len(parent)
            row[w] = next(counts)
        table[h] = row
    return table


def pack_rows(rows):
    """Delta-code sorted word IDs in sparse rows without a suffix hierarchy."""
    if isinstance(rows, PackedCues):
        return rows.columns
    keys = []
    sizes, labels, counts = bytearray(), bytearray(), bytearray()
    for key, row in rows.items():
        keys.append(key)
        _put(sizes, len(row))
        prev = 0
        for w, n in row.items():
            _put(labels, w - prev)
            _put(counts, n)
            prev = w
    return keys, sizes, labels, counts


class PackedCues:
    """Decode once per row while installing lifts. Keep only packed counts."""
    def __init__(self, columns):
        self.columns = columns

    def items(self):
        keys, *streams = self.columns
        sizes, labels, counts = map(_numbers, streams)
        for key in keys:
            row = {}
            w = 0
            for _ in range(next(sizes)):
                w += next(labels)
                row[w] = next(counts)
            yield key, row


def unpack_rows(columns):
    return dict(PackedCues(columns).items())
