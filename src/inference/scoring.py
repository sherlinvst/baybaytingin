"""Edit-distance scoring (the way speech and OCR systems are scored), so a photo whose segmentation is
wrong still counts: missing and extra glyphs are errors instead of reasons to skip the photo."""


def align(expected, predicted):
    """Best alignment of two sequences. Returns a list of (op, expected_item, predicted_item) with
    op in 'ok', 'sub' (wrong item), 'del' (expected item missing) or 'ins' (extra predicted item)."""
    n, m = len(expected), len(predicted)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (expected[i - 1] != predicted[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (expected[i - 1] != predicted[j - 1]):
            ops.append(("ok" if expected[i - 1] == predicted[j - 1] else "sub", expected[i - 1], predicted[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", expected[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, predicted[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def counts(ops):
    c = {"ok": 0, "sub": 0, "del": 0, "ins": 0}
    for op, _, _ in ops:
        c[op] += 1
    return c


def describe(ops, limit=8):
    """Short text for the mistakes in an alignment, e.g. ['extra k', 'ba->be_bi', 'missing ta']."""
    out = []
    for op, e, p in ops:
        if op == "sub":
            out.append(f"{e}->{p}")
        elif op == "del":
            out.append(f"missing {e}")
        elif op == "ins":
            out.append(f"extra {p}")
    return out[:limit] + (["..."] if len(out) > limit else [])