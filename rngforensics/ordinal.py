"""Rank-pattern index: find generator windows by the order of their values, by lookup instead of a scan.

Made-up data is a + b * (a window of a generator's stream), rounded. Scaling and shifting do not change which
value is largest, second largest and so on (a negative b reverses the order), so the rank order of L values
of a column equals the rank order of the matching window, unless rounding has made two values tie or swap.
Every L-value window of every stream in the library (strides 1-4) and the deep streams is stored by its rank
order, coded as a number below L! and sorted. A column chunk is then looked up by binary search. With L = 11
there are about 40 million orders, so a chunk lands on a few windows by chance; the exact fit of matcher.py
over the whole column settles each.

When rounding could swap some of a chunk's values (they lie within h_i + h_j of each other), every order it
allows is looked up, as long as there are at most MAX_ORDERS of them. Columns with no usable chunk (fewer than
L values, or so coarse that ties are everywhere) are left to the sliding search.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

L = 11
MAX_ORDERS = 24
_FACT = np.array([math.factorial(L - 1 - i) for i in range(L)], np.int64)


def codes(W):
    """Rank-order code of each row of W (..., L): the Lehmer code, a number below L!."""
    out = np.zeros(W.shape[:-1], np.int64)
    for i in range(L - 1):
        out += (W[..., i + 1:] < W[..., i:i + 1]).sum(axis=-1) * _FACT[i]
    return out


class OrdinalIndex:
    """Rank-order codes of every L-window of an Index or DeepIndex (all its parts)."""

    def __init__(self, index, block_bytes=64_000_000):
        self.index = index
        self.source = index.source
        self.parts = []                 # (part number, stride, phase, rows, windows per row, first id)
        first = 0
        chunks = []
        for k, (stride, phase, m, nfft, F, c1, c2, sub) in enumerate(index.parts):
            M = m - L + 1
            if M <= 0:
                continue
            rows = sub.shape[0]
            self.parts.append((k, stride, phase, rows, M, first))
            step = max(1, block_bytes // (M * L * 8))
            for r0 in range(0, rows, step):
                W = np.lib.stride_tricks.sliding_window_view(sub[r0:r0 + step], L, axis=1)
                chunks.append(codes(W).astype(np.int32).ravel())
            first += rows * M
        allc = np.concatenate(chunks)
        self.order = np.argsort(allc, kind="stable").astype(np.int64 if allc.size >= 2 ** 31 else np.int32)
        self.sorted = allc[self.order]
        self.windows = int(allc.size)

    def locate(self, wid):
        """(stream index, seed, offset of the window in the stream, stride) of window id `wid`."""
        for k, stride, phase, rows, M, first in reversed(self.parts):
            if wid >= first:
                row, j = divmod(int(wid - first), M)
                si, seed = self.index.meta(row)
                return si, seed, phase + j * stride, stride
        raise IndexError(wid)

    def lookup(self, code):
        # query in the stored type: a wider one makes numpy convert the whole sorted array on every call
        lo, hi = np.searchsorted(self.sorted, np.array([code, code + 1], dtype=self.sorted.dtype))
        return self.order[lo:hi]


def chunk_orders(c, hc):
    """Every rank order of chunk c that its rounding allows, as copies of c with ties broken that way, or []
    if there are more than MAX_ORDERS. Values within h_i + h_j of a neighbour (in sorted order) form a group
    whose members may come in any order."""
    o = np.argsort(c, kind="stable")
    groups, cur = [], [o[0]]
    for a, b in zip(o[:-1], o[1:]):
        if c[b] - c[a] <= hc[a] + hc[b]:
            cur.append(b)
        else:
            groups.append(cur)
            cur = [b]
    groups.append(cur)
    big = [g for g in groups if len(g) > 1]
    if math.prod(math.factorial(len(g)) for g in big) > MAX_ORDERS:
        return []
    if not big:
        return [c]
    out = []
    rank = np.empty(L)
    for perms in itertools.product(*[itertools.permutations(g) for g in big]):
        r = 0
        placed = {}
        for g in groups:
            if len(g) > 1:
                g = perms[big.index(g)]
            for idx in g:
                placed[idx] = r
                r += 1
        for idx, v in placed.items():
            rank[idx] = v
        out.append(rank.copy())
    return out


def usable_chunks(x, h, most=12):
    """Starts of L-value chunks with at most MAX_ORDERS possible orders: non-overlapping first, then between."""
    n = x.size
    starts = list(range(0, n - L + 1, L)) + list(range(L // 2, n - L + 1, L))
    out = []
    for p in starts:
        if chunk_orders(x[p:p + L], h[p:p + L]):
            out.append(p)
            if len(out) >= most:
                break
    return out


def candidates(x, h, oi: OrdinalIndex, top=40):
    """[(1.0, stream index, seed, offset, stride)] where the column's chunks' orders occur, and how many chunks
    were usable. The offset is where the column would start in the stream."""
    out = []
    starts = usable_chunks(x, h)
    for p in starts:
        c = x[p:p + L]
        A = np.c_[np.ones(L), np.zeros(L)]
        orders = chunk_orders(c, h[p:p + L])
        looks = {int(codes(sign * o[None, :])[0]) for o in orders for sign in (1, -1)}
        for code in looks:
            for wid in oi.lookup(code):
                si, seed, off, stride = oi.locate(int(wid))
                start = off - p * stride
                if start < 0:
                    continue
                # a window with the same order by chance will not fit the chunk to within rounding
                w = oi.index.window(si, seed, off, stride, L)
                if w is None:
                    continue
                A[:, 1] = w
                coef, *_ = np.linalg.lstsq(A, c, rcond=None)
                if np.abs(c - A @ coef).max() <= 2 * h[p:p + L].max() + 1e-12 * max(1.0, np.abs(c).max()):
                    out.append((1.0, si, seed, start, stride))
    # a window found by several chunks is the likeliest; keep each once
    counts = {}
    for cand in out:
        counts[cand] = counts.get(cand, 0) + 1
    ranked = sorted(counts, key=lambda c: -counts[c])
    return ranked[:top], len(starts)
